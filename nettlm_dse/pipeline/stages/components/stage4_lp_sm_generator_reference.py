"""
Stage 4 LP-SM Generator, reference version (--init-lp-sm reference).

This is the generator of the 2025 student image (v2.0.1). With seed 42 it produces
the LP-SM shown in the NetTLMSim manual (slides r2.4) for bert-block on
36core_12dram, so keep its algorithm and its random draws unchanged:
- core counts proportional to sqrt(output size), capped at 40% and rounded to even
- row-major core placement in node-name order
- partition_dims drawn with rng.choice among the valid factorizations
- weights on the first DRAM, activations round-robin over 25% of the DRAMs

Use generate_init_lp_sm() in stage4_lp_sm_generator.py instead of calling it directly.
"""

import json
import logging
import operator
import random
from functools import reduce
from pathlib import Path
from typing import Dict, List, Optional, Union

import orjson

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


class Stage4LPSMGenerator:
    """Generate LP-SM configuration for Stage 4 (Partitioning)."""

    # Configurable DRAM allocation strategy
    DEFAULT_DRAM_POOL_RATIO = 0.25  # Each tensor gets 25% of total DRAMs

    # PE allocation constraint
    MAX_PE_ALLOCATION_RATIO = 0.4  # Maximum 40% of total Cores per node to prevent domination

    # Default seed for reproducibility
    DEFAULT_SEED = 42

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        workspace_name: str,
        dram_pool_ratio: float = DEFAULT_DRAM_POOL_RATIO,
        seed: Optional[int] = None,
    ):
        """
        Initialize Stage 4 LP-SM generator.

        Args:
            workspace_manager: WorkspaceManager instance
            workspace_name: Name of the workspace
            dram_pool_ratio: Ratio of DRAMs to allocate per tensor (default: 0.25)
            seed: Random seed for reproducible partition generation (default: 42)
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.dram_pool_ratio = dram_pool_ratio
        # Use default seed if not provided for reproducibility
        self.seed = seed if seed is not None else self.DEFAULT_SEED
        self.stage3_path = workspace_manager.get_stage_path(workspace_name, "layer_grouping")

        # Create random number generator instance with seed for reproducibility
        self.rng = random.Random(self.seed)
        logger.info(f"Using random seed for partition generation: {self.seed}")

    def _get_edge_safely(self, graph: Dict, edge_id: str, node: Dict) -> Optional[Dict]:
        """
        Safely get edge by ID or by searching source/target in the correct direction.

        Args:
            graph: Graph dict
            edge_id: Edge ID to find
            node: Node dict for fallback search

        Returns:
            Edge dict or None
        """
        # Direct lookup first
        edge = graph["edges"].get(edge_id)

        if not edge:
            # Fallback: search by source/target IN THE CORRECT DIRECTION
            # For compute nodes: look for OUTPUT edges (source == node)
            # For activation_write: look for INPUT edges (target == node)
            node_id = node["node_id"]
            is_write = node["operation_type"] == "activation_write"

            for _eid, e in graph["edges"].items():
                if (
                    is_write
                    and e["target_node"] == node_id
                    or not is_write
                    and e["source_node"] == node_id
                ):
                    return e

        return edge

    def generate(self, hardware_config: Dict) -> Path:
        """
        Generate Stage 4 LP-SM (minimal partitioning format).

        Generates minimal config with only partition-specific data:
        - logical_ids, partition_dims (list format)
        - storage_type (for tensor nodes)
        - Metadata (shape, constraints) is referenced from Stage 1

        Args:
            hardware_config: Hardware configuration dict

        Returns:
            Path to generated LP-SM file
        """
        logger.info("Generating Stage 4 LP-SM (minimal partitioning format)")

        # 1. Stage 3 데이터 로드
        stage_result_path = self.stage3_path / "stage_result.json"
        stage_result = ConfigManager.load_config(stage_result_path)

        # 모든 group graphs 로드
        num_groups = stage_result["data"]["num_groups"]
        group_ids = stage_result["data"]["group_ids"]
        all_graphs = {}
        for i in group_ids:
            group_path = self.stage3_path / f"layer_group_{i}.json"
            all_graphs[f"layer_group_{i}"] = ConfigManager.load_config(group_path)

        logger.info(f"Loaded {num_groups} layer group graphs")

        # 2. Component mapping 로드 (from hardware.json)
        hardware_json_path = Path(f"workspaces/manual/{self.workspace_name}/hardware.json")
        if not hardware_json_path.exists():
            # Fallback: try loading from workspace_config.hardware_details (old format)
            # workspace_config = self.workspace_manager.load_workspace(self.workspace_name)
            # component_mapping = workspace_config.hardware_details.get("component_mapping", [])  # type: ignore[attr-defined]
            # if not component_mapping:
            #     raise ValueError(
            #         f"Component mapping not found in hardware.json or workspace config. "
            #         f"Hardware file: {hardware_json_path}"
            #     )
            logger.warning("Using legacy hardware_details from config (hardware.json not found)")
        else:
            with open(hardware_json_path, "rb") as f:
                hardware_json = orjson.loads(f.read())
            component_mapping = hardware_json.get("component_mapping", [])
            if not component_mapping:
                raise ValueError(
                    f"Component mapping not found in hardware.json. File: {hardware_json_path}"
                )
            logger.info(
                f"Loaded component_mapping from hardware.json: {len(component_mapping)} entries"
            )

        # 4. Partitions section 생성 (minimal format with physical IDs)
        partitions_section = self._create_partitions_section(
            stage_result, all_graphs, hardware_config, component_mapping
        )

        # 5. 최종 LP-SM 생성 (with _meta, partitions only)
        lp_sm_config = {
            "_meta": {
                "stage": "simulation",
                "description": "Simulation config with partitions only - hardware info in ../hardware.json",
                "dependencies": {
                    "graph": "../stage_1_setup/graph.json",
                    "grouping": "../stage_3_layer_grouping/grouping_config.json",
                    "hardware": "../hardware.json",
                },
            },
            "partitions": partitions_section,
        }

        # 6. 저장 (Stage 4 simulation directory)
        stage4_path = self.workspace_manager.get_stage_path(self.workspace_name, "simulation")
        lp_sm_path = stage4_path / "LP-SM.json"

        self._save_lp_sm_custom(lp_sm_path, lp_sm_config)
        logger.info(f"Stage 4 LP-SM saved to {lp_sm_path}")

        return lp_sm_path

    @staticmethod
    def _save_lp_sm_custom(path: Union[str, Path], config: Dict) -> None:
        """
        Save LP-SM config with custom compact format.

        Each node entry is serialized on a single line for compactness.
        e.g. "k_proj": {"router_ids": [1, 2, 3], "partition_dims": [1, 1, 3]}
        """
        lines = ["{"]
        # _meta section: standard indented format
        meta = config.get("_meta", {})
        lines.append(f'  "_meta": {json.dumps(meta, indent=2, ensure_ascii=False).replace(chr(10), chr(10) + "  ")},')
        # partitions section
        lines.append('  "partitions": {')
        partitions = config.get("partitions", {})
        group_keys = list(partitions.keys())
        for gi, group_key in enumerate(group_keys):
            group = partitions[group_key]
            lines.append(f'    "{group_key}": {{')
            section_keys = list(group.keys())
            for si, section_key in enumerate(section_keys):
                section = group[section_key]
                lines.append(f'      "{section_key}": {{')
                node_keys = list(section.keys())
                for ni, node_key in enumerate(node_keys):
                    node_data = section[node_key]
                    node_json = json.dumps(node_data, ensure_ascii=False, separators=(", ", ": "))
                    comma = "," if ni < len(node_keys) - 1 else ""
                    lines.append(f'        "{node_key}": {node_json}{comma}')
                section_comma = "," if si < len(section_keys) - 1 else ""
                lines.append(f'      }}{section_comma}')
            group_comma = "," if gi < len(group_keys) - 1 else ""
            lines.append(f'    }}{group_comma}')
        lines.append("  }")
        lines.append("}")

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _create_hardware_section(self, hw_config: Dict) -> Dict:
        """
        Create hardware section.

        Args:
            hw_config: Hardware config dict

        Returns:
            Hardware section dict
        """
        grid_x = hw_config["grid_config"]["grid_x"]
        grid_y = hw_config["grid_config"]["grid_y"]
        num_cores = hw_config["components"]["num_cores"]
        num_drams = hw_config["components"]["num_drams"]
        timing = hw_config["timing_config"]
        chiplet = hw_config["chiplet_config"]

        return {
            "num_cores": num_cores,
            "num_drams": num_drams,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "total_positions": grid_x * grid_y,
            "noc_clk_period": timing["noc_clk_period"],
            "nop_clk_period": timing.get(
                "nop_clk_period", timing["noc_clk_period"]
            ),  # Network-on-Package clock
            "core_clk_period": timing["core_clk_period"],
            "dram_clk_period": timing["dram_clk_period"],
            "cut_x": chiplet["cut_x"],
            "cut_y": chiplet["cut_y"],
        }

    def _convert_to_router_ids(
        self, logical_ids: List[int], component_mapping: List[Dict]
    ) -> List[int]:
        """
        Convert logical IDs to physical IDs using component mapping.

        Logical IDs are consecutive integers:
        - Cores: 0 to num_cores-1
        - DRAMs: num_cores to num_cores+num_drams-1

        Physical IDs are actual router positions from component_mapping.

        Args:
            logical_ids: List of logical IDs (0 to num_cores+num_drams-1)
            component_mapping: Component mapping with router_id and type only

        Returns:
            List of physical IDs (router positions in NoC grid)
        """
        # Separate Cores and DRAMs, sort by router_id for consistent ordering
        core_entries = sorted(
            [e for e in component_mapping if e["type"] == "core"], key=lambda x: x["router_id"]
        )
        dram_entries = sorted(
            [e for e in component_mapping if e["type"] == "dram"], key=lambda x: x["router_id"]
        )

        num_cores = len(core_entries)

        # Build logical→physical mapping
        logical_to_physical = {}

        # Cores: logical IDs 0 to num_cores-1
        for logical_idx, entry in enumerate(core_entries):
            logical_to_physical[logical_idx] = entry["router_id"]

        # DRAMs: logical IDs num_cores to num_cores+num_drams-1
        for logical_idx, entry in enumerate(dram_entries):
            logical_to_physical[num_cores + logical_idx] = entry["router_id"]

        # Convert all IDs
        return [logical_to_physical[lid] for lid in logical_ids]

    def _create_partitions_section(
        self, stage3_result: Dict, all_graphs: Dict, hw_config: Dict, component_mapping: List[Dict]
    ) -> Dict:
        """
        Create partitions section (minimal format) organized by group with physical IDs.

        Returns dict with group-based structure to avoid node name collisions.
        Each group has its own compute_nodes and tensor_nodes.
        Node assignments use router_ids (router positions) instead of logical_ids.

        Args:
            stage3_result: Stage 3 result dict
            all_graphs: Dict of group graphs
            hw_config: Hardware config dict
            component_mapping: Logical to physical ID mapping

        Returns:
            Dict with group_X entries, each containing compute_nodes and tensor_nodes
        """
        num_groups = stage3_result["data"]["num_groups"]
        group_ids = stage3_result["data"]["group_ids"]
        num_cores = hw_config["components"]["num_cores"]
        num_drams = hw_config["components"]["num_drams"]
        tensor_ownership = stage3_result["data"]["tensor_ownership"]

        logger.info(f"Hardware config: {num_cores} Cores, {num_drams} DRAMs, {num_groups} groups")

        # Organize partitions by group to avoid node name collisions
        partitions = {}

        for group_id in group_ids:
            graph = all_graphs[f"layer_group_{group_id}"]

            # Compute nodes (minimal format)
            compute_nodes = self._create_compute_nodes_minimal(
                group_id, graph, num_cores, component_mapping
            )

            # Tensor nodes (minimal format with inter-group handling)
            tensor_nodes = self._create_tensor_nodes_minimal(
                group_id, graph, num_drams, num_cores, tensor_ownership, component_mapping
            )

            # Layer group-based structure
            partitions[f"layer_group_{group_id}"] = {
                "compute_nodes": compute_nodes,
                "tensor_nodes": tensor_nodes,
            }

        return partitions

    def _get_compute_nodes(self, graph: Dict, group_id: int) -> Dict:
        """
        Extract compute nodes (PE type) from graph.

        Args:
            graph: Group graph dict
            group_id: Group ID for logging

        Returns:
            Dict of compute nodes (node_id -> node_data)
        """
        compute_nodes = {
            node_id: node
            for node_id, node in graph["nodes"].items()
            if node["resource_type"] == "core"
        }

        if not compute_nodes:
            logger.warning(f"Group {group_id} has no compute nodes")

        return compute_nodes

    def _create_compute_nodes_minimal(
        self, group_id: int, graph: Dict, total_pes: int, component_mapping: List[Dict]
    ) -> Dict:
        """
        Create compute nodes in minimal format with physical IDs.

        Minimal format includes only:
        - router_ids: PE allocation (physical router positions)
        - partition_dims: Partition counts (list format)

        Metadata (output_shape, constraints, einsum) is referenced from Stage 1.

        Args:
            group_id: Group ID
            graph: Group graph dict
            total_pes: Total number of Cores
            component_mapping: Logical to physical ID mapping

        Returns:
            Dict of compute node configs (minimal format)
        """
        # 1. Compute nodes 수집
        compute_nodes = self._get_compute_nodes(graph, group_id)

        if not compute_nodes:
            return {}

        # 2. PE 비율 할당
        core_allocation = self._allocate_pes_proportionally(compute_nodes, graph, total_pes)

        # 3. Minimal config 생성
        result = {}
        core_offset = 0

        # Sort nodes by ID for deterministic PE allocation
        for node_id, node in sorted(compute_nodes.items()):
            num_cores = core_allocation[node_id]

            # Logical IDs 할당
            logical_ids = list(range(core_offset, core_offset + num_cores))
            core_offset += num_cores

            # Convert to physical IDs
            router_ids = self._convert_to_router_ids(logical_ids, component_mapping)

            # Random partition 생성 (list format)
            partition_dims = self._generate_random_partition_list(node, num_cores, graph)

            # ✅ Truly minimal: node_id as key, partition data only (physical IDs)
            result[node_id] = {"router_ids": router_ids, "partition_dims": partition_dims}

        logger.info(f"Group {group_id}: Created {len(result)} compute node partitions (minimal)")
        return result

    def _create_compute_nodes(self, group_id: int, graph: Dict, total_pes: int) -> Dict:
        """
        Create compute nodes for a group.

        Args:
            group_id: Group ID
            graph: Group graph dict
            total_pes: Total number of Cores (all available for this group)

        Returns:
            Dict of compute node configs
        """
        # 1. Compute nodes 수집 (resource_type == "core")
        compute_nodes = self._get_compute_nodes(graph, group_id)

        if not compute_nodes:
            return {}

        # 2. PE 비율 할당
        core_allocation = self._allocate_pes_proportionally(compute_nodes, graph, total_pes)

        # 3. 각 노드 설정 생성
        result = {}
        core_offset = 0  # Logical ID 시작 위치

        for node_id, node in compute_nodes.items():
            num_cores = core_allocation[node_id]

            # Logical IDs 할당 (연속된 ID)
            logical_ids = list(range(core_offset, core_offset + num_cores))
            core_offset += num_cores

            # Random partition 생성
            partition = self._generate_random_partition(node, num_cores, graph)

            result[node_id] = {"logical_ids": logical_ids, "partition_dims": partition}

        return result

    def _create_tensor_nodes_minimal(
        self,
        group_id: int,
        graph: Dict,
        num_drams: int,
        num_cores: int,
        tensor_ownership: Dict,
        component_mapping: List[Dict],
    ) -> Dict:
        """
        Create tensor nodes in truly minimal format (NODE-BASED KEYS) with physical IDs.

        Uses node_id as key for perfect 1:1 mapping with graph nodes.
        All metadata (tensor_name, storage_type) inferred from Stage 1.

        Local tensor format:
        - router_ids: DRAM allocation (physical router positions)
        - partition_dims: Partition counts (list format)

        Inter-group reference format:
        - is_reference: true
        - source_group: Producer group ID
        - source_node: Producer node ID

        Args:
            group_id: Group ID
            graph: Graph dict
            num_drams: Number of DRAMs
            num_cores: Number of Cores (for dram_start_id calculation)
            tensor_ownership: Tensor ownership dict
            component_mapping: Logical to physical ID mapping

        Returns:
            Dict of tensor node configs (node_id as key, minimal data)
        """
        from nettlm_dse.pipeline.stages.components.tensor_node_builder import (
            TensorNodeBuilder,
        )

        # Create builder with dependencies
        builder = TensorNodeBuilder(
            group_id=group_id,
            graph=graph,
            num_drams=num_drams,
            num_cores=num_cores,
            tensor_ownership=tensor_ownership,
            edge_getter=self._get_edge_safely,
            dram_allocator=self._allocate_drams_round_robin,
            partition_generator=self._generate_random_partition_list,
            component_mapping=component_mapping,
            id_converter=self._convert_to_router_ids,
        )

        # Build and return tensor nodes
        return builder.build_tensor_nodes()

    def _create_tensor_nodes(
        self,
        group_id: int,
        graph: Dict,
        num_drams: int,
        num_cores: int,
        tensor_ownership: Dict,
    ) -> Dict:
        """
        Create tensor nodes for a group (with inter-group handling).

        Args:
            group_id: Group ID
            graph: Group graph dict
            num_drams: Number of DRAMs
            num_cores: Number of Cores (for dram_start_id calculation)
            tensor_ownership: Tensor ownership dict

        Returns:
            Dict of tensor node configs
        """
        tensor_nodes = {}

        # 1. DRAM 노드들 수집
        dram_nodes = {
            node_id: node
            for node_id, node in graph["nodes"].items()
            if node["resource_type"] == "dram"
        }

        # 2. Local vs Inter-group 분류
        local_tensors = []

        for _node_id, node in dram_nodes.items():
            # Tensor ref 추출 (activation_write는 input, 나머지는 output)
            if node["operation_type"] == "activation_write":
                edge_id = node["input_edges"][0] if node["input_edges"] else None
            else:
                edge_id = node["output_edges"][0] if node["output_edges"] else None

            if not edge_id:
                continue

            edge = self._get_edge_safely(graph, edge_id, node)
            if not edge:
                continue

            tensor_ref = edge["tensor_ref"]
            tensor_info = graph["tensor_registry"]["tensors"][tensor_ref]

            # Weight → 항상 local
            if tensor_info["is_weight"]:
                local_tensors.append(tensor_ref)
                continue

            # Ownership check
            if tensor_ref not in tensor_ownership:
                # Input tensor (no producer) - treat as local
                logger.debug(
                    f"Tensor '{tensor_ref}' has no ownership info - treating as local input"
                )
                local_tensors.append(tensor_ref)
                continue

            ownership = tensor_ownership[tensor_ref]
            producer_group = ownership.get("producer_group")

            if producer_group is not None and producer_group != group_id:
                # Inter-group → reference
                logger.debug(
                    f"Tensor '{tensor_ref}' produced by group {producer_group}, "
                    f"creating reference in group {group_id}"
                )
                tensor_nodes[tensor_ref] = {
                    "is_reference": True,
                    "source_group": producer_group,
                }
            else:
                # Local tensor
                local_tensors.append(tensor_ref)

        # 3. Local tensors에 DRAM 할당
        dram_start_id = num_cores  # PE 개수 이후부터 시작
        dram_allocation = self._allocate_drams_round_robin(
            local_tensors, num_drams, dram_start_id, graph
        )

        # 4. Local tensors에 partition 생성
        for tensor_ref in local_tensors:
            # 해당 tensor의 DRAM 노드 찾기
            dram_node = self._find_dram_node_for_tensor(tensor_ref, dram_nodes, graph)
            if not dram_node:
                continue

            # Random partition 생성
            num_allocated_drams = len(dram_allocation[tensor_ref]["logical_ids"])
            partition = self._generate_random_partition(dram_node, num_allocated_drams, graph)

            tensor_nodes[tensor_ref] = {
                "logical_ids": dram_allocation[tensor_ref]["logical_ids"],
                "partition_dims": partition,
            }

        return tensor_nodes

    def _calculate_output_size(self, node: Dict, graph: Dict) -> int:
        """
        Calculate output tensor size (handle activation_write specially).

        Args:
            node: Node dict
            graph: Graph dict

        Returns:
            Total number of elements
        """
        # 1. Edge 선택 (activation_write는 input, 나머지는 output)
        if node["operation_type"] == "activation_write":
            # 특수 케이스: INPUT edge 사용
            edge_id = node["input_edges"][0] if node["input_edges"] else None
        else:
            # 일반 케이스: OUTPUT edge 사용
            edge_id = node["output_edges"][0] if node["output_edges"] else None

        if not edge_id:
            return 1  # Fallback

        # 2. Tensor ref 추출
        edge = self._get_edge_safely(graph, edge_id, node)

        if not edge:
            return 1  # Fallback

        tensor_ref = edge["tensor_ref"]

        # 3. Tensor registry에서 shape 가져오기
        tensor = graph["tensor_registry"]["tensors"][tensor_ref]
        shape = tensor["shape"]

        # 4. Product of dimensions
        return reduce(operator.mul, shape, 1)

    def _allocate_pes_proportionally(
        self, compute_nodes: Dict, graph: Dict, total_pes: int
    ) -> Dict[str, int]:
        """
        Allocate Cores proportionally by output tensor size with smoothing.

        Improved algorithm that ensures:
        1. Every node gets at least 1 PE
        2. Nodes with same size get same PE allocation
        3. PE distribution proportional to tensor size (with sqrt scaling)
        4. Maximum cap to prevent single node domination (max 40% of Cores)

        Args:
            compute_nodes: Dict of compute nodes
            graph: Graph dict
            total_pes: Total Cores to allocate

        Returns:
            Dict of node_id -> PE count
        """
        # 1. 각 노드의 output size 계산
        sizes = {}
        for node_id, node in compute_nodes.items():
            sizes[node_id] = self._calculate_output_size(node, graph)

        # Apply sqrt scaling to reduce disparity (완화 전략 1)
        import math

        scaled_sizes = {
            node_id: math.sqrt(size) if size > 0 else 0 for node_id, size in sizes.items()
        }

        total_size = sum(scaled_sizes.values())

        # 2. Fallback: 모두 0이면 균등 분배
        if total_size == 0:
            per_node = total_pes // len(compute_nodes)
            allocation = dict.fromkeys(compute_nodes, per_node)
            remainder = total_pes - sum(allocation.values())
            for i, node_id in enumerate(compute_nodes):
                if i < remainder:
                    allocation[node_id] += 1
            return allocation

        num_nodes = len(compute_nodes)

        # PE가 부족한 경우 체크
        if total_pes < num_nodes:
            logger.warning(
                f"Insufficient Cores: {total_pes} Cores for {num_nodes} nodes. "
                f"Some nodes will not receive Cores and may cause traffic generation errors."
            )
            # 크기 순으로 1개씩만 할당
            allocation = {}
            nodes_list = sorted(sizes.items(), key=lambda x: (-x[1], x[0]))
            for i, (node_id, _size) in enumerate(nodes_list):
                allocation[node_id] = 1 if i < total_pes else 0
            return allocation

        # 3. 개선된 비율 할당 알고리즘 with capping
        # Step 1: 크기별 그룹핑 (같은 크기는 같은 PE 할당)
        size_groups: dict[Union[int, float], list[str]] = {}
        for node_id, size in scaled_sizes.items():  # Use scaled_sizes
            if size not in size_groups:
                size_groups[size] = []
            size_groups[size].append(node_id)

        # Step 2: 각 그룹에 비율로 PE 할당 (먼저 전체 계산)
        group_allocation = {}
        remaining_pes = total_pes - num_nodes  # 먼저 모든 노드에 1개씩 보장

        # Maximum PE cap per node (완화 전략 2)
        max_pes_per_node = int(total_pes * self.MAX_PE_ALLOCATION_RATIO)

        for size in sorted(size_groups.keys(), reverse=True):
            group_size = size * len(size_groups[size])
            ratio = group_size / total_size
            # 이 그룹 전체가 받을 추가 PE
            group_additional = int(ratio * remaining_pes)

            # Apply cap: 그룹 내 각 노드가 max를 초과하지 않도록
            nodes_in_group = len(size_groups[size])
            max_additional_per_node = max_pes_per_node - 1  # -1 because base is 1
            max_group_additional = max_additional_per_node * nodes_in_group

            group_additional = min(group_additional, max_group_additional)
            group_allocation[size] = group_additional

        # Step 3: 나머지 PE 분배 (작은 그룹 우선으로 변경 - 완화 전략 3)
        allocated_additional = sum(group_allocation.values())
        remainder = remaining_pes - allocated_additional

        # 나머지를 작은 그룹부터 1개씩 분배 (큰 노드가 더 많이 가져가지 않도록)
        sorted_sizes = sorted(size_groups.keys())  # Ascending order (small first)
        for i in range(remainder):
            size = sorted_sizes[i % len(sorted_sizes)]
            # Check cap before adding
            nodes_in_group = len(size_groups[size])
            current_per_node = (len(size_groups[size]) + group_allocation[size]) // nodes_in_group
            if current_per_node < max_pes_per_node:
                group_allocation[size] += 1

        # Step 4: 각 그룹 내에서 균등 분배
        allocation = {}
        for size, node_list in size_groups.items():
            total_group_pes = len(node_list) + group_allocation[size]  # 1 PE/node + 추가 PE
            per_node_base = total_group_pes // len(node_list)
            group_remainder = total_group_pes % len(node_list)

            # 알파벳 순으로 정렬 (deterministic)
            sorted_nodes = sorted(node_list)

            for i, node_id in enumerate(sorted_nodes):
                allocation[node_id] = per_node_base
                if i < group_remainder:
                    allocation[node_id] += 1

        # Step 5: 짝수로 조정 (완화 전략 4)
        allocation = self._round_to_even(allocation, total_pes)

        return allocation

    def _round_to_even(self, allocation: Dict[str, int], total_pes: int) -> Dict[str, int]:
        """
        Round PE allocation to even numbers (multiples of 2).

        Strategy:
        1. Round each allocation to nearest even number (2, 4, 6, 8, 10, ...)
        2. Adjust to match total_pes exactly

        Args:
            allocation: Current PE allocation
            total_pes: Total Cores to allocate

        Returns:
            Adjusted allocation with even numbers
        """

        def round_to_even(n: int) -> int:
            """Round to nearest even number."""
            if n <= 0:
                return 2  # Minimum 2
            if n == 1:
                return 2

            # Round to nearest even
            if n % 2 == 0:
                return n
            else:
                # n is odd, round to nearest even
                lower = n - 1
                upper = n + 1
                # Return nearest even (prefer lower to avoid exceeding cap)
                return lower if lower >= 2 else upper

        # Round each allocation
        rounded = {node_id: round_to_even(count) for node_id, count in allocation.items()}

        # Check total
        current_total = sum(rounded.values())

        # Adjust to match total_pes
        if current_total != total_pes:
            diff = total_pes - current_total

            # Sort nodes by original allocation (descending)
            sorted_nodes = sorted(allocation.items(), key=lambda x: x[1], reverse=True)

            if diff > 0:
                # Need to add Cores (add in steps of 2 to maintain even numbers)
                while diff >= 2:
                    added = False
                    for node_id, _ in sorted_nodes:
                        current = rounded[node_id]
                        # Try to add 2
                        if current + 2 <= total_pes * self.MAX_PE_ALLOCATION_RATIO:
                            rounded[node_id] = current + 2
                            diff -= 2
                            added = True
                            break

                    if not added:
                        break

                # If odd remainder, distribute evenly (this shouldn't happen with even total)
                if diff > 0:
                    for node_id, _ in sorted_nodes:
                        if diff <= 0:
                            break
                        rounded[node_id] += diff
                        diff = 0

            else:
                # Need to remove Cores (remove in steps of 2)
                while diff < 0:
                    removed = False
                    for node_id, _ in sorted_nodes:
                        current = rounded[node_id]
                        if current > 2:
                            # Try to remove 2
                            if diff + 2 <= 0:
                                rounded[node_id] = current - 2
                                diff += 2
                                removed = True
                                break
                            else:
                                # Remove just what we need
                                to_remove = -diff
                                rounded[node_id] = current - to_remove
                                diff = 0
                                removed = True
                                break

                    if not removed:
                        break

        return rounded

    def _generate_all_factorizations(self, n: int, num_dims: int) -> List[List[int]]:
        """
        Generate all ways to factorize n into num_dims factors.

        Uses recursive algorithm to enumerate all possible factorizations.

        Args:
            n: Number to factorize (PE or DRAM count)
            num_dims: Number of dimensions

        Returns:
            List of factorizations (each is a list of integers)

        Example:
            >>> _generate_all_factorizations(6, 3)
            [[1,1,6], [1,2,3], [1,3,2], [1,6,1],
             [2,1,3], [2,3,1], [3,1,2], [3,2,1], [6,1,1]]
        """
        if num_dims == 1:
            return [[n]]

        result = []

        # 1부터 n까지 모든 약수 시도
        for i in range(1, n + 1):
            if n % i == 0:  # i가 약수인 경우
                remaining = n // i

                # 나머지를 (num_dims-1)개로 분해
                sub_facts = self._generate_all_factorizations(remaining, num_dims - 1)

                # 현재 약수와 결합
                for sub in sub_facts:
                    result.append([i] + sub)

        return result

    def _is_valid_partition(
        self, partition: List[int], constraints: Dict, output_shape: List[int], node: Dict
    ) -> bool:
        """
        Check if partition satisfies constraints.

        Validates against:
        1. "no_split" constraint → partition must be 1
        2. "aligned:N" constraint → each PE receives a multiple of N elements
        3. partition <= dimension_size

        Args:
            partition: Partition to validate (e.g., [1, 2, 3])
            constraints: Constraint dict (e.g., {"s": "aligned:64"})
            output_shape: Output tensor shape (e.g., [64, 128, 512])
            node: Node dict (for einsum)

        Returns:
            True if valid

        Example:
            aligned:64 constraint on dim with size 512:
            - 1x: [512] → 512 % 64 == 0 ✅
            - 2x: [256, 256] → 256 % 64 == 0 ✅
            - 4x: [128, 128, 128, 128] → 128 % 64 == 0 ✅
            - 8x: [64, 64, ...] → 64 % 64 == 0 ✅
            - 3x: [170, 170, 172] → 170 % 64 != 0 ❌
        """
        # 1. 길이 검증
        if len(partition) != len(output_shape):
            return False

        # 2. Einsum에서 output dims 추출
        einsum = node.get("einsum_equation", "")
        if "->" not in einsum:
            # Einsum 없으면 기본 검증만
            return all(p <= s for p, s in zip(partition, output_shape))

        output_dims = einsum.split("->")[1].strip()

        # 3. 각 dimension 검증
        for i, (part, size) in enumerate(zip(partition, output_shape)):
            # 3.1. Partition <= dimension size
            if part > size:
                return False

            # 3.2. Constraint 검사
            if constraints and i < len(output_dims):
                dim_name = output_dims[i]

                if dim_name in constraints:
                    constraint = constraints[dim_name]

                    if constraint == "no_split":
                        # Partition must be 1
                        if part != 1:
                            return False

                    elif constraint.startswith("aligned:"):
                        # Each PE must receive a multiple of alignment
                        alignment = int(constraint.split(":")[1])

                        # 차원 크기가 alignment의 배수가 아니면 불가능
                        if size % alignment != 0:
                            return False

                        # 각 PE가 최소 alignment만큼 받으려면
                        # partition 수가 (size / alignment) 이하여야 함
                        max_partitions = size // alignment
                        if part > max_partitions:
                            return False

        return True

    def _generate_random_partition(
        self, node: Dict, num_resources: int, graph: Dict
    ) -> Dict[str, int]:
        """
        Generate random valid partition.

        Process:
        1. Extract output shape (handle activation_write specially)
        2. Extract constraints
        3. Generate all factorizations
        4. Filter valid ones
        5. Random choice

        Args:
            node: Node dict
            num_resources: Number of Cores or DRAMs
            graph: Graph dict

        Returns:
            Partition dims dict (e.g., {"0": 1, "1": 5, "2": 1})
        """
        # 1. Output shape 추출
        if node["operation_type"] == "activation_write":
            edge_candidates = node.get("input_edges", [])
        else:
            edge_candidates = node.get("output_edges", [])

        if not edge_candidates:
            raise ValueError(
                f"Node '{node['node_id']}' has no input/output edges. "
                f"Cannot determine partition shape. Check graph structure."
            )

        # Try each edge until we find one that exists
        # (Some edges may be inter-group and removed from group subgraph)
        edge = None
        for candidate_id in edge_candidates:
            edge = self._get_edge_safely(graph, candidate_id, node)
            if edge:
                break

        if not edge:
            raise ValueError(
                f"None of the edges {edge_candidates} found for node '{node['node_id']}'. "
                f"Graph structure may be corrupted. Please check Stage 3 output."
            )

        tensor_ref = edge["tensor_ref"]

        # Get tensor shape from registry
        # NOTE: Transform chains on edges are applied by the CONSUMER node,
        # not the producer. Producer's partition should be based on the
        # original tensor shape as registered in tensor_registry.
        tensor_info = graph["tensor_registry"]["tensors"][tensor_ref]
        output_shape = tensor_info["shape"]

        # 2. Constraints 추출 (optional, 없으면 빈 dict)
        constraints = node.get("partition_constraints", {})
        if constraints:
            logger.debug(f"Using partition constraints for {node['node_id']}: {constraints}")

        # 3. 모든 factorization 생성
        all_facts = self._generate_all_factorizations(num_resources, len(output_shape))

        # 4. 유효한 것만 필터링
        valid_facts = [
            f for f in all_facts if self._is_valid_partition(f, constraints, output_shape, node)
        ]

        # 5. 랜덤 선택
        if valid_facts:
            selected = self.rng.choice(valid_facts)
        else:
            # Fallback: 모두 1 (no partition)
            logger.warning(f"No valid partition for {node['node_id']}, using no-split")
            selected = [1] * len(output_shape)

        # 6. Dict 형태로 변환 ({"0": 1, "1": 5, "2": 1})
        return {str(i): val for i, val in enumerate(selected)}

    def _generate_random_partition_list(
        self, node: Dict, num_resources: int, graph: Dict
    ) -> List[int]:
        """
        Generate random valid partition (list format).

        Same as _generate_random_partition but returns list instead of dict.
        Used for minimal config format.

        Args:
            node: Node dict
            num_resources: Number of Cores or DRAMs
            graph: Graph dict

        Returns:
            Partition dims list (e.g., [1, 12, 1])
        """
        # Generate dict format first
        partition_dict = self._generate_random_partition(node, num_resources, graph)

        # Convert to list
        sorted_items = sorted(partition_dict.items(), key=lambda x: int(x[0]))
        return [v for k, v in sorted_items]

    def _allocate_drams_round_robin(
        self, tensors: List[str], num_drams: int, dram_start_id: int, graph: Dict
    ) -> Dict:
        """
        Allocate DRAMs with weight-first strategy.

        Strategy:
        1. All weight tensors → First DRAM (will be excluded in scheduling)
        2. Activation tensors → Round-robin across all DRAMs (25% pool ratio)

        Args:
            tensors: List of tensor refs
            num_drams: Total number of DRAMs
            dram_start_id: Starting logical ID for DRAMs
            graph: Graph dict (to check is_weight)

        Returns:
            Dict of tensor_ref -> {"logical_ids": List[int]}
        """
        allocation = {}
        first_dram_id = dram_start_id
        pool_size = max(1, int(num_drams * self.dram_pool_ratio))

        # Separate weights and activations
        weight_tensors = []
        activation_tensors = []

        for tensor_ref in tensors:
            tensor_info = graph["tensor_registry"]["tensors"].get(tensor_ref)
            if tensor_info and tensor_info.get("is_weight", False):
                weight_tensors.append(tensor_ref)
            else:
                activation_tensors.append(tensor_ref)

        # 1. All weights → First DRAM
        for tensor_ref in weight_tensors:
            allocation[tensor_ref] = {"logical_ids": [first_dram_id]}

        # 2. Activations → Round-robin
        for tensor_idx, tensor_ref in enumerate(activation_tensors):
            # Round-robin 시작 위치 계산
            start_offset = (tensor_idx * pool_size) % num_drams

            # Pool size만큼 DRAM 할당
            logical_ids = []
            for j in range(pool_size):
                dram_idx = (start_offset + j) % num_drams
                dram_id = dram_start_id + dram_idx
                logical_ids.append(dram_id)

            allocation[tensor_ref] = {"logical_ids": logical_ids}

        logger.info(
            f"DRAM allocation: {len(weight_tensors)} weights → DRAM {first_dram_id}, "
            f"{len(activation_tensors)} activations → round-robin"
        )

        return allocation

    def _find_dram_node_for_tensor(
        self, tensor_ref: str, dram_nodes: Dict, graph: Dict
    ) -> Optional[Dict]:
        """
        Find DRAM node for a given tensor.

        Args:
            tensor_ref: Tensor reference
            dram_nodes: Dict of DRAM nodes
            graph: Graph dict

        Returns:
            DRAM node dict or None
        """
        for _node_id, node in dram_nodes.items():
            if node["operation_type"] == "activation_write":
                # Input edge check
                if node["input_edges"]:
                    edge_id = node["input_edges"][0]
                    edge = self._get_edge_safely(graph, edge_id, node)
                    if edge and edge["tensor_ref"] == tensor_ref:
                        return node
            else:
                # Output edge check (activation_read, weight_read)
                if node["output_edges"]:
                    edge_id = node["output_edges"][0]
                    edge = self._get_edge_safely(graph, edge_id, node)
                    if edge and edge["tensor_ref"] == tensor_ref:
                        return node

        return None


# Backward compatibility alias
Stage4ConfigGenerator = Stage4LPSMGenerator
