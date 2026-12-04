"""
Stage 4 Partition Info Generator.

Generates stage_4_simulation/partition_info.json that records
which core/dram is assigned to which compute_node/tensor_node
and the actual chunk size per dimension for each partition.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.infrastructure.workspace import WorkspaceManager

logger = logging.getLogger(__name__)


def _normalize_partition_dims(partition_dims: object) -> List[int]:
    if isinstance(partition_dims, dict):
        ordered: List[int] = []
        for idx in range(len(partition_dims)):
            key = str(idx)
            if key in partition_dims:
                ordered.append(int(partition_dims[key]))
            else:
                ordered.append(int(partition_dims[idx]))
        return ordered
    return [int(x) for x in partition_dims]


def _get_partition_range(
    total_size: int,
    num_partitions: int,
    partition_idx: int,
    align: int = 1,
) -> tuple[int, int]:
    """Return (start, end) for a partition chunk with alignment."""
    if num_partitions <= 1:
        return 0, total_size
    if align < 1:
        align = 1

    base_chunk = (total_size // num_partitions // align) * align
    remainder = total_size - (base_chunk * num_partitions)
    num_bonus = remainder // align

    if partition_idx < num_bonus:
        my_size = base_chunk + align
        start = partition_idx * my_size
    else:
        my_size = base_chunk
        start = (num_bonus * (base_chunk + align)) + (
            (partition_idx - num_bonus) * base_chunk
        )

    end = start + my_size
    if partition_idx == num_partitions - 1:
        end = total_size

    return start, end


class Stage4PartitionInfoGenerator:
    """Generate partition_info.json for Stage 4 simulation."""

    def __init__(self, workspace_manager: WorkspaceManager, workspace_name: str):
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.stage3_path = workspace_manager.get_stage_path(workspace_name, "layer_grouping")
        self.stage4_path = workspace_manager.get_stage_path(workspace_name, "simulation")

    def generate(self, layer_groups: Optional[List[int]] = None) -> Path:
        partitions = self._load_partitions()
        group_ids = self._load_group_ids()

        if layer_groups is not None:
            target = {f"layer_group_{gid}" for gid in layer_groups}
            group_ids = [gid for gid in group_ids if gid in target]

        partition_info: Dict[str, object] = {}
        for group_id in group_ids:
            graph = self._load_group_graph(group_id)
            partition_info[group_id] = self._build_partition_info(graph, partitions)

        output_path = self.stage4_path / "partition_info.json"
        ConfigManager.save_config_compact(output_path, partition_info)
        logger.info("Stage 4 partition_info saved to %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_group_ids(self) -> List[str]:
        config_path = self.stage3_path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Grouping config not found: {config_path}")
        config = ConfigManager.load_config(config_path)
        if "groups" in config:
            return list(config["groups"].keys())
        group_files = sorted(self.stage3_path.glob("layer_group_*.json"))
        return [f.stem for f in group_files]

    def _load_partitions(self) -> Dict[str, object]:
        config_path = self.stage4_path / "LP-SM.json"
        if not config_path.exists():
            raise FileNotFoundError(f"LP-SM.json not found: {config_path}")
        config = ConfigManager.load_config(config_path)
        partitions = config.get("partitions") or config.get("groups")
        if partitions is None:
            raise ValueError(f"LP-SM.json missing partitions: {config_path}")
        return partitions

    def _load_group_graph(self, group_id: str) -> Dict[str, object]:
        graph_path = self.stage3_path / f"{group_id}.json"
        if not graph_path.exists():
            raise FileNotFoundError(f"Group graph not found: {graph_path}")
        return ConfigManager.load_config(graph_path)

    def _build_partition_info(
        self,
        graph: Dict[str, object],
        partitions: Dict[str, object],
    ) -> Dict[str, object]:
        nodes = graph["nodes"]
        tensors = graph["tensor_registry"]["tensors"]
        lg_id = f"layer_group_{graph['group_id']}"
        group_part = partitions[lg_id]

        result: Dict[str, object] = {}

        # --- compute_nodes ---
        for node_id, entry in group_part["compute_nodes"].items():
            router_ids = list(entry["router_ids"])
            part_dims = _normalize_partition_dims(entry["partition_dims"])

            node = nodes[node_id]
            tensor_shape = self._get_output_shape(node, graph)
            constraints = node.get("partition_constraints") or {}
            einsum = node.get("einsum_equation", "")
            output_chars = einsum.split("->")[1].strip() if "->" in einsum else ""

            self._fill_router_entries(
                result,
                router_ids=router_ids,
                part_dims=part_dims,
                tensor_shape=tensor_shape,
                constraints=constraints,
                output_chars=output_chars,
                node_id=node_id,
                node_category="compute_node",
                dtype_bytes=1,
            )

        # --- tensor_nodes ---
        for node_id, entry in group_part["tensor_nodes"].items():
            is_ref = entry.get("is_reference", False)
            if is_ref:
                src_gid = entry["source_group"]
                src_lg = f"layer_group_{src_gid}"
                actual_entry = partitions[src_lg]["tensor_nodes"][node_id]
            else:
                actual_entry = entry

            router_ids = list(actual_entry["router_ids"])
            part_dims = _normalize_partition_dims(actual_entry["partition_dims"])

            node = nodes[node_id]
            einsum = node.get("einsum_equation", "")
            output_chars = einsum.split("->")[1].strip() if "->" in einsum else ""
            constraints = node.get("partition_constraints") or {}

            # tensor shape from registry
            tensor_ref = self._get_tensor_ref(node, graph)
            tensor_info = tensors[tensor_ref]
            tensor_shape = list(tensor_info["shape"])
            dtype = tensor_info.get("dtype", "int8")
            dtype_bytes = {"int8": 1, "int16": 2, "int32": 4, "float16": 2, "float32": 4}.get(
                dtype, 1
            )

            extra = {}
            if is_ref:
                extra["is_reference"] = True
                extra["source_group"] = src_gid

            self._fill_router_entries(
                result,
                router_ids=router_ids,
                part_dims=part_dims,
                tensor_shape=tensor_shape,
                constraints=constraints,
                output_chars=output_chars,
                node_id=node_id,
                node_category="tensor_node",
                dtype_bytes=dtype_bytes,
                extra=extra,
            )

        return result

    def _fill_router_entries(
        self,
        result: Dict[str, object],
        *,
        router_ids: List[int],
        part_dims: List[int],
        tensor_shape: List[int],
        constraints: Dict[str, str],
        output_chars: str,
        node_id: str,
        node_category: str,
        dtype_bytes: int = 1,
        extra: Optional[Dict] = None,
    ) -> None:
        """Iterate over router_ids and compute chunk shape for each."""
        num_dims = len(part_dims)
        cur_idx = [0] * num_dims

        for router_id in router_ids:
            chunk_lo: List[int] = []
            chunk_hi: List[int] = []
            chunk_shape: List[int] = []

            for d in range(len(tensor_shape)):
                if d < num_dims:
                    p_count = part_dims[d]
                    p_idx = cur_idx[d]
                    t_size = tensor_shape[d]

                    align = self._get_alignment(d, output_chars, constraints)
                    start, end = _get_partition_range(t_size, p_count, p_idx, align)
                else:
                    start, end = 0, tensor_shape[d]

                chunk_lo.append(start)
                chunk_hi.append(end)
                chunk_shape.append(end - start)

            num_elements = 1
            for s in chunk_shape:
                num_elements *= s
            num_bytes = num_elements * dtype_bytes

            entry = {
                "node_id": node_id,
                "node_category": node_category,
                "tensor_shape": tensor_shape,
                "partition_dims": part_dims,
                "chunk_shape": chunk_shape,
                "range_lo": chunk_lo,
                "range_hi": chunk_hi,
                "bytes": num_bytes,
            }
            if extra:
                entry.update(extra)

            key = f"router_{router_id}"
            if key not in result:
                result[key] = []
            result[key].append(entry)

            # Advance multi-dim index (row-major order)
            for d in range(num_dims - 1, -1, -1):
                cur_idx[d] += 1
                if cur_idx[d] < part_dims[d]:
                    break
                cur_idx[d] = 0

    @staticmethod
    def _get_alignment(
        dim_idx: int, output_chars: str, constraints: Dict[str, str]
    ) -> int:
        if dim_idx < len(output_chars):
            char = output_chars[dim_idx]
            constraint = constraints.get(char, "")
            if constraint.startswith("aligned:"):
                try:
                    return int(constraint.split(":")[1])
                except (IndexError, ValueError):
                    pass
        return 1

    @staticmethod
    def _get_output_shape(node: Dict, graph: Dict) -> List[int]:
        """Get tensor shape for a compute node's output."""
        tensors = graph["tensor_registry"]["tensors"]
        output_edges = node.get("output_edges", [])
        edges = graph["edges"]
        for eid in output_edges:
            edge = edges.get(eid) if isinstance(edges, dict) else None
            if edge:
                tensor_ref = edge["tensor_ref"]
                return list(tensors[tensor_ref]["shape"])
        # Fallback: try input edges
        input_edges = node.get("input_edges", [])
        for eid in input_edges:
            edge = edges.get(eid) if isinstance(edges, dict) else None
            if edge:
                tensor_ref = edge["tensor_ref"]
                return list(tensors[tensor_ref]["shape"])
        return []

    @staticmethod
    def _get_tensor_ref(node: Dict, graph: Dict) -> str:
        """Get tensor_ref for a tensor node (dram)."""
        edges = graph["edges"]
        # activation_write → input edge, others → output edge
        if node["operation_type"] == "activation_write":
            edge_candidates = node.get("input_edges", [])
        else:
            edge_candidates = node.get("output_edges", [])

        for eid in edge_candidates:
            edge = edges.get(eid) if isinstance(edges, dict) else None
            if edge:
                return edge["tensor_ref"]

        # Fallback: try both directions
        all_edges = node.get("output_edges", []) + node.get("input_edges", [])
        for eid in all_edges:
            edge = edges.get(eid) if isinstance(edges, dict) else None
            if edge:
                return edge["tensor_ref"]

        raise ValueError(f"Cannot find tensor_ref for node '{node['node_id']}'")
