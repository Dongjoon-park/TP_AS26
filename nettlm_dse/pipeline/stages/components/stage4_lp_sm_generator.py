"""
Stage 4 LP-SM Generator - Auto-generate simulation partitioning.
"""

import heapq
import json
import logging
import operator
import random
from functools import reduce
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

import orjson

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


INIT_LP_SM_CHOICES = ("random", "reference")
REFERENCE_SEED = 42


def generate_init_lp_sm(
    workspace_manager: WorkspaceManager,
    workspace_name: str,
    hardware_config: Dict,
    init_lp_sm: str = "random",
    seed: Optional[int] = None,
) -> Path:
    """Write stage_4_simulation/LP-SM.json for the chosen --init-lp-sm and return its path.

    random:    roofline core counts; partition_dims and core/DRAM placement drawn from
               the seed. Without a seed a new one is drawn each run. Either way the
               seed is recorded in _meta.seed, so --seed <it> reproduces the LP-SM.
    reference: the 2025 generator with seed 42. For bert-block on 36core_12dram its
               router_ids/partition_dims are the LP-SM in the NetTLMSim manual (slides
               r2.4). seed is ignored.
    Both modes write logical_ids numbered by assign_logical_ids. The simulation reads only
    router_ids and partition_dims; logical_ids feed the layer-mapping plot and the
    optional pass_info_lid.json.
    """
    if init_lp_sm not in INIT_LP_SM_CHOICES:
        raise ValueError(f"init_lp_sm must be one of {INIT_LP_SM_CHOICES}, got {init_lp_sm!r}")
    if init_lp_sm == "reference":
        from nettlm_dse.pipeline.stages.components.stage4_lp_sm_generator_reference import (
            Stage4LPSMGenerator as ReferenceLPSMGenerator,
        )

        path = ReferenceLPSMGenerator(
            workspace_manager, workspace_name, seed=REFERENCE_SEED
        ).generate(hardware_config)
        lp_sm = json.loads(Path(path).read_text(encoding="utf-8"))
        lp_sm["_meta"].update({"init_lp_sm": "reference", "seed": REFERENCE_SEED})
        stage3_path = workspace_manager.get_stage_path(workspace_name, "layer_grouping")
        graphs = {
            group_key: ConfigManager.load_config(stage3_path / f"{group_key}.json")
            for group_key in lp_sm["partitions"]
        }
        assign_logical_ids(lp_sm["partitions"], graphs)
        ReferenceLPSMGenerator._save_lp_sm_custom(path, lp_sm)
        return Path(path)
    return Stage4LPSMGenerator(workspace_manager, workspace_name, seed=seed).generate(hardware_config)


def assign_logical_ids(partitions: Dict, graphs: Dict[str, Dict]) -> None:
    """Add logical_ids to the LP-SM partitions in place, the same way for every --init-lp-sm.

    Within each layer group, compute nodes are numbered from 0 in DAG order (ties in
    graph order), one id per partition; activation tensors are then numbered from 0
    in DAG order. A referenced tensor takes one id per DRAM of its source tensor.
    Weight tensors get none. partitions and graphs are keyed "layer_group_<i>",
    in group order.
    """
    gen = Stage4LPSMGenerator
    dram_count: Dict[str, int] = {}  # tensor_ref -> DRAMs of its latest producer group
    for group_key, part in partitions.items():
        graph = graphs[group_key]
        compute_nodes = part.get("compute_nodes", {})
        tensor_nodes = part.get("tensor_nodes", {})

        compute_topo = gen._get_compute_topo_order(graph)
        logical_id = 0
        for nid in compute_topo:
            if nid in compute_nodes:
                n = len(compute_nodes[nid]["router_ids"])
                compute_nodes[nid]["logical_ids"] = list(range(logical_id, logical_id + n))
                logical_id += n

        tensors = graph.get("tensor_registry", {}).get("tensors", {})
        for nid, entry in tensor_nodes.items():
            if entry.get("is_reference") or nid not in graph["nodes"]:
                continue
            tensor_ref = gen._get_tensor_ref_for_node(graph["nodes"][nid], graph)
            if tensor_ref and not tensors.get(tensor_ref, {}).get("is_weight", False):
                dram_count[tensor_ref] = len(entry.get("router_ids", []))

        tensor_topo = gen._get_tensor_topo_order(graph, compute_topo)
        logical_id = 0
        for nid in tensor_topo:
            entry = tensor_nodes.get(nid)
            if entry is None:
                continue
            if entry.get("is_reference"):
                tensor_ref = gen._get_tensor_ref_for_node(graph["nodes"][nid], graph)
                n = max(dram_count.get(tensor_ref, 0) if tensor_ref else 0, 1)
            else:
                n = len(entry.get("router_ids", []))
            if n > 0:
                entry["logical_ids"] = list(range(logical_id, logical_id + n))
                logical_id += n


class Stage4LPSMGenerator:
    """Generate LP-SM configuration for Stage 4 (Partitioning).

    Core counts come from a roofline score. partition_dims (among the valid
    partitions) and the core/DRAM placement are drawn from self.rng, so the seed
    selects the LP-SM (--init-lp-sm random). Without a seed a new one is drawn;
    it is saved in _meta.seed.
    """

    DEFAULT_DRAM_POOL_RATIO = 0.25
    DEFAULT_MAC_UNITS = 1024
    DEFAULT_CLK_PERIOD = "1ns"

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        workspace_name: str,
        dram_pool_ratio: float = DEFAULT_DRAM_POOL_RATIO,
        seed: Optional[int] = None,
    ):
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.dram_pool_ratio = dram_pool_ratio
        self.seed = seed if seed is not None else random.SystemRandom().randrange(1, 2**31)
        self.stage3_path = workspace_manager.get_stage_path(workspace_name, "layer_grouping")
        self.rng = random.Random(self.seed)
        logger.info(f"Random LP-SM (partition_dims and placement) with seed {self.seed}")

    @staticmethod
    def _get_edge_safely(graph: Dict, edge_id: str, node: Dict) -> Optional[Dict]:
        edge = graph["edges"].get(edge_id)
        if not edge:
            node_id = node["node_id"]
            is_write = node["operation_type"] == "activation_write"
            for _eid, e in graph["edges"].items():
                if (is_write and e["target_node"] == node_id) or \
                   (not is_write and e["source_node"] == node_id):
                    return e
        return edge

    @staticmethod
    def _get_compute_topo_order(graph: Dict) -> List[str]:
        """Topological sort of compute nodes (Kahn's algorithm).
        Tie-breaking by JSON insertion order (order nodes appear in graph["nodes"]).
        """
        nodes = graph["nodes"]
        edges = graph["edges"]

        compute_nids = [nid for nid, n in nodes.items() if n["resource_type"] == "core"]
        compute_set = set(compute_nids)
        json_order = {nid: i for i, nid in enumerate(compute_nids)}

        predecessors: Dict[str, Set[str]] = {nid: set() for nid in compute_nids}
        successors_map: Dict[str, List[str]] = {nid: [] for nid in compute_nids}
        for edge in edges.values():
            src, tgt = edge["source_node"], edge["target_node"]
            if src in compute_set and tgt in compute_set:
                predecessors[tgt].add(src)
                successors_map[src].append(tgt)

        in_degree = {nid: len(preds) for nid, preds in predecessors.items()}
        heap = [(json_order[nid], nid) for nid, d in in_degree.items() if d == 0]
        heapq.heapify(heap)

        result = []
        while heap:
            _, nid = heapq.heappop(heap)
            result.append(nid)
            for succ in successors_map[nid]:
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    heapq.heappush(heap, (json_order[succ], succ))

        # Fallback: append remaining nodes in JSON order (handles cycles / isolated nodes)
        visited = set(result)
        for nid in compute_nids:
            if nid not in visited:
                result.append(nid)

        return result

    @staticmethod
    def _get_tensor_topo_order(graph: Dict, compute_topo_order: List[str]) -> List[str]:
        """Order activation (non-weight) DRAM nodes by DAG position.

        Sort key: (compute_level, read_before_write, json_order)
        - activation_read: level = min compute_pos of consumer nodes
        - activation_write: level = max compute_pos of producer nodes
        Tie-breaking by JSON insertion order.
        """
        nodes = graph["nodes"]
        edges = graph["edges"]
        compute_pos = {nid: i for i, nid in enumerate(compute_topo_order)}

        tensor_nids = [
            nid for nid, n in nodes.items()
            if n["resource_type"] == "dram"
            and n["operation_type"] in ("activation_read", "activation_write")
        ]
        json_order = {nid: i for i, nid in enumerate(tensor_nids)}

        def sort_key(nid):
            node = nodes[nid]
            if node["operation_type"] == "activation_read":
                level = float('inf')
                for eid in node.get("output_edges", []):
                    e = edges.get(eid)
                    if e and e["target_node"] in compute_pos:
                        level = min(level, compute_pos[e["target_node"]])
                level = level if level != float('inf') else 0
                return (level, 0, json_order[nid])  # reads before writes at same level
            else:  # activation_write
                level = -1
                for eid in node.get("input_edges", []):
                    e = edges.get(eid)
                    if e and e["source_node"] in compute_pos:
                        level = max(level, compute_pos[e["source_node"]])
                level = level if level >= 0 else 0
                return (level, 1, json_order[nid])

        return sorted(tensor_nids, key=sort_key)

    def generate(self, hardware_config: Dict) -> Path:
        logger.info("Generating Stage 4 LP-SM (minimal partitioning format)")

        stage_result_path = self.stage3_path / "stage_result.json"
        stage_result = ConfigManager.load_config(stage_result_path)

        group_ids = stage_result["data"]["group_ids"]
        all_graphs = {}
        for i in group_ids:
            group_path = self.stage3_path / f"layer_group_{i}.json"
            all_graphs[f"layer_group_{i}"] = ConfigManager.load_config(group_path)

        hardware_json_path = Path(f"workspaces/manual/{self.workspace_name}/hardware.json")
        if not hardware_json_path.exists():
            component_mapping = []
        else:
            with open(hardware_json_path, "rb") as f:
                hardware_json = orjson.loads(f.read())
            component_mapping = hardware_json.get("component_mapping", [])

        partitions_section = self._create_partitions_section(
            stage_result, all_graphs, hardware_config, component_mapping
        )

        lp_sm_config = {
            "_meta": {
                "stage": "simulation",
                "description": "Simulation config with partitions only",
                "dependencies": {
                    "graph": "../stage_1_setup/graph.json",
                    "grouping": "../stage_3_layer_grouping/grouping_config.json",
                    "hardware": "../hardware.json",
                },
                "init_lp_sm": "random",
                "seed": self.seed,
            },
            "partitions": partitions_section,
        }

        stage4_path = self.workspace_manager.get_stage_path(self.workspace_name, "simulation")
        lp_sm_path = stage4_path / "LP-SM.json"
        ConfigManager.save_config_compact(lp_sm_path, lp_sm_config)
        logger.info(f"Stage 4 LP-SM saved to {lp_sm_path}")

        return lp_sm_path

    def _convert_to_router_ids(self, logical_ids: List[int], component_mapping: List[Dict]) -> List[int]:
        core_entries = sorted([e for e in component_mapping if e["type"] == "core"], key=lambda x: x["router_id"])
        dram_entries = sorted([e for e in component_mapping if e["type"] == "dram"], key=lambda x: x["router_id"])
        
        num_cores = len(core_entries)
        logical_to_physical = {}
        
        for idx, entry in enumerate(core_entries):
            logical_to_physical[idx] = entry["router_id"]
        for idx, entry in enumerate(dram_entries):
            logical_to_physical[num_cores + idx] = entry["router_id"]
            
        return [logical_to_physical.get(lid, lid) for lid in logical_ids]

    def _parse_freq_from_period(self, period_str: str) -> float:
        if not period_str or not isinstance(period_str, str): return 1.0
        val_str = period_str.lower().replace("ns", "").strip()
        try:
            val = float(val_str)
            return 1.0 / val if val != 0 else 1.0
        except ValueError: return 1.0

    def _create_partitions_section(
        self, stage3_result: Dict, all_graphs: Dict, hw_config: Dict, component_mapping: List[Dict]
    ) -> Dict:
        group_ids = stage3_result["data"]["group_ids"]
        num_cores = hw_config["components"]["num_cores"]
        num_drams = hw_config["components"]["num_drams"]
        tensor_ownership = stage3_result["data"]["tensor_ownership"]

        # HW Metrics
        core_config = hw_config.get("core_config", {})
        timing_config = hw_config.get("timing_config", {})
        
        num_mac_units = core_config.get("num_mac_units_per_core", self.DEFAULT_MAC_UNITS)
        noc_clk = timing_config.get("noc_clk_period", self.DEFAULT_CLK_PERIOD)
        core_clk = timing_config.get("core_clk_period", self.DEFAULT_CLK_PERIOD)

        noc_freq = self._parse_freq_from_period(noc_clk)
        core_freq = self._parse_freq_from_period(core_clk)

        core_bw_gbps = noc_freq * 32.0
        core_gflops = num_mac_units * core_freq

        logger.info(
            f"Metrics: Core {core_gflops:.1f} GFLOPS, NoC {core_bw_gbps:.1f} GB/s"
        )

        partitions = {}
        # Track tensor_ref -> router_ids across all groups for inter-group DRAM exclusion
        global_tensor_dram_map: Dict[str, List[int]] = {}

        for group_id in group_ids:
            graph = all_graphs[f"layer_group_{group_id}"]

            # 1. Compute Nodes
            compute_nodes = self._create_compute_nodes_minimal(
                group_id, graph, num_cores, component_mapping, core_bw_gbps, core_gflops
            )

            # 2. Tensor Nodes (with inter-group DRAM exclusion)
            tensor_nodes = self._create_tensor_nodes_synced(
                group_id, graph, num_drams, num_cores, tensor_ownership,
                component_mapping, global_tensor_dram_map
            )

            partitions[f"layer_group_{group_id}"] = {
                "compute_nodes": compute_nodes,
                "tensor_nodes": tensor_nodes,
            }

        assign_logical_ids(partitions, all_graphs)
        return partitions

    # ... [Helper methods _get_compute_nodes, _calculate_data_bytes, _allocate_pes_roofline, _create_compute_nodes_minimal remain same] ...
    def _get_compute_nodes(self, graph: Dict, group_id: int) -> Dict:
        return {nid: n for nid, n in graph["nodes"].items() if n["resource_type"] == "core"}

    def _calculate_data_bytes(self, node_info: Dict, graph: Dict) -> Tuple[int, int]:
        inp, out = 0, 0
        edges = graph.get("edges", {})
        tensors = graph.get("tensor_registry", {}).get("tensors", {})
        for eid in node_info.get("input_edges", []):
            if edges.get(eid, {}).get("tensor_ref"):
                inp += tensors.get(edges[eid]["tensor_ref"], {}).get("num_bytes", 0)
        for eid in node_info.get("output_edges", []):
            if edges.get(eid, {}).get("tensor_ref"):
                out += tensors.get(edges[eid]["tensor_ref"], {}).get("num_bytes", 0)
        return inp, out

    def _allocate_pes_roofline(self, compute_nodes: Dict, graph: Dict, total_pes: int, bw: float, gflops: float) -> Dict:
        scores = []
        for nid, node in compute_nodes.items():
            ops = node.get("ops", 0) or 0
            inp, out = self._calculate_data_bytes(node, graph)
            t_comp = ops / (gflops * 1e9)
            t_comm = max(inp, out) / (bw * 1e9)
            scores.append({"id": nid, "score": max(t_comp, t_comm), "alloc": 1, "rem": 0.0})
            
        rem_cores = total_pes - len(scores)
        if rem_cores > 0:
            total_score = sum(s["score"] for s in scores)
            if total_score > 0:
                for s in scores:
                    ratio = s["score"] / total_score
                    exact = ratio * rem_cores
                    base = int(exact)
                    s["alloc"] += base
                    s["rem"] = exact - base
                scores.sort(key=lambda x: x["rem"], reverse=True)
                for i in range(total_pes - sum(s["alloc"] for s in scores)):
                    scores[i]["alloc"] += 1
            else:
                div, mod = divmod(rem_cores, len(scores))
                for i, s in enumerate(scores):
                    s["alloc"] += div + (1 if i < mod else 0)
        return {s["id"]: s["alloc"] for s in scores}

    def _create_compute_nodes_minimal(self, group_id: int, graph: Dict, total_pes: int, component_mapping: List[Dict], bw: float, gflops: float) -> Dict:
        nodes = self._get_compute_nodes(graph, group_id)
        if not nodes: return {}
        alloc = self._allocate_pes_roofline(nodes, graph, total_pes, bw, gflops)
        result = {}
        offset = 0
        # Placement: a seeded shuffle of all cores, taken in node-name order
        core_order = list(range(total_pes))
        self.rng.shuffle(core_order)
        for nid, node in sorted(nodes.items()):
            n = alloc[nid]
            lids = core_order[offset:offset + n]
            offset += n
            rids = self._convert_to_router_ids(lids, component_mapping)
            shape = self._node_output_shape(node, graph)
            locked, aligned = self._parse_constraints(node, shape)
            dims = self._random_partition_dims(f"layer_group_{group_id}/{nid}", n, shape, locked, aligned)
            if dims is None:
                dims = self._generate_context_aware_partition(node, n, graph, {})
            result[nid] = {"router_ids": rids, "partition_dims": dims}

        return result

    # ... [Helper methods _get_prime_factors, _get_even_partition_dims, _generate_context_aware_partition] ...
    def _get_prime_factors(self, n: int) -> List[int]:
        factors = []
        d = 2; temp = n
        while d * d <= temp:
            while temp % d == 0:
                factors.append(d); temp //= d
            d += 1
        if temp > 1: factors.append(temp)
        factors.sort(reverse=True)
        return factors

    def _get_even_partition_dims(self, total_parts: int, rank: int, locked_indices: Set[int] = None) -> List[int]:
        if rank == 0: return []
        if rank == 1: return [total_parts]
        dims = [1] * rank
        if not locked_indices: locked_indices = set()
        allowed_indices = [i for i in range(rank) if i not in locked_indices]
        if not allowed_indices: return dims

        for f in self._get_prime_factors(total_parts):
            best_idx = allowed_indices[0]
            min_val = dims[best_idx]
            for idx in allowed_indices:
                if dims[idx] < min_val:
                    min_val = dims[idx]
                    best_idx = idx
            dims[best_idx] *= f
        return dims

    def _node_output_shape(self, node: Dict, graph: Dict) -> List[int]:
        """Shape the node's partition_dims index: input tensor for activation_write, else output."""
        if node["operation_type"] == "activation_write":
            edge_candidates = node.get("input_edges", [])
        else:
            edge_candidates = node.get("output_edges", [])
        for eid in edge_candidates:
            e = self._get_edge_safely(graph, eid, node)
            if e:
                return graph["tensor_registry"]["tensors"][e["tensor_ref"]]["shape"]
        return []

    def _all_factorizations(self, n: int, rank: int) -> List[List[int]]:
        """Every ordered way to write n as a product of rank factors, in lexicographic order."""
        if rank == 1:
            return [[n]]
        result = []
        for i in range(1, n + 1):
            if n % i == 0:
                for sub in self._all_factorizations(n // i, rank - 1):
                    result.append([i] + sub)
        return result

    def _random_partition_dims(
        self, label: str, num_parts: int, shape: List[int],
        locked_dims: Set[int], aligned_dims: Dict[int, int],
    ) -> Optional[List[int]]:
        """Seeded random choice among the valid partitions of num_parts; None if there is none.

        Valid: no_split dims stay 1, aligned:N dims get at most size/N parts, and no dim
        gets more parts than its size. Uneven splits are allowed (512 / 3 -> 171, 171, 170).
        """
        rank = max(len(shape), 1)
        candidates = [
            dims for dims in self._all_factorizations(num_parts, rank)
            if all(
                (i not in locked_dims or d == 1)
                and (i not in aligned_dims or d <= aligned_dims[i])
                and (not shape or d <= shape[i])
                for i, d in enumerate(dims)
            )
        ]
        if not candidates:
            logger.warning(f"{label}: no valid partition of {num_parts} for shape {shape}; using even split")
            return None
        return self._choose_partition(label, candidates)

    def _choose_partition(self, label: str, candidates: List[List[int]]) -> List[int]:
        """The only consumer of self.rng: one draw per node, in a fixed order."""
        return list(self.rng.choice(candidates))

    def _parse_constraints(self, node: Dict, output_shape: List[int]) -> Tuple[Set[int], Dict[int, int]]:
        """Parse partition constraints into locked_dims and aligned_dims.

        Returns:
            (locked_dims, aligned_dims) where:
            - locked_dims: set of dim indices with no_split
            - aligned_dims: dict of dim_index -> max_partitions allowed by aligned:N
        """
        constraints = node.get("partition_constraints", {})
        locked_dims: Set[int] = set()
        aligned_dims: Dict[int, int] = {}

        if not constraints:
            return locked_dims, aligned_dims

        einsum = node.get("einsum_equation", "")
        if "->" not in einsum:
            return locked_dims, aligned_dims

        out_chars = einsum.split("->")[1].strip().replace(" ", "")
        for i, char in enumerate(out_chars):
            constraint = constraints.get(char)
            if not constraint:
                continue
            if constraint == "no_split":
                locked_dims.add(i)
            elif constraint.startswith("aligned:"):
                alignment = int(constraint.split(":")[1])
                if i < len(output_shape) and output_shape[i] % alignment == 0:
                    aligned_dims[i] = output_shape[i] // alignment
                else:
                    # alignment not satisfiable -> lock this dim
                    locked_dims.add(i)

        return locked_dims, aligned_dims

    def _get_even_partition_dims_aligned(
        self, total_parts: int, rank: int,
        locked_indices: Set[int], aligned_limits: Dict[int, int]
    ) -> List[int]:
        """Like _get_even_partition_dims but also respects aligned:N max partition limits."""
        if rank == 0: return []
        if rank == 1:
            if 0 in locked_indices:
                return [1]
            if 0 in aligned_limits:
                return [min(total_parts, aligned_limits[0])]
            return [total_parts]

        dims = [1] * rank
        allowed_indices = [i for i in range(rank) if i not in locked_indices]
        if not allowed_indices: return dims

        for f in self._get_prime_factors(total_parts):
            best_idx = None
            min_val = float('inf')
            for idx in allowed_indices:
                new_val = dims[idx] * f
                # Check aligned limit
                if idx in aligned_limits and new_val > aligned_limits[idx]:
                    continue
                if dims[idx] < min_val:
                    min_val = dims[idx]
                    best_idx = idx
            if best_idx is not None:
                dims[best_idx] *= f
            # else: factor cannot be placed (all dims at limit), skip it

        return dims

    def _generate_context_aware_partition(self, node: Dict, num_res: int, graph: Dict, ctx: Dict) -> List[int]:
        # Identify rank & Constraints
        output_shape = []

        if node["operation_type"] == "activation_write":
            edge_candidates = node.get("input_edges", [])
        else:
            edge_candidates = node.get("output_edges", [])

        for eid in edge_candidates:
            e = self._get_edge_safely(graph, eid, node)
            if e:
                output_shape = graph["tensor_registry"]["tensors"][e["tensor_ref"]]["shape"]
                break
        rank = len(output_shape) if output_shape else 1
        if rank == 0: rank = 1

        locked_dims, aligned_dims = self._parse_constraints(node, output_shape)

        # Compute Node -> Even Split (with aligned constraints)
        if node.get("resource_type") == "core":
            if aligned_dims:
                return self._get_even_partition_dims_aligned(num_res, rank, locked_dims, aligned_dims)
            return self._get_even_partition_dims(num_res, rank, locked_dims)

        # Tensor Node -> Follow Source
        final_dims = None
        if node["operation_type"] == "activation_write": # Follow Producer
            for eid in node.get("input_edges", []):
                e = self._get_edge_safely(graph, eid, node)
                if e and e["source_node"] in ctx:
                    prod_dims = ctx[e["source_node"]]
                    total = reduce(operator.mul, prod_dims, 1)
                    if len(prod_dims) == rank: final_dims = list(prod_dims)
                    else: final_dims = self._get_even_partition_dims_aligned(total, rank, locked_dims, aligned_dims)
                    break
        elif node["operation_type"] == "activation_read": # Follow Consumer
             for eid in node.get("output_edges", []):
                e = self._get_edge_safely(graph, eid, node)
                if e and e["target_node"] in ctx:
                    cons_dims = ctx[e["target_node"]]
                    if len(cons_dims) == rank: final_dims = list(cons_dims)
                    else:
                        total = reduce(operator.mul, cons_dims, 1)
                        final_dims = self._get_even_partition_dims_aligned(total, rank, locked_dims, aligned_dims)
                    break

        # Validate aligned constraints on final_dims
        if final_dims and aligned_dims:
            for dim_idx, max_parts in aligned_dims.items():
                if dim_idx < len(final_dims) and final_dims[dim_idx] > max_parts:
                    # Clamp and redistribute
                    total = reduce(operator.mul, final_dims, 1)
                    final_dims = self._get_even_partition_dims_aligned(total, rank, locked_dims, aligned_dims)
                    break

        return final_dims if final_dims else [1]*rank

    # ==================================================================================
    # NEW: Fully Synced Tensor Node Creator
    # ==================================================================================
    @staticmethod
    def _get_tensor_ref_for_node(node: Dict, graph: Dict) -> Optional[str]:
        """Get tensor_ref from a DRAM node's edges."""
        if node["operation_type"] == "activation_write":
            edge_id = node["input_edges"][0] if node.get("input_edges") else None
        else:
            edge_id = node["output_edges"][0] if node.get("output_edges") else None
        if not edge_id:
            return None
        edge = Stage4LPSMGenerator._get_edge_safely(graph, edge_id, node)
        return edge["tensor_ref"] if edge else None

    def _create_tensor_nodes_synced(
        self,
        group_id: int,
        graph: Dict,
        num_drams: int,
        num_cores: int,
        tensor_ownership: Dict,
        component_mapping: List[Dict],
        global_tensor_dram_map: Dict[str, List[int]],
    ) -> Dict:
        """
        Create tensor nodes ensuring partition_dims product equals len(router_ids).
        Handles inter-group references and excludes their DRAMs from the local pool.
        Updates global_tensor_dram_map with this group's assignments for subsequent groups.
        """
        tensor_nodes = {}

        # 1. Collect all DRAM nodes and classify: weight / activation(local) / inter-group
        weight_nodes = []     # (nid, node) - don't consume exclusive DRAM slots
        activation_nodes = [] # (nid, node) - exclusively partition available DRAMs
        occupied_drams: set = set()  # DRAMs occupied by inter-group references

        for nid, node in graph["nodes"].items():
            if node["resource_type"] != "dram":
                continue

            tensor_ref = self._get_tensor_ref_for_node(node, graph)
            if not tensor_ref:
                continue

            tensor_info = graph["tensor_registry"]["tensors"].get(tensor_ref, {})

            # Weight tensors: treated as free (don't consume exclusive DRAM budget)
            if tensor_info.get("is_weight", False):
                weight_nodes.append((nid, node))
                continue

            # Check inter-group ownership
            if tensor_ref in tensor_ownership:
                ownership = tensor_ownership[tensor_ref]
                producer_group = ownership.get("producer_group")
                if producer_group is not None and producer_group != group_id:
                    tensor_nodes[nid] = {
                        "is_reference": True,
                        "source_group": producer_group,
                    }
                    # Mark DRAMs occupied by the source tensor
                    if tensor_ref in global_tensor_dram_map:
                        occupied_drams.update(global_tensor_dram_map[tensor_ref])
                    logger.debug(
                        f"Tensor '{tensor_ref}' (node '{nid}') produced by group {producer_group}, "
                        f"occupies DRAMs {global_tensor_dram_map.get(tensor_ref, [])}"
                    )
                    continue

            activation_nodes.append((nid, node))

        # 2. Identify DRAM physical IDs and exclude occupied ones
        dram_entries = sorted([e for e in component_mapping if e["type"] == "dram"], key=lambda x: x["router_id"])
        if not dram_entries:
            all_dram_ids = [num_cores + i for i in range(num_drams)]
        else:
            all_dram_ids = [e["router_id"] for e in dram_entries]

        # Available DRAMs = all DRAMs - occupied by inter-group refs
        available_dram_ids = [pid for pid in all_dram_ids if pid not in occupied_drams]
        # When the referenced tensors hold (almost) every DRAM, share all DRAMs rather than
        # leave a local tensor without one: pass_info would drop that tensor's traffic.
        num_local_tensors = len(
            {self._get_tensor_ref_for_node(node, graph) for _, node in activation_nodes} - {None}
        )
        if len(available_dram_ids) < num_local_tensors:
            logger.info(
                f"Group {group_id}: {len(available_dram_ids)} free DRAMs for {num_local_tensors} "
                f"local tensors; sharing all {len(all_dram_ids)} DRAMs"
            )
            available_dram_ids = list(all_dram_ids)
        num_available = len(available_dram_ids)

        if occupied_drams:
            logger.info(
                f"Group {group_id}: {len(occupied_drams)} DRAMs occupied by inter-group refs, "
                f"{num_available} available for local tensors"
            )

        # Random placement: shuffle the pool; weights and activations then take it in order
        available_dram_ids = list(available_dram_ids)
        self.rng.shuffle(available_dram_ids)

        # 3. Weight nodes: assign first available DRAM, partition [1]*rank
        first_dram = available_dram_ids[0] if available_dram_ids else all_dram_ids[0]
        for nid, node in weight_nodes:
            output_shape = []
            if node["operation_type"] == "activation_write":
                edge_candidates = node.get("input_edges", [])
            else:
                edge_candidates = node.get("output_edges", [])
            for eid in edge_candidates:
                e = self._get_edge_safely(graph, eid, node)
                if e:
                    output_shape = graph["tensor_registry"]["tensors"][e["tensor_ref"]]["shape"]
                    break
            rank = len(output_shape) if output_shape else 1
            if rank == 0: rank = 1
            tensor_nodes[nid] = {
                "router_ids": [first_dram],
                "partition_dims": [1] * rank,
            }

        # 4. Group activation nodes by tensor_ref (read/write of same tensor share DRAMs)
        unique_tensors: Dict[str, Dict] = {}
        node_to_tref: Dict[str, str] = {}

        for nid, node in activation_nodes:
            tensor_ref = self._get_tensor_ref_for_node(node, graph)
            if not tensor_ref:
                continue
            node_to_tref[nid] = tensor_ref

            if tensor_ref in unique_tensors:
                unique_tensors[tensor_ref]["nids"].append(nid)
                continue

            t_info = graph["tensor_registry"]["tensors"].get(tensor_ref, {})
            num_bytes = t_info.get("num_bytes", 0)
            output_shape = t_info.get("shape", [])
            rank = len(output_shape) if output_shape else 1
            if rank == 0: rank = 1
            locked_dims, aligned_dims = self._parse_constraints(node, output_shape)
            unique_tensors[tensor_ref] = {
                "nids": [nid],
                "num_bytes": num_bytes,
                "output_shape": output_shape,
                "rank": rank,
                "locked_dims": locked_dims,
                "aligned_dims": aligned_dims,
            }

        # Build meta per unique tensor for allocation
        tensor_meta = []
        for tref, info in unique_tensors.items():
            tensor_meta.append((
                tref, None, info["num_bytes"], info["output_shape"],
                info["rank"], info["locked_dims"], info["aligned_dims"],
            ))

        # Constraint-aware proportional allocation across AVAILABLE DRAMs only
        dram_alloc = self._allocate_drams_constraint_aware(tensor_meta, num_available)

        # Build per-tensor DRAM assignment from available pool
        tensor_assignments: Dict[str, Dict] = {}
        dram_offset = 0
        for tref, _, _, output_shape, rank, locked_dims, aligned_dims in tensor_meta:
            alloc_count = dram_alloc[tref]

            label = f"layer_group_{group_id}/{unique_tensors[tref]['nids'][0]}"
            final_dims = self._random_partition_dims(
                label, alloc_count, output_shape, locked_dims, aligned_dims
            )
            if final_dims is None:
                if aligned_dims:
                    final_dims = self._get_even_partition_dims_aligned(alloc_count, rank, locked_dims, aligned_dims)
                else:
                    final_dims = self._get_even_partition_dims(alloc_count, rank, locked_dims)
            final_count = reduce(operator.mul, final_dims, 1)

            # Wrap around when partitions outnumber DRAMs (tensors then share DRAMs)
            assigned_router_ids = [
                available_dram_ids[(dram_offset + i) % len(available_dram_ids)]
                for i in range(final_count)
            ] if available_dram_ids else []
            dram_offset += final_count

            if len(assigned_router_ids) != final_count:
                logger.warning(f"Tensor {tref} partition mismatch! Dims: {final_dims} vs RouterIDs: {len(assigned_router_ids)}")

            tensor_assignments[tref] = {
                "router_ids": assigned_router_ids,
                "partition_dims": final_dims,
            }
            # Register in global map for subsequent groups
            global_tensor_dram_map[tref] = assigned_router_ids

        # Assign to all activation nodes (read/write of same tensor get same assignment)
        for nid, _ in activation_nodes:
            tref = node_to_tref.get(nid)
            if tref and tref in tensor_assignments:
                tensor_nodes[nid] = dict(tensor_assignments[tref])

        return tensor_nodes

    def _allocate_drams_constraint_aware(
        self, node_meta: List[Tuple], num_drams: int
    ) -> Dict[str, int]:
        """Allocate DRAMs proportionally by size, respecting constraints.

        Guarantees sum of all allocations == num_drams by redistributing
        any surplus from constraint-capped tensors to uncapped ones.
        """
        if not node_meta:
            return {}

        n = len(node_meta)
        sizes = {nid: sz for nid, _, sz, _, _, _, _ in node_meta}

        # Compute constraint max for each tensor (max partition product achievable)
        constraint_max = {}
        for nid, _, _, _, rank, locked_dims, aligned_dims in node_meta:
            if aligned_dims:
                max_product = 1
                for i in range(rank):
                    if i in locked_dims:
                        continue
                    elif i in aligned_dims:
                        max_product *= aligned_dims[i]
                    else:
                        max_product *= num_drams  # effectively uncapped
                constraint_max[nid] = min(max_product, num_drams)
            else:
                # Only locked dims reduce the max
                free_dims = rank - len(locked_dims)
                constraint_max[nid] = num_drams if free_dims > 0 else 1

        # Iterative allocation: proportional with constraint caps
        alloc: Dict[str, int] = {}
        remaining_drams = num_drams
        remaining_nodes = list(sizes.keys())

        for _ in range(n):
            if not remaining_nodes or remaining_drams <= 0:
                break

            rem_size = sum(sizes[nid] for nid in remaining_nodes)
            newly_capped = []

            for nid in remaining_nodes:
                if nid in alloc:
                    continue
                if rem_size > 0:
                    ideal = max(1, round((sizes[nid] / rem_size) * remaining_drams))
                else:
                    ideal = max(1, remaining_drams // len(remaining_nodes))

                cap = constraint_max[nid]
                if ideal > cap:
                    alloc[nid] = cap
                    remaining_drams -= cap
                    newly_capped.append(nid)

            if not newly_capped:
                # No caps hit - do final proportional distribution
                rem_nodes = [nid for nid in remaining_nodes if nid not in alloc]
                rem_size = sum(sizes[nid] for nid in rem_nodes)
                remainders = []

                for nid in rem_nodes:
                    if rem_size > 0:
                        exact = (sizes[nid] / rem_size) * remaining_drams
                    else:
                        exact = remaining_drams / len(rem_nodes)
                    base = max(1, int(exact))
                    alloc[nid] = base
                    remainders.append((nid, exact - base))

                # Distribute leftover by largest remainder
                leftover = remaining_drams - sum(alloc[nid] for nid in rem_nodes)
                remainders.sort(key=lambda x: x[1], reverse=True)
                for i in range(max(0, leftover)):
                    if i < len(remainders):
                        alloc[remainders[i][0]] += 1
                break

            remaining_nodes = [nid for nid in remaining_nodes if nid not in alloc]

        # Ensure any unallocated nodes get at least 1
        for nid in sizes:
            if nid not in alloc:
                alloc[nid] = min(1, constraint_max[nid])

        return alloc

# Backward compatibility
Stage4ConfigGenerator = Stage4LPSMGenerator