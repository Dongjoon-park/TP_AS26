"""
Stage 4 LP-SM Generator - Auto-generate simulation partitioning.
"""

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


class Stage4LPSMGenerator:
    """Generate LP-SM configuration for Stage 4 (Partitioning)."""

    DEFAULT_DRAM_POOL_RATIO = 0.25
    DEFAULT_MAC_UNITS = 1024
    DEFAULT_CLK_PERIOD = "1ns"
    DEFAULT_SEED = 42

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
        self.seed = seed if seed is not None else self.DEFAULT_SEED
        self.stage3_path = workspace_manager.get_stage_path(workspace_name, "layer_grouping")
        self.rng = random.Random(self.seed)
        logger.info(f"Using random seed for partition generation: {self.seed}")

    def _get_edge_safely(self, graph: Dict, edge_id: str, node: Dict) -> Optional[Dict]:
        edge = graph["edges"].get(edge_id)
        if not edge:
            node_id = node["node_id"]
            is_write = node["operation_type"] == "activation_write"
            for _eid, e in graph["edges"].items():
                if (is_write and e["target_node"] == node_id) or \
                   (not is_write and e["source_node"] == node_id):
                    return e
        return edge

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

        # Pre-scan: build tensor_ref -> set of group_ids that use it (activation only)
        tensor_usage_groups: Dict[str, Set[int]] = {}
        for gid in group_ids:
            graph = all_graphs[f"layer_group_{gid}"]
            for nid, node in graph["nodes"].items():
                if node["resource_type"] != "dram":
                    continue
                tref = self._get_tensor_ref_for_node(node, graph)
                if not tref:
                    continue
                t_info = graph["tensor_registry"]["tensors"].get(tref, {})
                if t_info.get("is_weight", False):
                    continue
                tensor_usage_groups.setdefault(tref, set()).add(gid)

        # Identify "shared tensors": activation tensors used by 2+ groups
        shared_tensors = {tref for tref, groups in tensor_usage_groups.items() if len(groups) > 1}
        if shared_tensors:
            logger.info(f"Shared tensors across groups: {shared_tensors}")

        partitions = {}
        # Track tensor_ref -> router_ids across all groups for shared DRAM exclusion
        global_tensor_dram_map: Dict[str, List[int]] = {}

        for group_id in group_ids:
            graph = all_graphs[f"layer_group_{group_id}"]

            # 1. Compute Nodes
            compute_nodes = self._create_compute_nodes_minimal(
                group_id, graph, num_cores, component_mapping, core_bw_gbps, core_gflops
            )

            # 2. Tensor Nodes (with shared/inter-group DRAM exclusion)
            tensor_nodes = self._create_tensor_nodes_synced(
                group_id, graph, num_drams, num_cores, tensor_ownership,
                component_mapping, global_tensor_dram_map, shared_tensors
            )

            partitions[f"layer_group_{group_id}"] = {
                "compute_nodes": compute_nodes,
                "tensor_nodes": tensor_nodes,
            }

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
        for nid, node in sorted(nodes.items()):
            n = alloc[nid]
            lids = list(range(offset, offset + n))
            offset += n
            rids = self._convert_to_router_ids(lids, component_mapping)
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
    def _get_tensor_ref_for_node(self, node: Dict, graph: Dict) -> Optional[str]:
        """Get tensor_ref from a DRAM node's edges."""
        if node["operation_type"] == "activation_write":
            edge_id = node["input_edges"][0] if node.get("input_edges") else None
        else:
            edge_id = node["output_edges"][0] if node.get("output_edges") else None
        if not edge_id:
            return None
        edge = self._get_edge_safely(graph, edge_id, node)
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
        shared_tensors: Set[str] = None,
    ) -> Dict:
        """
        Create tensor nodes ensuring partition_dims product equals len(router_ids).
        Handles inter-group references and excludes their DRAMs from the local pool.
        Also excludes DRAMs of shared tensors already allocated by earlier groups.
        Updates global_tensor_dram_map with this group's assignments for subsequent groups.
        """
        if shared_tensors is None:
            shared_tensors = set()
        tensor_nodes = {}

        # 1. Collect all DRAM nodes and classify: weight / activation(local) / inter-group / shared-reuse
        weight_nodes = []     # (nid, node) - don't consume exclusive DRAM slots
        activation_nodes = [] # (nid, node) - exclusively partition available DRAMs
        occupied_drams: set = set()  # DRAMs occupied by inter-group or shared refs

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

            # Check inter-group ownership (produced by another group)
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
                        f"Tensor '{tensor_ref}' (node '{nid}') inter-group ref from group {producer_group}, "
                        f"occupies DRAMs {global_tensor_dram_map.get(tensor_ref, [])}"
                    )
                    continue

            # Shared tensor already allocated by an earlier group:
            # reuse the same DRAM assignment (don't re-allocate)
            if tensor_ref in shared_tensors and tensor_ref in global_tensor_dram_map:
                # This tensor was produced by this group or is local, but it's shared
                # with other groups and already placed by an earlier group's pass.
                # Reuse the existing placement and mark those DRAMs as occupied.
                existing = global_tensor_dram_map[tensor_ref]
                occupied_drams.update(existing)
                logger.debug(
                    f"Tensor '{tensor_ref}' (node '{nid}') shared, reusing DRAMs {existing} from earlier group"
                )
                # Still need to assign this node the existing router_ids/partition_dims
                # We'll handle this after the main allocation loop
                activation_nodes.append((nid, node))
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
        num_available = len(available_dram_ids)

        if occupied_drams:
            logger.info(
                f"Group {group_id}: {len(occupied_drams)} DRAMs occupied by inter-group/shared refs, "
                f"{num_available} available for local tensors"
            )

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
        #    Separate into: already-placed shared tensors vs new local tensors
        unique_tensors: Dict[str, Dict] = {}      # tensors needing new allocation
        pre_placed_tensors: Dict[str, Dict] = {}   # shared tensors reusing earlier placement
        node_to_tref: Dict[str, str] = {}

        for nid, node in activation_nodes:
            tensor_ref = self._get_tensor_ref_for_node(node, graph)
            if not tensor_ref:
                continue
            node_to_tref[nid] = tensor_ref

            # Already-placed shared tensor: reuse existing assignment
            if tensor_ref in shared_tensors and tensor_ref in global_tensor_dram_map:
                if tensor_ref not in pre_placed_tensors:
                    pre_placed_tensors[tensor_ref] = {"nids": [nid]}
                else:
                    pre_placed_tensors[tensor_ref]["nids"].append(nid)
                continue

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

        # Build meta per unique tensor for NEW allocation only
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
        for tref, _, _, _, rank, locked_dims, aligned_dims in tensor_meta:
            alloc_count = dram_alloc[tref]

            if aligned_dims:
                final_dims = self._get_even_partition_dims_aligned(alloc_count, rank, locked_dims, aligned_dims)
            else:
                final_dims = self._get_even_partition_dims(alloc_count, rank, locked_dims)
            final_count = reduce(operator.mul, final_dims, 1)

            assigned_router_ids = available_dram_ids[dram_offset:dram_offset + final_count]
            dram_offset += final_count

            if len(assigned_router_ids) != final_count:
                logger.warning(f"Tensor {tref} partition mismatch! Dims: {final_dims} vs RouterIDs: {len(assigned_router_ids)}")

            tensor_assignments[tref] = {
                "router_ids": assigned_router_ids,
                "partition_dims": final_dims,
            }
            # Register in global map for subsequent groups
            global_tensor_dram_map[tref] = assigned_router_ids

        # Assign pre-placed shared tensors: reuse existing placement from global map
        for tref, info in pre_placed_tensors.items():
            existing_rids = global_tensor_dram_map[tref]
            t_info = graph["tensor_registry"]["tensors"].get(tref, {})
            output_shape = t_info.get("shape", [])
            rank = len(output_shape) if output_shape else 1
            if rank == 0: rank = 1
            # Reconstruct partition_dims from existing router count
            existing_count = len(existing_rids)
            node_sample = None
            for nid_s in info["nids"]:
                node_sample = graph["nodes"].get(nid_s)
                if node_sample:
                    break
            if node_sample:
                locked_dims, aligned_dims = self._parse_constraints(node_sample, output_shape)
            else:
                locked_dims, aligned_dims = set(), {}
            if aligned_dims:
                dims = self._get_even_partition_dims_aligned(existing_count, rank, locked_dims, aligned_dims)
            else:
                dims = self._get_even_partition_dims(existing_count, rank, locked_dims)
            tensor_assignments[tref] = {
                "router_ids": list(existing_rids),
                "partition_dims": dims,
            }
            logger.info(
                f"Group {group_id}: reusing shared tensor '{tref}' at DRAMs {existing_rids}"
            )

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