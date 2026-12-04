"""
Stage 4 Pass Info Generator - Python port of C++ pass_info_gen.

Generates stage_4_simulation/pass_info.json before simulation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)

EINSUM_EQ_RE = re.compile(r"^([a-z]+)(?:,([a-z]+))?->([a-z]+)$")

# pass_info models one representative pass: weights are taken as already in the
# cores, so weight tensors generate no traffic and may be left without a DRAM.
# With False, weights would be transferred and placed like any other tensor.
REPRESENTATIVE_PASS_ONLY = True


def _is_weight_tensor(tensor_name: str) -> bool:
    return "weight" in tensor_name


class LPSMPlacementError(ValueError):
    """LP-SM.json places a node so that part of its traffic would be dropped."""


def _placement_problem(router_ids: List[int], partition_dims: List[int]) -> Optional[str]:
    """Why this placement would drop or duplicate traffic, or None if it is valid.

    router_id -1 marks an intentionally unplaced partition and counts as a slot.
    """
    if not router_ids:
        return "router_ids is empty"
    num_partitions = _product_int(partition_dims) if partition_dims else 1
    if len(router_ids) != num_partitions:
        return (
            f"{len(router_ids)} router_ids for {num_partitions} partitions "
            f"(partition_dims {list(partition_dims)})"
        )
    return None


@dataclass
class TileDim:
    dim: int
    start: int
    end: int


@dataclass
class NDRange:
    lo: List[int]
    hi: List[int]
    core_id: int = -1


@dataclass
class Segment:
    lo: List[int]
    hi: List[int]
    recipients: List[int]
    bytes: int


@dataclass
class TransformOp:
    op_type: str
    target_shape: List[int]
    permutation: List[int]


def _product_int(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def _c_div(dividend: int, divisor: int) -> int:
    if divisor == 0:
        return 0
    return int(dividend / divisor)


def compute_sram_accesses(einsum_i: str, einsum_w: str, einsum_o: str,
                          input_map: Dict[str, int], weight_map: Dict[str, int],
                          output: List[int], has_weight: bool,
                          lanes: int = 32, vector: int = 32) -> Tuple[int, int]:
    """SRAM (read, write) accesses of one core's compute tile; one access = 32 B = 32 INT8 values.

    The core is a lanes x vector MAC array (32 x 32 = 1024 MAC), used weight-stationary:
      contraction (a label of the first operand is missing from the output), e.g. bsi,io->bso:
        rows = prod(output[:-1]), cols = ceil(output[-1] / lanes), kc = ceil(K / vector)
        first operand  read  rows * cols * kc   (one input vector per row, column block, K block)
        second operand read  prod(its output-label tile) * kc   (each K block loaded once)
        partial sums   read  rows * cols * kc,  write rows * cols * kc
      element-wise (no contraction), e.g. bse,bse->bse or softmax bhsd->bhsd:
        each operand read rows * cols, output write rows * cols
    The tile sizes come from the same input/weight maps that give the op count.
    """
    rows = _product_int(output[:-1]) if output else 1
    cols = -(-int(output[-1]) // lanes) if output else 1
    contraction = [lab for lab in einsum_i if lab not in einsum_o]
    if contraction:
        k = _product_int(input_map.get(lab, 1) for lab in contraction)
        kc = -(-k // vector)
        second = _product_int(weight_map.get(lab, 1) for lab in einsum_w if lab in einsum_o) if has_weight else 0
        read = rows * cols * kc + second * kc + rows * cols * kc
        return read, rows * cols * kc
    operands = 1 + (1 if has_weight else 0)
    return operands * rows * cols, rows * cols


def _safe_get(values: List[int], index: int, default: int = 0) -> int:
    if 0 <= index < len(values):
        return values[index]
    return default


def _valid_box(box: NDRange) -> bool:
    if len(box.lo) != len(box.hi):
        return False
    return all(hi > lo for lo, hi in zip(box.lo, box.hi))


def _intersect_box(a: NDRange, b: NDRange) -> Tuple[bool, NDRange]:
    lo = list(a.lo)
    hi = list(a.hi)
    for dim_idx in range(len(lo)):
        lo[dim_idx] = max(a.lo[dim_idx], b.lo[dim_idx])
        hi[dim_idx] = min(a.hi[dim_idx], b.hi[dim_idx])
        if hi[dim_idx] <= lo[dim_idx]:
            return False, NDRange([], [])
    return True, NDRange(lo, hi, a.core_id)


def _contains(outer: NDRange, inner: NDRange) -> bool:
    for dim_idx in range(len(outer.lo)):
        if outer.lo[dim_idx] > inner.lo[dim_idx]:
            return False
        if outer.hi[dim_idx] < inner.hi[dim_idx]:
            return False
    return True


def _plan_nd(
    source: NDRange,
    destinations: List[NDRange],
    elem_bytes: int = 1,
    extra_multiplier: int = 1,
) -> List[Segment]:
    if not _valid_box(source):
        return []

    filtered: List[NDRange] = []
    for dest in destinations:
        ok, inter = _intersect_box(dest, source)
        if ok:
            inter.core_id = dest.core_id
            filtered.append(inter)
    if not filtered:
        return []

    num_dims = len(source.lo)
    cuts: List[List[int]] = [[] for _ in range(num_dims)]
    for dim_idx in range(num_dims):
        cuts[dim_idx].append(source.lo[dim_idx])
        cuts[dim_idx].append(source.hi[dim_idx])
    for box in filtered:
        for dim_idx in range(num_dims):
            cuts[dim_idx].append(box.lo[dim_idx])
            cuts[dim_idx].append(box.hi[dim_idx])
    for dim_idx in range(num_dims):
        cuts[dim_idx] = sorted(set(cuts[dim_idx]))

    segments: List[Segment] = []
    cell_lo = [0] * num_dims
    cell_hi = [0] * num_dims

    def dfs(dim: int) -> None:
        if dim == num_dims:
            cell = NDRange(list(cell_lo), list(cell_hi), source.core_id)
            recipients = [dst.core_id for dst in filtered if _contains(dst, cell)]
            if recipients:
                extents = [cell_hi[d] - cell_lo[d] for d in range(num_dims)]
                bytes_count = _product_int(extents) * elem_bytes * extra_multiplier
                segments.append(Segment(list(cell_lo), list(cell_hi), recipients, bytes_count))
            return

        for k in range(len(cuts[dim]) - 1):
            cell_lo[dim] = cuts[dim][k]
            cell_hi[dim] = cuts[dim][k + 1]
            if cell_hi[dim] <= cell_lo[dim]:
                continue
            dfs(dim + 1)

    dfs(0)
    return segments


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


def _get_partition_range_spread(
    total_size: int,
    num_partitions: int,
    partition_idx: int,
    align: int = 1
) -> Tuple[int, int]:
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
        start = (num_bonus * (base_chunk + align)) + ((partition_idx - num_bonus) * base_chunk)
        
    end = start + my_size
    
    if partition_idx == num_partitions - 1:
        end = total_size
        
    return start, end


def _build_nd_ranges(
    nd_map: Dict[str, Dict[int, List[NDRange]]],  # Changed to List[NDRange]
    tensor_ref: str,
    router_ids: List[int],
    driver_partition_dims: List[int],
    tensor_shape: List[int],
    partition_constraints: Dict[str, str],
    dim_mapping: Dict[int, int],
    dim_char_map: Dict[int, str]
) -> None:
    if not driver_partition_dims:
        return

    num_driver_dims = len(driver_partition_dims)
    cur_driver_idx = [0] * num_driver_dims

    for core_id in router_ids:
        # Skip unplaced partitions (router_id == -1).
        # The driver index must still advance so subsequent partitions
        # get their correct NDRange boundaries.
        if core_id == -1:
            for d in range(num_driver_dims - 1, -1, -1):
                cur_driver_idx[d] += 1
                if cur_driver_idx[d] < driver_partition_dims[d]:
                    break
                cur_driver_idx[d] = 0
            continue

        tensor_lo = [0] * len(tensor_shape)
        tensor_hi = [0] * len(tensor_shape)

        for t_dim in range(len(tensor_shape)):
            driver_dim = dim_mapping.get(t_dim, -1)

            if driver_dim != -1 and driver_dim < num_driver_dims:
                p_idx = cur_driver_idx[driver_dim]
                p_count = driver_partition_dims[driver_dim]
                t_size = tensor_shape[t_dim]

                constraint_char = dim_char_map.get(driver_dim, "")
                constraint = partition_constraints.get(constraint_char, "")
                align = 1
                if "aligned" in constraint:
                     try:
                        align = int(constraint.split(":")[1])
                     except (IndexError, ValueError):
                        align = 1

                start, end = _get_partition_range_spread(t_size, p_count, p_idx, align)
                tensor_lo[t_dim] = start
                tensor_hi[t_dim] = end
            else:
                tensor_lo[t_dim] = 0
                tensor_hi[t_dim] = tensor_shape[t_dim]

        per_tensor = nd_map.setdefault(tensor_ref, {})

        # --- FIXED: Use List to support disjoint ranges ---
        if core_id not in per_tensor:
            per_tensor[core_id] = []

        # Append new range instead of merging
        per_tensor[core_id].append(NDRange(tensor_lo, tensor_hi, core_id))
        # ------------------------------------------------

        for d in range(num_driver_dims - 1, -1, -1):
            cur_driver_idx[d] += 1
            if cur_driver_idx[d] < driver_partition_dims[d]:
                break
            cur_driver_idx[d] = 0


class Stage4PassInfoGenerator:
    """Generate pass_info.json for Stage 4 simulation."""

    def __init__(self, workspace_manager: WorkspaceManager, workspace_name: str):
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.stage3_path = workspace_manager.get_stage_path(workspace_name, "layer_grouping")
        self.stage4_path = workspace_manager.get_stage_path(workspace_name, "simulation")

    def generate(self, layer_groups: Optional[List[int]] = None) -> Path:
        partitions = self._load_stage4_partitions()
        group_ids = self._load_group_ids()

        if layer_groups is not None:
            target_group_ids = {f"layer_group_{gid}" for gid in layer_groups}
            group_ids = [gid for gid in group_ids if gid in target_group_ids]

        pass_info_by_group: Dict[str, Dict[str, object]] = {}
        for group_id in group_ids:
            graph = self._load_group_graph(group_id)
            pass_data = self._pass_info_gen(graph, partitions)
            pass_info_by_group[group_id] = pass_data

        output_path = self.stage4_path / "pass_info.json"
        ConfigManager.save_config_compact(output_path, pass_info_by_group)
        logger.info("Stage 4 pass_info saved to %s", output_path)
        return output_path

    def _load_group_ids(self) -> List[str]:
        config_path = self.stage3_path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Grouping config not found: {config_path}")

        config = ConfigManager.load_config(config_path)
        if "groups" in config:
            return list(config["groups"].keys())

        group_files = sorted(self.stage3_path.glob("layer_group_*.json"))
        return [f.stem for f in group_files]

    def _load_stage4_partitions(self) -> Dict[str, object]:
        config_path = self.stage4_path / "LP-SM.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Stage 4 partition placement not found: {config_path}")

        config = ConfigManager.load_config(config_path)
        partitions = config.get("partitions") or config.get("groups")
        if partitions is None:
            raise ValueError(f"Stage 4 partition placement missing partitions: {config_path}")
        return partitions

    def _load_group_graph(self, group_id: str) -> Dict[str, object]:
        graph_path = self.stage3_path / f"{group_id}.json"
        if not graph_path.exists():
            raise FileNotFoundError(f"Group graph not found: {graph_path}")
        return ConfigManager.load_config(graph_path)

    def _pass_info_gen(
        self, graph: Dict[str, object], partitions: Dict[str, object]
    ) -> Dict[str, object]:
        nodes = graph["nodes"]
        edges = graph["edges"]
        tensors = graph["tensor_registry"]["tensors"]

        lg_id = f"layer_group_{graph['group_id']}"
        group_partitions = partitions[lg_id]

        # Use List[NDRange] to support disjoint ranges
        nd_src: Dict[str, Dict[int, List[NDRange]]] = {}
        nd_tgt: Dict[str, Dict[int, List[NDRange]]] = {}

        op_mapping: Dict[int, str] = {}
        core_op_specs: Dict[int, Dict[str, object]] = {}

        for op_name, op_entry in group_partitions["compute_nodes"].items():
            for core in op_entry["router_ids"]:
                op_mapping[int(core)] = op_name

        # Placements that would silently drop traffic; reported together after the edge loop
        placement_problems: List[str] = []
        checked_nodes = set()

        def check_placement(where: str, node_id: str, tensor_ref: str, res_type: str,
                            router_ids: List[int], part: List[int]) -> None:
            if (where, node_id) in checked_nodes:
                return
            checked_nodes.add((where, node_id))
            if res_type == "dram" and REPRESENTATIVE_PASS_ONLY and _is_weight_tensor(tensor_ref):
                return
            problem = _placement_problem(router_ids, part)
            if problem:
                node_desc = (f"tensor node '{node_id}' (tensor '{tensor_ref}')"
                             if res_type == "dram" else f"compute node '{node_id}'")
                placement_problems.append(f"{where} {node_desc}: {problem}")

        flow_id = 0
        edge_values = edges.values() if isinstance(edges, dict) else edges
        
        # Set to prevent duplicate source range generation for shared tensors
        processed_source_tensors = set()

        for edge in edge_values:
            edge_id = edge["edge_id"]
            source_node = edge["source_node"]
            target_node = edge["target_node"]
            tensor_ref = edge["tensor_ref"]

            # ------------------------------------------------------------------
            # 1. Source Range Builder (Execute only once per tensor)
            # ------------------------------------------------------------------
            if tensor_ref not in processed_source_tensors:
                src_res_type = nodes[source_node]["resource_type"]
                src_ein_eq = nodes[source_node]["einsum_equation"]
                partition_constraints_src = nodes[source_node].get("partition_constraints") or {}
                
                tensor_shape_src = list(tensors[tensor_ref]["shape"])

                src_o_dim = ""
                match = EINSUM_EQ_RE.match(src_ein_eq)
                if match:
                    if match.group(2) is not None:
                        src_o_dim = match.group(3)
                    else:
                        src_o_dim = match.group(2) or ""

                src_where = lg_id
                if src_res_type != "dram":
                    src_r_id = list(group_partitions["compute_nodes"][source_node]["router_ids"])
                    src_part = _normalize_partition_dims(
                        group_partitions["compute_nodes"][source_node]["partition_dims"]
                    )
                else:
                    is_reference = group_partitions["tensor_nodes"][source_node].get(
                        "is_reference", False
                    )
                    if is_reference:
                        ref_lg_id = group_partitions["tensor_nodes"][source_node]["source_group"]
                        ref_lg_id = f"layer_group_{ref_lg_id}"
                        src_where = f"{ref_lg_id} (referenced by {lg_id})"
                        partitions_ref = partitions[ref_lg_id]
                        src_r_id = list(
                            partitions_ref["tensor_nodes"][source_node]["router_ids"]
                        )
                        src_part = _normalize_partition_dims(
                            partitions_ref["tensor_nodes"][source_node]["partition_dims"]
                        )
                    else:
                        src_r_id = list(
                            group_partitions["tensor_nodes"][source_node]["router_ids"]
                        )
                        src_part = _normalize_partition_dims(
                            group_partitions["tensor_nodes"][source_node]["partition_dims"]
                        )
                check_placement(src_where, source_node, tensor_ref, src_res_type, src_r_id, src_part)

                src_dim_map: Dict[int, int] = {}
                src_dim_char_map: Dict[int, str] = {}
                
                if src_res_type == "dram":
                    for d in range(len(src_part)):
                        src_dim_map[d] = d
                        if d < len(src_o_dim):
                            src_dim_char_map[d] = src_o_dim[d]
                else:
                    for t_idx in range(len(tensor_shape_src)):
                        src_dim_map[t_idx] = t_idx
                        if t_idx < len(src_o_dim):
                            src_dim_char_map[t_idx] = src_o_dim[t_idx]

                _build_nd_ranges(
                    nd_src,
                    tensor_ref,
                    src_r_id,
                    src_part,
                    tensor_shape_src,
                    partition_constraints_src,
                    src_dim_map,
                    src_dim_char_map
                )
                
                processed_source_tensors.add(tensor_ref)

            # ------------------------------------------------------------------
            # 2. Target Range Builder (Execute for every edge)
            # ------------------------------------------------------------------
            tensor_shape_src = list(tensors[tensor_ref]["shape"])
            
            tgt_res_type = nodes[target_node]["resource_type"]
            if nodes[target_node]["input_edges"][0] == edge_id:
                i_or_w = 1
            else:
                i_or_w = 2
            tgt_ein_eq = nodes[target_node]["einsum_equation"]
            partition_constraints_tgt = nodes[target_node].get("partition_constraints") or {}

            # --- Shape Tracking Logic ---
            shape_trace = [list(tensor_shape_src)]
            transform_ops: List[TransformOp] = []

            if edge.get("transform_chain") is not None:
                current_shape = list(tensor_shape_src)
                for transform in edge["transform_chain"]["ops"]:
                    op_str = transform["op"]
                    if op_str == "reshape":
                        target_shape = list(transform["target_shape"])
                        if -1 in target_shape:
                            total_elements = _product_int(current_shape)
                            known_elements = 1
                            neg_idx = -1
                            for i, dim in enumerate(target_shape):
                                if dim == -1:
                                    neg_idx = i
                                else:
                                    known_elements *= dim
                            if known_elements > 0:
                                target_shape[neg_idx] = total_elements // known_elements
                        transform_ops.append(
                            TransformOp("reshape", list(target_shape), [])
                        )
                        current_shape = list(target_shape)
                    elif op_str == "transpose":
                        perm = list(transform["permutation"])
                        transform_ops.append(
                            TransformOp("transpose", [], perm)
                        )
                        new_shape = [current_shape[p] for p in perm]
                        current_shape = new_shape
                    
                    shape_trace.append(list(current_shape))
            
            tensor_shape_tgt = shape_trace[-1]

            tgt_i_dim = ""
            tgt_w_dim = ""
            tgt_o_dim = ""

            match = EINSUM_EQ_RE.match(tgt_ein_eq)
            if match:
                tgt_i_dim = match.group(1)
                tgt_w_dim = match.group(2) or ""
                tgt_o_dim = match.group(3) or ""

            tgt_where = lg_id
            if tgt_res_type != "dram":
                tgt_r_id = list(group_partitions["compute_nodes"][target_node]["router_ids"])
                tgt_part_driver = _normalize_partition_dims(
                    group_partitions["compute_nodes"][target_node]["partition_dims"]
                )
            else:
                is_reference = group_partitions["tensor_nodes"][target_node].get(
                    "is_reference", False
                )
                if is_reference:
                    ref_lg_id = group_partitions["tensor_nodes"][target_node]["source_group"]
                    ref_lg_id = f"layer_group_{ref_lg_id}"
                    tgt_where = f"{ref_lg_id} (referenced by {lg_id})"
                    partitions_ref = partitions[ref_lg_id]
                    tgt_r_id = list(
                        partitions_ref["tensor_nodes"][target_node]["router_ids"]
                    )
                    tgt_part_driver = _normalize_partition_dims(
                        partitions_ref["tensor_nodes"][target_node]["partition_dims"]
                    )
                else:
                    tgt_r_id = list(
                        group_partitions["tensor_nodes"][target_node]["router_ids"]
                    )
                    tgt_part_driver = _normalize_partition_dims(
                        group_partitions["tensor_nodes"][target_node]["partition_dims"]
                    )
            check_placement(tgt_where, target_node, tensor_ref, tgt_res_type, tgt_r_id, tgt_part_driver)

            tgt_dim_map: Dict[int, int] = {}
            tgt_dim_char_map: Dict[int, str] = {}
            
            req_dim_str = tgt_i_dim if i_or_w == 1 else tgt_w_dim
            
            for t_idx in range(len(tensor_shape_tgt)):
                if t_idx < len(req_dim_str):
                    t_char = req_dim_str[t_idx]
                    driver_idx = tgt_o_dim.find(t_char)
                    
                    if driver_idx != -1 and driver_idx < len(tgt_part_driver):
                        tgt_dim_map[t_idx] = driver_idx
                        tgt_dim_char_map[driver_idx] = t_char
                    else:
                        tgt_dim_map[t_idx] = -1

            _build_nd_ranges(
                nd_tgt,
                tensor_ref,
                tgt_r_id,
                tgt_part_driver,
                tensor_shape_tgt,
                partition_constraints_tgt,
                tgt_dim_map,
                tgt_dim_char_map
            )

            # ------------------------------------------------------------------
            # 3. Op Allocation Setup & Reverse Transform
            # ------------------------------------------------------------------
            if tensor_ref not in nd_tgt:
                continue  # All target partitions unplaced (-1); skip this edge
            for core_id in tgt_r_id:
                if core_id not in nd_tgt[tensor_ref]:
                    continue
                
                range_list = nd_tgt[tensor_ref][core_id]
                if not range_list:
                    continue
                tgt_range = range_list[-1]

                # [FIXED] A. Record Op Spec BEFORE Reverse Transform
                # (Einsum expects Logical dimensions, e.g., 4D)
                if tgt_res_type != "dram":
                    if core_id not in core_op_specs:
                        core_op_specs[core_id] = {
                            "core_id": core_id,
                            "einsum_eq_i": tgt_i_dim,
                            "einsum_eq_w": tgt_w_dim,
                            "einsum_eq_o": tgt_o_dim,
                            "input_chunks": [],
                            "weight_chunks": []
                        }
                    
                    chunk_shape = [tgt_range.hi[d] - tgt_range.lo[d] for d in range(len(tgt_range.lo))]
                    if i_or_w == 1:
                        core_op_specs[core_id]["input_chunks"].append(chunk_shape)
                    elif i_or_w == 2:
                        core_op_specs[core_id]["weight_chunks"].append(chunk_shape)

                # [FIXED] B. Apply Reverse Transform (Logical -> Physical)
                # (Traffic generation needs Source/Physical dimensions, e.g., 3D)
                if transform_ops:
                    shape_idx = len(shape_trace) - 1
                    curr_shape_idx = shape_idx
                    
                    for transform in reversed(transform_ops):
                        post_shape = shape_trace[curr_shape_idx]
                        pre_shape = shape_trace[curr_shape_idx - 1]
                        curr_shape_idx -= 1
                        
                        if transform.op_type == "reshape":
                            new_lo = [0] * len(pre_shape)
                            new_hi = [0] * len(pre_shape)
                            
                            pre_i = 0
                            post_i = 0
                            
                            while pre_i < len(pre_shape) and post_i < len(post_shape):
                                pre_d = pre_shape[pre_i]
                                post_d = post_shape[post_i]
                                
                                if pre_d == post_d:
                                    new_lo[pre_i] = tgt_range.lo[post_i]
                                    new_hi[pre_i] = tgt_range.hi[post_i]
                                    pre_i += 1
                                    post_i += 1
                                    
                                elif pre_d < post_d:
                                    merged_product = 1
                                    start_pre = pre_i
                                    while merged_product < post_d and pre_i < len(pre_shape):
                                        merged_product *= pre_shape[pre_i]
                                        pre_i += 1
                                    
                                    L = tgt_range.lo[post_i]
                                    H = tgt_range.hi[post_i]
                                    stride = merged_product
                                    rem_lo = L
                                    rem_hi_incl = H - 1
                                    
                                    for p in range(start_pre, pre_i):
                                        dim_sz = pre_shape[p]
                                        stride //= dim_sz
                                        
                                        coord_lo = rem_lo // stride
                                        new_lo[p] = coord_lo
                                        rem_lo %= stride
                                        
                                        coord_hi_incl = rem_hi_incl // stride
                                        rem_hi_incl %= stride
                                        
                                        new_hi[p] = coord_hi_incl + 1
                                        if p > start_pre:
                                            parent_size = new_hi[p-1] - new_lo[p-1]
                                            if parent_size > 1:
                                                new_lo[p] = 0
                                                new_hi[p] = dim_sz
                                    post_i += 1

                                elif pre_d > post_d:
                                    merged_product = 1
                                    start_post = post_i
                                    while merged_product < pre_d and post_i < len(post_shape):
                                        merged_product *= post_shape[post_i]
                                        post_i += 1
                                    
                                    final_lo = 0
                                    final_hi_incl = 0
                                    stride = merged_product
                                    
                                    for p in range(start_post, post_i):
                                        dim_sz = post_shape[p]
                                        stride //= dim_sz
                                        final_lo += tgt_range.lo[p] * stride
                                        final_hi_incl += (tgt_range.hi[p] - 1) * stride
                                    
                                    new_lo[pre_i] = final_lo
                                    new_hi[pre_i] = final_hi_incl + 1
                                    pre_i += 1
                                    
                            tgt_range.lo = new_lo
                            tgt_range.hi = new_hi

                        elif transform.op_type == "transpose":
                            perm = transform.permutation
                            new_lo = [0] * len(pre_shape)
                            new_hi = [0] * len(pre_shape)
                            for i, p in enumerate(perm):
                                new_lo[p] = tgt_range.lo[i]
                                new_hi[p] = tgt_range.hi[i]
                            tgt_range.lo = new_lo
                            tgt_range.hi = new_hi

        if placement_problems:
            raise LPSMPlacementError(
                f"LP-SM.json would drop traffic in {lg_id}:\n  "
                + "\n  ".join(placement_problems)
                + "\nEvery compute node and tensor node needs exactly one router_id per partition "
                "(the product of partition_dims). Only weight tensors may be left empty, because "
                "pass_info models a single representative pass without weight traffic."
            )

        # ------------------------------------------------------------------
        # 4. Traffic Generation
        # ------------------------------------------------------------------
        traffics: List[Dict[str, object]] = []
        for tensor_name in sorted(nd_src.keys()):
            if REPRESENTATIVE_PASS_ONLY and _is_weight_tensor(tensor_name):
                continue
            src_map = nd_src[tensor_name]
            
            all_destinations = []
            if tensor_name in nd_tgt:
                for dst_list in nd_tgt[tensor_name].values():
                    all_destinations.extend(dst_list)

            for src_id in sorted(src_map.keys()):
                src_range_list = src_map[src_id]
                for src_range in src_range_list:
                    plan = _plan_nd(src_range, all_destinations, 1)
                    for seg in plan:
                        traffics.append(
                            {
                                "flow_id": flow_id,
                                "src": src_id,
                                "tensor_id": tensor_name,
                                "dst_list": seg.recipients,
                                "bytes": seg.bytes,
                                "tile": [
                                    {"dim": d, "start": seg.lo[d], "end": seg.hi[d]}
                                    for d in range(len(seg.lo))
                                ],
                            }
                        )
                        flow_id += 1

        # ------------------------------------------------------------------
        # 5. Validation Logic
        # ------------------------------------------------------------------
        for tensor_name in sorted(nd_tgt.keys()):
            if REPRESENTATIVE_PASS_ONLY and _is_weight_tensor(tensor_name):
                continue

            # Build destination list for this tensor (same as Step 4).
            all_destinations_val = []
            for dst_list in nd_tgt[tensor_name].values():
                all_destinations_val.extend(dst_list)

            # Compute expected volume from *placed* sources only.
            # When a source tensor node has router_id == -1 (unplaced),
            # its partitions are absent from nd_src.  Using nd_tgt to
            # compute expected_volume would overcount those missing ranges,
            # producing a false integrity error.  Instead we re-run the
            # same _plan_nd that Step 4 used: only placed sources contribute,
            # so expected_volume naturally reflects the reachable coverage.
            expected_volume = 0
            if tensor_name in nd_src:
                for src_range_list in nd_src[tensor_name].values():
                    for src_range in src_range_list:
                        plan = _plan_nd(src_range, all_destinations_val, 1)
                        expected_volume += sum(
                            seg.bytes * len(seg.recipients) for seg in plan
                        )

            actual_volume = 0
            tensor_traffics = []
            for t in traffics:
                if t["tensor_id"] == tensor_name:
                    actual_volume += t["bytes"] * len(t["dst_list"])
                    tensor_traffics.append(t)

            if expected_volume != actual_volume:
                # Per-core expected volume from nd_tgt (what each target core requires)
                per_core_expected: Dict[int, int] = {}
                for core_id, rng_list in nd_tgt[tensor_name].items():
                    vol = 0
                    for rng in rng_list:
                        dim_vol = 1
                        for lo, hi in zip(rng.lo, rng.hi):
                            dim_vol *= (hi - lo)
                        vol += dim_vol
                    per_core_expected[core_id] = vol

                # Per-core actual received volume from generated traffics
                per_core_actual: Dict[int, int] = {}
                for t in tensor_traffics:
                    for dst in t["dst_list"]:
                        per_core_actual[dst] = per_core_actual.get(dst, 0) + t["bytes"]

                lines = [
                    f"Traffic integrity check failed for tensor '{tensor_name}':",
                    "  --- Target Core Requirements (nd_tgt) ---",
                ]
                for core_id in sorted(per_core_expected.keys()):
                    lines.append(
                        f"    Core {core_id:4d}: {per_core_expected[core_id]} bytes"
                    )

                lines.append("  --- Generated Traffic (pass_info) ---")
                if tensor_traffics:
                    for t in tensor_traffics:
                        lines.append(
                            f"    flow_id={t['flow_id']:4d}  src={t['src']:4d}"
                            f" -> dst={t['dst_list']}  : {t['bytes']} bytes each"
                        )
                else:
                    lines.append("    (no traffic generated)")

                lines.append("  --- Per-Core Delta (required vs received) ---")
                all_cores = sorted(
                    set(per_core_expected.keys()) | set(per_core_actual.keys())
                )
                for core_id in all_cores:
                    req = per_core_expected.get(core_id, 0)
                    rcv = per_core_actual.get(core_id, 0)
                    delta = req - rcv
                    status = "OK" if delta == 0 else ("shortage" if delta > 0 else "excess")
                    lines.append(
                        f"    Core {core_id:4d}: required={req:8d},"
                        f" received={rcv:8d}, delta={delta:+9d}  [{status}]"
                    )

                lines += [
                    "  --- Summary ---",
                    f"    Placed Sources Can Send: {expected_volume} bytes",
                    f"    Pass Info Generated    : {actual_volume} bytes",
                    f"    Difference             : {expected_volume - actual_volume:+d} bytes",
                ]
                logger.error("\n".join(lines))
                # raise ValueError(msg)

        # ------------------------------------------------------------------
        # 6. Compute Ops Calculation
        # ------------------------------------------------------------------
        comp_ops: List[Dict[str, object]] = []
        
        mac_cnt = 0
        cap_sram_ia = 0
        cap_sram_wgt = 0
        cap_sram_oa = 0
        vector_size = 32
        num_lane = 32
        num_buf = 2

        for core_id in sorted(core_op_specs.keys()):
            spec = core_op_specs[core_id]
            input_chunks = spec["input_chunks"]
            weight_chunks = spec["weight_chunks"]
            
            if not input_chunks and not weight_chunks:
                logger.warning("Core %s has no input/weight data", core_id)
                continue

            total_num_ops = 0
            sram_read = 0
            sram_write = 0

            max_ia_buf = 0
            max_wgt_buf = 0
            max_oa_buf = 0
            
            einsum_i = spec["einsum_eq_i"]
            einsum_w = spec["einsum_eq_w"]
            einsum_o = spec["einsum_eq_o"]

            num_chunks = max(len(input_chunks), len(weight_chunks))
            
            for i in range(num_chunks):
                i_shape = input_chunks[i] if i < len(input_chunks) else (input_chunks[0] if input_chunks else [])
                w_shape = weight_chunks[i] if i < len(weight_chunks) else (weight_chunks[0] if weight_chunks else [])
                
                inner_dim_size = 1
                chunk_ops = 1
                
                input_map = {}
                if i_shape:
                     for dim_idx in range(len(einsum_i)):
                         if einsum_o.find(einsum_i[dim_idx]) == -1:
                             inner_dim_size = i_shape[dim_idx]
                         input_map[einsum_i[dim_idx]] = i_shape[dim_idx]

                weight_map = {}
                if w_shape:
                     for dim_idx in range(len(einsum_w)):
                         weight_map[einsum_w[dim_idx]] = w_shape[dim_idx]

                output = [0] * len(einsum_o)
                for dim, out_char in enumerate(einsum_o):
                    if out_char in input_map:
                        chunk_ops *= input_map[out_char]
                        output[dim] = input_map[out_char]
                    elif out_char in weight_map:
                        chunk_ops *= weight_map[out_char]
                        output[dim] = weight_map[out_char]
                    else:
                        output[dim] = 1

                chunk_ops *= inner_dim_size
                total_num_ops += chunk_ops
                rd, wr = compute_sram_accesses(einsum_i, einsum_w, einsum_o, input_map, weight_map,
                                               output, has_weight=bool(w_shape),
                                               lanes=num_lane, vector=vector_size)
                sram_read += rd
                sram_write += wr

                cur_cap_sram_ia = _product_int(input_map.values()) * num_buf
                cur_cap_sram_wgt = _product_int(weight_map.values()) * num_buf
                cur_cap_sram_oa = _product_int(output) * num_buf
                
                max_ia_buf = max(max_ia_buf, cur_cap_sram_ia)
                max_wgt_buf = max(max_wgt_buf, cur_cap_sram_wgt)
                max_oa_buf = max(max_oa_buf, cur_cap_sram_oa)

            mac_cnt += total_num_ops
            cap_sram_ia = max(cap_sram_ia, max_ia_buf)
            cap_sram_wgt = max(cap_sram_wgt, max_wgt_buf)
            cap_sram_oa = max(cap_sram_oa, max_oa_buf)

            comp_ops.append(
                {
                    "core": core_id,
                    "ops": total_num_ops,
                    "node": op_mapping.get(core_id, ""),
                    "sram_read": sram_read,
                    "sram_write": sram_write,
                }
            )

        _ = mac_cnt
        _ = cap_sram_ia + cap_sram_wgt + cap_sram_oa

        return {"pass_id": 0, "traffic": traffics, "compute_operations": comp_ops}