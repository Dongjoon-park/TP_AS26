"""
Stage 4 LID Pass Info Generator - Logical-ID variant of pass_info_gen.

Identical to Stage4PassInfoGenerator except src/dst IDs in traffic entries
are Logical IDs (compute_logical_id / tensor_logical_id) instead of physical
router IDs.  Output is written to stage_4_simulation/traf_info.json.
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
    nd_map: Dict[str, Dict[int, List[NDRange]]],
    tensor_ref: str,
    logical_ids: List[int],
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

    for lid in logical_ids:
        if lid == -1:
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

        if lid not in per_tensor:
            per_tensor[lid] = []

        per_tensor[lid].append(NDRange(tensor_lo, tensor_hi, lid))

        for d in range(num_driver_dims - 1, -1, -1):
            cur_driver_idx[d] += 1
            if cur_driver_idx[d] < driver_partition_dims[d]:
                break
            cur_driver_idx[d] = 0


class Stage4LIDPassInfoGenerator:
    """Generate traf_info.json using Logical IDs instead of physical router IDs."""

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

        traf_info_by_group: Dict[str, Dict[str, object]] = {}
        for group_id in group_ids:
            graph = self._load_group_graph(group_id)
            traf_data = self._traf_info_gen(graph, partitions)
            traf_info_by_group[group_id] = traf_data

        output_path = self.stage4_path / "pass_info_lid.json"
        ConfigManager.save_config_compact(output_path, traf_info_by_group)
        logger.info("Stage 4 pass_info_lid saved to %s", output_path)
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

    def _get_logical_ids(
        self,
        node_name: str,
        res_type: str,
        group_partitions: Dict,
        partitions: Dict,
    ) -> Tuple[List[int], List[int]]:
        """Return (logical_ids, partition_dims) for a node using logical_ids.

        For reference tensor nodes, logical_ids come from the CURRENT group entry
        (so they match what the translator uses), while partition_dims come from
        the SOURCE group entry (needed for correct NDRange computation).
        Falls back to router_ids if logical_ids is absent (backward compatibility).
        """
        if res_type != "dram":
            entry = group_partitions["compute_nodes"][node_name]
            lids = entry.get("logical_ids") or entry.get("router_ids", [])
            dims = _normalize_partition_dims(entry["partition_dims"])
        else:
            curr_entry = group_partitions["tensor_nodes"][node_name]
            if curr_entry.get("is_reference"):
                ref_lg_id = f"layer_group_{curr_entry['source_group']}"
                src_entry = partitions[ref_lg_id]["tensor_nodes"][node_name]
                # Use current group LIDs (matches translator), source group dims
                lids = curr_entry.get("logical_ids") or curr_entry.get("router_ids", [])
                dims = _normalize_partition_dims(src_entry["partition_dims"])
            else:
                lids = curr_entry.get("logical_ids") or curr_entry.get("router_ids", [])
                dims = _normalize_partition_dims(curr_entry["partition_dims"])
        return list(lids), dims

    def _traf_info_gen(
        self, graph: Dict[str, object], partitions: Dict[str, object]
    ) -> Dict[str, object]:
        nodes = graph["nodes"]
        edges = graph["edges"]
        tensors = graph["tensor_registry"]["tensors"]

        lg_id = f"layer_group_{graph['group_id']}"
        group_partitions = partitions[lg_id]

        # Use List[NDRange] to support disjoint ranges; keyed by logical_id
        nd_src: Dict[str, Dict[int, List[NDRange]]] = {}
        nd_tgt: Dict[str, Dict[int, List[NDRange]]] = {}

        # op_mapping: compute_logical_id -> op_name
        op_mapping: Dict[int, str] = {}
        core_op_specs: Dict[int, Dict[str, object]] = {}

        for op_name, op_entry in group_partitions["compute_nodes"].items():
            lids = op_entry.get("logical_ids") or op_entry.get("router_ids", [])
            for lid in lids:
                op_mapping[int(lid)] = op_name

        flow_id = 0
        edge_values = edges.values() if isinstance(edges, dict) else edges

        processed_source_tensors = set()
        # Track per-tensor whether src/dst nodes are compute (vs DRAM/tensor).
        # Used to annotate traffic entries so consumers can resolve LIDs correctly
        # (compute_nodes and tensor_nodes share overlapping LID ranges).
        tensor_src_is_compute: Dict[str, bool] = {}
        tensor_dst_is_compute: Dict[str, bool] = {}

        for edge in edge_values:
            edge_id = edge["edge_id"]
            source_node = edge["source_node"]
            target_node = edge["target_node"]
            tensor_ref = edge["tensor_ref"]

            # ------------------------------------------------------------------
            # 1. Source Range Builder (once per tensor)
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

                src_lids, src_part = self._get_logical_ids(
                    source_node, src_res_type, group_partitions, partitions
                )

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
                    src_lids,
                    src_part,
                    tensor_shape_src,
                    partition_constraints_src,
                    src_dim_map,
                    src_dim_char_map,
                )

                processed_source_tensors.add(tensor_ref)
                tensor_src_is_compute[tensor_ref] = (src_res_type != "dram")

            # ------------------------------------------------------------------
            # 2. Target Range Builder (every edge)
            # ------------------------------------------------------------------
            tensor_shape_src = list(tensors[tensor_ref]["shape"])

            tgt_res_type = nodes[target_node]["resource_type"]
            # Record dst node type for this tensor (last writer wins, but all same type).
            tensor_dst_is_compute[tensor_ref] = (tgt_res_type != "dram")
            if nodes[target_node]["input_edges"][0] == edge_id:
                i_or_w = 1
            else:
                i_or_w = 2
            tgt_ein_eq = nodes[target_node]["einsum_equation"]
            partition_constraints_tgt = nodes[target_node].get("partition_constraints") or {}

            # Shape tracking / transform chain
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
                        transform_ops.append(TransformOp("reshape", list(target_shape), []))
                        current_shape = list(target_shape)
                    elif op_str == "transpose":
                        perm = list(transform["permutation"])
                        transform_ops.append(TransformOp("transpose", [], perm))
                        current_shape = [current_shape[p] for p in perm]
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

            tgt_lids, tgt_part_driver = self._get_logical_ids(
                target_node, tgt_res_type, group_partitions, partitions
            )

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
                tgt_lids,
                tgt_part_driver,
                tensor_shape_tgt,
                partition_constraints_tgt,
                tgt_dim_map,
                tgt_dim_char_map,
            )

            # ------------------------------------------------------------------
            # 3. Op Allocation Setup & Reverse Transform
            # ------------------------------------------------------------------
            if tensor_ref not in nd_tgt:
                continue
            for lid in tgt_lids:
                if lid not in nd_tgt[tensor_ref]:
                    continue

                range_list = nd_tgt[tensor_ref][lid]
                if not range_list:
                    continue
                tgt_range = range_list[-1]

                # Record Op Spec BEFORE reverse transform
                if tgt_res_type != "dram":
                    if lid not in core_op_specs:
                        core_op_specs[lid] = {
                            "logical_id": lid,
                            "einsum_eq_i": tgt_i_dim,
                            "einsum_eq_w": tgt_w_dim,
                            "einsum_eq_o": tgt_o_dim,
                            "input_chunks": [],
                            "weight_chunks": [],
                        }
                    chunk_shape = [tgt_range.hi[d] - tgt_range.lo[d] for d in range(len(tgt_range.lo))]
                    if i_or_w == 1:
                        core_op_specs[lid]["input_chunks"].append(chunk_shape)
                    elif i_or_w == 2:
                        core_op_specs[lid]["weight_chunks"].append(chunk_shape)

                # Apply Reverse Transform
                if transform_ops:
                    curr_shape_idx = len(shape_trace) - 1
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
                                            parent_size = new_hi[p - 1] - new_lo[p - 1]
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

        # ------------------------------------------------------------------
        # 4. Traffic Generation
        # ------------------------------------------------------------------
        traffics: List[Dict[str, object]] = []
        for tensor_name in sorted(nd_src.keys()):
            if "weight" in tensor_name:
                continue
            src_map = nd_src[tensor_name]

            all_destinations = []
            if tensor_name in nd_tgt:
                for dst_list in nd_tgt[tensor_name].values():
                    all_destinations.extend(dst_list)

            _src_is_compute = tensor_src_is_compute.get(tensor_name, True)
            _dst_is_compute = tensor_dst_is_compute.get(tensor_name, True)
            for src_lid in sorted(src_map.keys()):
                for src_range in src_map[src_lid]:
                    plan = _plan_nd(src_range, all_destinations, 1)
                    for seg in plan:
                        traffics.append(
                            {
                                "flow_id": flow_id,
                                "src": src_lid,
                                "src_is_compute": _src_is_compute,
                                "dst_is_compute": _dst_is_compute,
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
        # 5. Validation
        # ------------------------------------------------------------------
        for tensor_name in sorted(nd_tgt.keys()):
            if "weight" in tensor_name:
                continue

            all_destinations_val = []
            for dst_list in nd_tgt[tensor_name].values():
                all_destinations_val.extend(dst_list)

            expected_volume = 0
            if tensor_name in nd_src:
                for src_range_list in nd_src[tensor_name].values():
                    for src_range in src_range_list:
                        plan = _plan_nd(src_range, all_destinations_val, 1)
                        expected_volume += sum(seg.bytes * len(seg.recipients) for seg in plan)

            actual_volume = 0
            tensor_traffics = []
            for t in traffics:
                if t["tensor_id"] == tensor_name:
                    actual_volume += t["bytes"] * len(t["dst_list"])
                    tensor_traffics.append(t)

            if expected_volume != actual_volume:
                per_lid_expected: Dict[int, int] = {}
                for lid, rng_list in nd_tgt[tensor_name].items():
                    vol = sum(
                        _product_int(hi - lo for lo, hi in zip(rng.lo, rng.hi))
                        for rng in rng_list
                    )
                    per_lid_expected[lid] = vol

                per_lid_actual: Dict[int, int] = {}
                for t in tensor_traffics:
                    for dst in t["dst_list"]:
                        per_lid_actual[dst] = per_lid_actual.get(dst, 0) + t["bytes"]

                lines = [
                    f"Traffic integrity check failed for tensor '{tensor_name}':",
                    "  --- Target LID Requirements (nd_tgt) ---",
                ]
                for lid in sorted(per_lid_expected.keys()):
                    lines.append(f"    LID {lid:4d}: {per_lid_expected[lid]} bytes")
                lines.append("  --- Generated Traffic (traf_info) ---")
                if tensor_traffics:
                    for t in tensor_traffics:
                        lines.append(
                            f"    flow_id={t['flow_id']:4d}  src={t['src']:4d}"
                            f" -> dst={t['dst_list']}  : {t['bytes']} bytes each"
                        )
                else:
                    lines.append("    (no traffic generated)")
                lines += [
                    "  --- Summary ---",
                    f"    Placed Sources Can Send: {expected_volume} bytes",
                    f"    Traf Info Generated    : {actual_volume} bytes",
                    f"    Difference             : {expected_volume - actual_volume:+d} bytes",
                ]
                logger.error("\n".join(lines))

        # ------------------------------------------------------------------
        # 6. Compute Ops
        # ------------------------------------------------------------------
        comp_ops: List[Dict[str, object]] = []

        for lid in sorted(core_op_specs.keys()):
            spec = core_op_specs[lid]
            input_chunks = spec["input_chunks"]
            weight_chunks = spec["weight_chunks"]

            if not input_chunks and not weight_chunks:
                logger.warning("Logical ID %s has no input/weight data", lid)
                continue

            total_num_ops = 0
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
                    for dim_idx in range(min(len(einsum_i), len(i_shape))):
                        if einsum_o.find(einsum_i[dim_idx]) == -1:
                            inner_dim_size = i_shape[dim_idx]
                        input_map[einsum_i[dim_idx]] = i_shape[dim_idx]

                weight_map = {}
                if w_shape:
                    for dim_idx in range(min(len(einsum_w), len(w_shape))):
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

            comp_ops.append(
                {
                    "logical_id": lid,
                    "ops": total_num_ops,
                    "node": op_mapping.get(lid, ""),
                }
            )

        return {"pass_id": 0, "traffic": traffics, "compute_operations": comp_ops}
