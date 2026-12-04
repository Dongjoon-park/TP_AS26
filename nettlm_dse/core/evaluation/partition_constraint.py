"""
Compute partition_constraint_limit from layer_group_*.json, LP-SM.json, and hardware.json.

For each layer group:
  Compute Node: per partition ->
    max(data_recv / local_out_BW, data_send / local_in_BW, ops / mac_units)
    - Weight inputs (weight_read) are excluded.
    - Input split uses dimension-order matching (transform_chain for dim mismatch).
    - Output edges are deduplicated by tensor_ref.
  Tensor Node: per partition ->
    data_per_partition / DRAM_link_BW
    - Weight nodes (weight_read) are excluded.
    - If nparts == num_drams (max_dram), accumulate with all other tensor nodes.

partition_constraint_limit = max of all above across all layer groups.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


def _parse_time_ns(time_str: str) -> float:
    """Parse time string to nanoseconds."""
    s = time_str.strip().lower()
    if s.endswith("ns"):
        return float(s[:-2])
    elif s.endswith("ps"):
        return float(s[:-2]) / 1000.0
    elif s.endswith("us"):
        return float(s[:-2]) * 1000.0
    elif s.endswith("ms"):
        return float(s[:-2]) * 1_000_000.0
    return float(s)


def _get_effective_shape(edge: dict) -> List[int]:
    """Get the shape of a tensor as seen by the target compute node (after transforms)."""
    tc = edge.get("transform_chain")
    if tc and tc.get("shapes"):
        return tc["shapes"][-1]
    return None


def _get_tensor_bytes_from_node(node: dict, edges: dict, tensors: dict) -> int:
    """Get the tensor byte size associated with a tensor node (read or write)."""
    for eid in node.get("output_edges", []):
        return tensors[edges[eid]["tensor_ref"]]["num_bytes"]
    for eid in node.get("input_edges", []):
        return tensors[edges[eid]["tensor_ref"]]["num_bytes"]
    return 0


def _get_partition_range(
    total_size: int, num_partitions: int, partition_idx: int, align: int = 1
) -> Tuple[int, int]:
    """Return (start, end) for a partition chunk with alignment.

    Matches the logic in stage4_partition_info_generator / stage4_pass_info_generator.
    """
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


def _get_max_partition_chunk(
    total_size: int, num_partitions: int, align: int = 1
) -> int:
    """Return the largest chunk size across all partition indices."""
    if num_partitions <= 1:
        return total_size
    # First partition (gets bonus if any)
    _, end_0 = _get_partition_range(total_size, num_partitions, 0, align)
    size_0 = end_0
    # Last partition (absorbs any remainder via end = total_size)
    start_last, _ = _get_partition_range(
        total_size, num_partitions, num_partitions - 1, align
    )
    size_last = total_size - start_last
    return max(size_0, size_last)


def _get_alignment(dim_idx: int, output_chars: str, constraints: dict) -> int:
    """Get alignment for a dimension from partition constraints."""
    if dim_idx < len(output_chars):
        char = output_chars[dim_idx]
        constraint = constraints.get(char, "")
        if isinstance(constraint, str) and constraint.startswith("aligned:"):
            try:
                return int(constraint.split(":")[1])
            except (IndexError, ValueError):
                pass
    return 1


def _compute_max_partition_bytes(
    shape: List[int], partition_dims: List[int],
    output_chars: str, constraints: dict
) -> float:
    """Compute the max per-partition byte count considering alignment constraints."""
    result = 1
    for d in range(len(shape)):
        if d < len(partition_dims):
            align = _get_alignment(d, output_chars, constraints)
            chunk = _get_max_partition_chunk(shape[d], partition_dims[d], align)
        else:
            chunk = shape[d]
        result *= chunk
    return float(result)


def _get_tensor_ref_from_node(node: dict, edges: dict) -> str:
    """Get tensor_ref for a tensor node."""
    op_type = node.get("operation_type", "")
    if op_type == "activation_write":
        edge_list = node.get("input_edges", [])
    else:
        edge_list = node.get("output_edges", [])
    for eid in edge_list:
        return edges[eid]["tensor_ref"]
    for eid in node.get("output_edges", []) + node.get("input_edges", []):
        return edges[eid]["tensor_ref"]
    return ""


def compute_partition_constraint_limit(workspace_path: str) -> Dict[str, Any]:
    ws = Path(workspace_path)

    # ================================================================
    # 1. Read hardware config
    # ================================================================
    hw = json.loads((ws / "hardware.json").read_text())
    mac_units = hw["core_config"]["num_mac_units_per_core"]
    num_drams = hw["components"]["num_drams"]

    noc_clk = _parse_time_ns(hw["timing_config"]["noc_clk_period"])
    dram_clk = _parse_time_ns(hw["timing_config"]["dram_clk_period"])
    core_clk = _parse_time_ns(hw["timing_config"]["core_clk_period"])

    core_link_bw = 32.0 / noc_clk   # bytes/ns
    dram_link_bw = 32.0 / dram_clk   # bytes/ns

    # Head flit overhead: 1 header flit per 16 data flits → factor = 17/16
    HEAD_FLIT_OVERHEAD = 17.0 / 16.0

    # ================================================================
    # 2. Read LP-SM
    # ================================================================
    lpsm_path = ws / "stage_4_simulation" / "LP-SM.json"
    if not lpsm_path.exists():
        lpsm_path = ws / "LP-SM.json"
    lpsm = json.loads(lpsm_path.read_text())
    partitions = lpsm["partitions"]

    # ================================================================
    # 3. Read layer groups
    # ================================================================
    layer_groups: Dict[str, dict] = {}
    for lg_name in partitions:
        lg_path = ws / "stage_3_layer_grouping" / f"{lg_name}.json"
        layer_groups[lg_name] = json.loads(lg_path.read_text())

    # ================================================================
    # 4. Compute constraints per layer group
    # ================================================================
    all_details: List[dict] = []

    for lg_name, lg_part in partitions.items():
        lg = layer_groups[lg_name]
        nodes = lg["nodes"]
        edges = lg["edges"]
        tensors = lg["tensor_registry"]["tensors"]

        cn_part = lg_part.get("compute_nodes", {})
        tn_part = lg_part.get("tensor_nodes", {})

        # --------------------------------------------------------
        # 4a. Compute Nodes
        # --------------------------------------------------------
        for cn_name, cn_info in cn_part.items():
            node = nodes[cn_name]
            pdims = cn_info["partition_dims"]
            nparts = math.prod(pdims)

            total_ops = node.get("ops") or 0
            ops_per_part = total_ops / nparts if nparts > 0 else 0

            out_ndims = len(pdims)

            # Get einsum output chars and constraints for alignment
            einsum_eq = node.get("einsum_equation", "")
            cn_output_chars = einsum_eq.split("->")[1].strip() if "->" in einsum_eq else ""
            cn_constraints = node.get("partition_constraints") or {}

            # --- Input data per partition (skip weight_read) ---
            total_recv_bytes = 0.0
            recv_breakdown = []

            for eid in node["input_edges"]:
                edge = edges[eid]
                src_node = nodes[edge["source_node"]]
                if src_node.get("operation_type") == "weight_read":
                    continue

                tref = edge["tensor_ref"]
                tbytes = tensors[tref]["num_bytes"]

                # Get effective shape after transform
                eff_shape = _get_effective_shape(edge)
                if eff_shape is None:
                    eff_shape = list(tensors[tref]["shape"])

                if len(eff_shape) == out_ndims:
                    # Dimension-order matching with alignment constraints
                    inp_bytes_pp = _compute_max_partition_bytes(
                        eff_shape, pdims, cn_output_chars, cn_constraints
                    )
                else:
                    # Dimension count mismatch: full tensor
                    inp_bytes_pp = float(tbytes)

                total_recv_bytes += inp_bytes_pp
                recv_breakdown.append(
                    f"{tref}({tbytes}B->pp={inp_bytes_pp:.0f}B)"
                )

            # --- Output data per partition (deduplicate by tensor_ref) ---
            total_send_bytes = 0.0
            send_breakdown = []
            seen_trefs: Set[str] = set()

            for eid in node["output_edges"]:
                edge = edges[eid]
                tref = edge["tensor_ref"]
                if tref in seen_trefs:
                    continue
                seen_trefs.add(tref)

                out_shape = list(tensors[tref]["shape"])
                tbytes = tensors[tref]["num_bytes"]
                out_bytes_pp = _compute_max_partition_bytes(
                    out_shape, pdims, cn_output_chars, cn_constraints
                )
                total_send_bytes += out_bytes_pp
                send_breakdown.append(
                    f"{tref}({tbytes}B->pp={out_bytes_pp:.0f}B)"
                )

            # --- Time calculations ---
            t_recv = total_recv_bytes * HEAD_FLIT_OVERHEAD / core_link_bw
            t_send = total_send_bytes * HEAD_FLIT_OVERHEAD / core_link_bw
            t_comp = ops_per_part / mac_units * core_clk

            cn_constraint = max(t_recv, t_send, t_comp)
            if cn_constraint == t_comp:
                bn = "compute"
            elif cn_constraint == t_recv:
                bn = "recv"
            else:
                bn = "send"

            all_details.append({
                "layer_group": lg_name,
                "node": cn_name,
                "type": "compute_node",
                "partition_dims": pdims,
                "num_partitions": nparts,
                "recv_bytes_pp": total_recv_bytes,
                "send_bytes_pp": total_send_bytes,
                "ops_per_part": ops_per_part,
                "t_recv_ns": t_recv,
                "t_send_ns": t_send,
                "t_comp_ns": t_comp,
                "constraint_ns": cn_constraint,
                "bottleneck": bn,
                "recv_detail": recv_breakdown,
                "send_detail": send_breakdown,
            })

        # --------------------------------------------------------
        # 4b. Tensor Nodes - partition-based (no router_ids)
        # --------------------------------------------------------
        tn_entries: List[dict] = []

        for tn_name, tn_info in tn_part.items():
            # Resolve reference tensors
            if tn_info.get("is_reference"):
                src_lg = f"layer_group_{tn_info['source_group']}"
                src_tn = partitions[src_lg]["tensor_nodes"].get(tn_name)
                if not src_tn or src_tn.get("is_reference"):
                    continue
                pdims = src_tn["partition_dims"]
            else:
                pdims = tn_info["partition_dims"]

            nparts = math.prod(pdims)
            node = nodes[tn_name]
            op_type = node.get("operation_type", "")

            # Skip weight_read tensor nodes
            if op_type == "weight_read":
                continue

            # Get einsum output chars and constraints for alignment
            tn_einsum = node.get("einsum_equation", "")
            tn_output_chars = tn_einsum.split("->")[1].strip() if "->" in tn_einsum else ""
            tn_constraints = node.get("partition_constraints") or {}

            tensor_ref = _get_tensor_ref_from_node(node, edges)
            tensor_shape = list(tensors[tensor_ref]["shape"])
            tensor_bytes = tensors[tensor_ref]["num_bytes"]
            bpp = _compute_max_partition_bytes(
                tensor_shape, pdims, tn_output_chars, tn_constraints
            )

            tn_entries.append({
                "name": tn_name,
                "pdims": pdims,
                "nparts": nparts,
                "op_type": op_type,
                "tensor_bytes": tensor_bytes,
                "bpp": bpp,
                "is_max_dram": nparts == num_drams,
            })

        # Compute sum of all max_dram per-partition bytes
        max_dram_total_bpp = sum(
            e["bpp"] for e in tn_entries if e["is_max_dram"]
        )

        # Each tensor node's constraint (lower-bound / minimum assumption):
        # - Each partition is assumed to have its own dedicated DRAM port,
        #   so non-max_dram tensors do not contend with one another.
        # - Max_dram tensors (nparts == num_drams) span ALL DRAMs by definition,
        #   so their bytes are added to every other DRAM partition's load.
        for entry in tn_entries:
            if entry["is_max_dram"]:
                # All max_dram tensors share the same num_drams DRAMs
                total_bytes = max_dram_total_bpp
            else:
                # Dedicated DRAM: own bytes only (no max_dram contention on this DRAM)
                total_bytes = entry["bpp"]

            tn_constraint = total_bytes * HEAD_FLIT_OVERHEAD / dram_link_bw

            all_details.append({
                "layer_group": lg_name,
                "node": entry["name"],
                "type": "tensor_node",
                "partition_dims": entry["pdims"],
                "num_partitions": entry["nparts"],
                "own_bytes_pp": entry["bpp"],
                "max_dram_extra": max_dram_total_bpp - entry["bpp"] if entry["is_max_dram"] else 0,
                "total_bytes_pp": total_bytes,
                "is_max_dram": entry["is_max_dram"],
                "constraint_ns": tn_constraint,
            })

    # ================================================================
    # 5. Per-LG max, then sum across all LGs
    # ================================================================
    # Group details by layer_group and find max per LG
    lg_max: Dict[str, float] = {}
    lg_bottleneck: Dict[str, dict] = {}
    for d in all_details:
        lg = d["layer_group"]
        if lg not in lg_max or d["constraint_ns"] > lg_max[lg]:
            lg_max[lg] = d["constraint_ns"]
            lg_bottleneck[lg] = d

    # Sort details within each LG by constraint descending
    all_details.sort(key=lambda x: (x["layer_group"], -x["constraint_ns"]))

    # Total = sum of per-LG max
    total_ns = sum(lg_max.values())

    return {
        "partition_constraint_limit_ns": total_ns,
        "per_layer_group": lg_max,
        "lg_bottleneck": lg_bottleneck,
        "details": all_details,
    }


def print_report(result: Dict[str, Any]) -> None:
    """Print a formatted report of the partition constraint analysis."""
    total_ns = result["partition_constraint_limit_ns"]
    per_lg = result["per_layer_group"]
    lg_bn = result["lg_bottleneck"]
    details = result["details"]

    # --- Per Layer Group summary ---
    print(f"\n{'=' * 90}")
    print("  Per Layer Group Constraint (max within each LG)")
    print(f"{'=' * 90}\n")

    print(f"{'Layer Group':<20} {'Max Constraint(ns)':>20}   {'Bottleneck Node':<24} {'Type':<10}")
    print("-" * 90)

    for lg_name in sorted(per_lg.keys()):
        bn = lg_bn[lg_name]
        bn_label = bn.get("bottleneck", "")
        if bn["type"] == "tensor_node":
            bn_label = "max_dram" if bn.get("is_max_dram") else "data"
        print(f"{lg_name:<20} {per_lg[lg_name]:>20,.2f}   "
              f"{bn['node']:<24} {bn_label:<10}")

    print(f"\n{'':>20} {'─' * 20}")
    print(f"{'Total (sum)':>20} {total_ns:>20,.2f} ns")

    # --- All nodes detail per LG ---
    print(f"\n{'=' * 90}")
    print("  All Nodes by Layer Group")
    print(f"{'=' * 90}\n")

    current_lg = None
    for d in details:
        if d["layer_group"] != current_lg:
            current_lg = d["layer_group"]
            lg_limit = per_lg[current_lg]
            print(f"\n  --- {current_lg} (limit: {lg_limit:,.2f} ns) ---")
            print(f"  {'Node':<24} {'Type':<14} {'Constraint(ns)':>16} {'Bottleneck':<10}")
            print(f"  {'-' * 70}")

        bn = d.get("bottleneck", "")
        if d["type"] == "tensor_node":
            bn = "max_dram" if d.get("is_max_dram") else "data"
        print(f"  {d['node']:<24} {d['type']:<14} "
              f"{d['constraint_ns']:>16,.2f} {bn:<10}")

    # --- Per-LG bottleneck breakdown ---
    print(f"\n{'=' * 90}")
    print("  Per-LG Bottleneck Breakdown")
    print(f"{'=' * 90}")

    for lg_name in sorted(per_lg.keys()):
        d = lg_bn[lg_name]
        print(f"\n  [{lg_name}] {d['node']} ({d['type']}) = {d['constraint_ns']:,.2f} ns")

        if d["type"] == "compute_node":
            print(f"      partitions: {d['num_partitions']}  "
                  f"(dims={d['partition_dims']})  [{d['bottleneck']}]")
            print(f"      recv: {d['recv_bytes_pp']:,.0f} B  "
                  f"-> t_recv = {d['t_recv_ns']:,.2f} ns")
            for r in d.get("recv_detail", []):
                print(f"        {r}")
            print(f"      send: {d['send_bytes_pp']:,.0f} B  "
                  f"-> t_send = {d['t_send_ns']:,.2f} ns")
            for s in d.get("send_detail", []):
                print(f"        {s}")
            print(f"      ops/part: {d['ops_per_part']:,.0f}  "
                  f"-> t_comp = {d['t_comp_ns']:,.2f} ns")

        elif d["type"] == "tensor_node":
            md = "MAX_DRAM" if d.get("is_max_dram") else ""
            print(f"      partitions: {d['num_partitions']}  "
                  f"(dims={d['partition_dims']})  {md}")
            print(f"      own_pp: {d['own_bytes_pp']:,.0f} B  "
                  f"+ max_dram_extra: {d['max_dram_extra']:,.0f} B  "
                  f"= {d['total_bytes_pp']:,.0f} B")

    print()


if __name__ == "__main__":
    workspace = sys.argv[1] if len(sys.argv) > 1 else \
        "workspaces/manual/test01"
    result = compute_partition_constraint_limit(workspace)
    print_report(result)
