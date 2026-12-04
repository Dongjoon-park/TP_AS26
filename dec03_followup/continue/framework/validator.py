"""LP-SM validity rules, checked for every candidate before and after pass_info generation.

Rules (README "LP-SM validity check"):
  R1 same structure as the initial LP-SM (nodes, weight/reference entries, other keys)
  R2 compute nodes only on core routers, tensor nodes only on DRAM routers
  R3 len(router_ids) == prod(partition_dims) >= 1
  R4 partition_dims has the output rank and respects the split limits
  R5 every core router holds exactly one layer partition (no idle core, no shared core)
  R6 every router receives at least the bytes its tile needs and every core runs exactly
     the MACs of its tile (pass_info vs. einsum theory); extra bytes are only logged
  R7 integer router ids / dims
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Tuple

from nettlm_dse.pipeline.stages.components.stage4_pass_info_generator import _get_partition_range_spread

from .workspace import Workspace, is_weight_tensor


class InvalidLPSM(Exception):
    def __init__(self, rule: str, detail: str):
        super().__init__(f"{rule}: {detail}")
        self.rule = rule
        self.detail = detail


def _is_int(v) -> bool:
    return type(v) is int


def check_structure(ws: Workspace, lpsm_full: dict) -> None:
    """R1-R5, R7 on the whole LP-SM file."""
    init = ws.init_lpsm
    if set(lpsm_full) != set(init) or lpsm_full.get("_meta") != init.get("_meta"):
        raise InvalidLPSM("R1", "top-level keys or _meta differ from the initial LP-SM")
    if set(lpsm_full["partitions"]) != set(init["partitions"]):
        raise InvalidLPSM("R1", "layer groups differ from the initial LP-SM")
    g, g0 = ws.group_lpsm(lpsm_full), ws.group_lpsm(init)
    if set(g) != set(g0):
        raise InvalidLPSM("R1", f"keys of partitions[{ws.group_id}] differ from the initial LP-SM")
    for kind in ("compute_nodes", "tensor_nodes"):
        if set(g[kind]) != set(g0[kind]):
            raise InvalidLPSM("R1", f"{kind} names differ from the initial LP-SM: "
                                    f"{sorted(set(g[kind]) ^ set(g0[kind]))}")
    movable = set(ws.movable_tensors(g0))
    for name, ent in g["tensor_nodes"].items():
        if name not in movable and ent != g0["tensor_nodes"][name]:
            raise InvalidLPSM("R1", f"tensor entry '{name}' (weight/reference) must not change")
    for kind in ("compute_nodes", "tensor_nodes"):
        for name, ent in g[kind].items():
            if name not in ws.lg["nodes"] or (kind == "tensor_nodes" and name not in movable):
                continue
            if set(ent) != set(g0[kind][name]):
                raise InvalidLPSM("R1", f"keys of {kind}['{name}'] changed")
            ids, dims = ent.get("router_ids"), ent.get("partition_dims")
            if not isinstance(ids, list) or not isinstance(dims, list) or not all(map(_is_int, ids + dims)):
                raise InvalidLPSM("R7", f"{name}: router_ids / partition_dims must be lists of int")
            allowed = ws.cores if kind == "compute_nodes" else ws.drams
            bad = [r for r in ids if r not in allowed]
            if bad:
                where = "core" if kind == "compute_nodes" else "DRAM"
                raise InvalidLPSM("R2", f"{name}: routers {bad} are not {where} routers")
            if not ids or len(ids) != math.prod(dims):
                raise InvalidLPSM("R3", f"{name}: {len(ids)} router_ids but partition_dims {dims} "
                                        f"(product {math.prod(dims)})")
            caps = ws.caps(name)
            if len(dims) != len(caps) or any(d < 1 or d > c for d, c in zip(dims, caps)):
                raise InvalidLPSM("R4", f"{name}: partition_dims {dims} outside the limits {list(caps)} "
                                        f"(output {ws.out_labels(name)} {ws.out_shape(name)})")
    seen: Dict[int, str] = {}
    for name, ent in g["compute_nodes"].items():
        if name not in ws.lg["nodes"]:
            continue
        for r in ent["router_ids"]:
            if r in seen:
                raise InvalidLPSM("R5", f"core {r} holds partitions of '{seen[r]}' and '{name}'")
            seen[r] = name
    idle = [r for r in ws.cores if r not in seen]
    if idle:
        raise InvalidLPSM("R5", f"cores {idle} hold no layer partition (every core must hold exactly one)")


def _ranges(ws: Workspace, name: str, dims, index: int) -> Dict[str, Tuple[int, int]]:
    """Output ranges of partition `index` (row-major, last dim fastest) with the generator's spread rule."""
    labels, shape = ws.out_labels(name), ws.out_shape(name)
    cons = ws.node(name).get("partition_constraints") or {}
    idx = []
    for d in reversed(dims):
        idx.append(index % d)
        index //= d
    idx.reverse()
    out = {}
    for k, (lab, size) in enumerate(zip(labels, shape)):
        rule = str(cons.get(lab, ""))
        align = int(rule.split(":")[1]) if "aligned" in rule else 1
        out[lab] = _get_partition_range_spread(size, dims[k], idx[k], align)
    return out


def theory(ws: Workspace, g: dict):
    """(router, tensor) -> bytes the router must receive; core -> MACs of its tile."""
    lg = ws.lg
    need: Dict[Tuple[int, str], int] = defaultdict(int)
    macs: Dict[int, int] = {}
    for name, ent in g["compute_nodes"].items():
        if name not in lg["nodes"]:
            continue
        node = lg["nodes"][name]
        lhs, out = node["einsum_equation"].split("->")
        ins = lhs.split(",")
        sizes: Dict[str, int] = {}
        for e, labs in zip(node["input_edges"], ins):
            edge = lg["edges"][e]
            shape = (edge.get("transform_chain") or {}).get("shapes", [ws.tensor_shape(edge["tensor_ref"])])[-1]
            sizes.update(dict(zip(labs, shape)))
        contraction = {lab for labs in ins for lab in labs if lab not in out}
        for i, r in enumerate(ent["router_ids"]):
            rg = _ranges(ws, name, ent["partition_dims"], i)
            for e, labs in zip(node["input_edges"], ins):
                t = lg["edges"][e]["tensor_ref"]
                if is_weight_tensor(t):
                    continue
                need[(r, t)] += math.prod((rg[l][1] - rg[l][0]) if l in out else sizes[l] for l in labs)
            macs[r] = math.prod(b - a for a, b in rg.values()) * math.prod(sizes[l] for l in contraction)
    for name, ent in g["tensor_nodes"].items():
        node = lg["nodes"].get(name)
        if node is None or ent.get("is_reference") or is_weight_tensor(name):
            continue
        producers = [e for e in node["input_edges"]
                     if lg["nodes"][lg["edges"][e]["source_node"]].get("resource_type") == "core"]
        if not producers:
            continue  # layer-group input: the DRAM only sends
        t = lg["edges"][producers[0]]["tensor_ref"]
        for i, r in enumerate(ent["router_ids"]):
            rg = _ranges(ws, name, ent["partition_dims"], i)
            need[(r, t)] += math.prod(b - a for a, b in rg.values())
    return need, macs


def check_conservation(ws: Workspace, g: dict, pass_group: dict) -> dict:
    """R6. Returns {"needed_bytes", "received_bytes", "overfetch"} for the history."""
    need, macs = theory(ws, g)
    got: Dict[Tuple[int, str], int] = defaultdict(int)
    for flow in pass_group["traffic"]:
        for r in flow["dst_list"]:
            got[(r, flow["tensor_id"])] += flow["bytes"]
    short = [(k, n, got.get(k, 0)) for k, n in need.items() if got.get(k, 0) < n]
    if short:
        lines = [f"router {r} tensor '{t}': needs {n} B, receives {g_} B" for (r, t), n, g_ in sorted(short)[:8]]
        raise InvalidLPSM("R6", "traffic would be dropped:\n    " + "\n    ".join(lines))
    ops: Dict[int, int] = defaultdict(int)
    for c in pass_group["compute_operations"]:
        ops[c["core"]] += c["ops"]
    bad = [(r, macs.get(r, 0), ops.get(r, 0)) for r in set(macs) | set(ops) if macs.get(r, 0) != ops.get(r, 0)]
    if bad:
        lines = [f"core {r}: tile has {m} MACs, pass_info runs {o}" for r, m, o in sorted(bad)[:8]]
        raise InvalidLPSM("R6", "compute does not match the tiles:\n    " + "\n    ".join(lines))
    needed, received = sum(need.values()), sum(got.values())
    return {"needed_bytes": needed, "received_bytes": received,
            "overfetch": received / needed if needed else 1.0}
