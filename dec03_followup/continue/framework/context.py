"""The `ctx` argument of every step function in sa_operators.py (README "ctx").

The Context is read-only: no field can be set or added (frozen dataclass), every dict in it is a
read-only mapping (types.MappingProxyType) and every list a tuple. The data are copies, so the
step functions see the DSE state but cannot change it, and cannot pass information to another
step through ctx. `ctx.mutable(x)` gives a normal dict/list deep copy of any part.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Optional, Tuple

from .workspace import Workspace


def freeze(v):
    """Read-only deep copy: dict -> MappingProxyType, list/tuple -> tuple, set -> frozenset.
    Already frozen mappings are returned as they are (so frozen parts can be shared)."""
    if isinstance(v, MappingProxyType):
        return v
    if isinstance(v, dict):
        return MappingProxyType({k: freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(freeze(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return frozenset(freeze(x) for x in v)
    return v


def thaw(v):
    """Mutable deep copy of a frozen value: mappings -> dict, tuples -> list, frozensets -> set."""
    if isinstance(v, (MappingProxyType, dict)):
        return {k: thaw(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [thaw(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return {thaw(x) for x in v}
    return v


@dataclass(frozen=True)
class Context:
    iteration: int              # 1 .. n_iters
    n_iters: int
    temperature: float          # T of this iteration
    objective: str              # "edp" | "latency" | "energy"
    lpsm: dict                  # current LP-SM of the layer group: {"compute_nodes": {...}, "tensor_nodes": {...}}
    layers: Dict[str, dict]     # compute node -> info (einsum, shapes, MACs, inputs, consumers, split limits)
    tensors: Dict[str, dict]    # DRAM tensor node -> info (shape, bytes, producers, consumers, split limits)
    hw: dict                    # grid, cores, drams, router (x, y), chiplet of each router, MAC units
    current: dict               # result of the current LP-SM: latency_ns, energy_mj, edp, objective, energy_breakdown
    logs: Dict[str, tuple]      # tlm_sim logs of the current LP-SM, key = file name, value = tuple of row mappings
    last_candidate: Optional[dict]  # previous iteration's candidate (accepted or not): op, choices, lpsm, result, logs, ...
    history: List[dict]         # one dict per finished iteration (same columns as history.csv)
    best: dict                  # best LP-SM so far: iteration, objective, latency_ns, energy_mj, edp
    initial: dict               # result of the initial LP-SM

    def xy(self, router: int) -> Tuple[int, int]:
        """(x, y) = (column, row) of a router in the mesh."""
        return self.hw["xy"][router]

    def chiplet(self, router: int) -> int:
        return self.hw["chiplet"][router]

    def hops(self, a: int, b: int) -> int:
        """Mesh hops of the X-Y route a -> b (NoC + D2D links)."""
        (ax, ay), (bx, by) = self.hw["xy"][a], self.hw["xy"][b]
        return abs(ax - bx) + abs(ay - by)

    def core_owner(self, router: int) -> Optional[Tuple[str, int]]:
        """(layer, index) of the partition on core `router` in the current LP-SM (None if idle):
        ctx.lpsm["compute_nodes"][layer]["router_ids"][index] == router."""
        for layer, ent in self.lpsm["compute_nodes"].items():
            if router in ent["router_ids"]:
                return layer, ent["router_ids"].index(router)
        return None

    def d2d_hops(self, a: int, b: int) -> int:
        """Chiplet boundaries (NoP / D2D links) crossed by the X-Y route a -> b."""
        return self.hw["d2d_hops"][a][b]

    def mutable(self, value):
        """Normal (dict / list) deep copy of a part of ctx, e.g. ctx.mutable(ctx.lpsm)."""
        return thaw(value)


def static_info(ws: Workspace) -> Tuple[dict, dict, dict]:
    """layers, tensors, hw for the Context (built once per process, frozen)."""
    lg = ws.lg
    edges = lg["edges"]

    def consumers(name):
        return [edges[e]["target_node"] for e in lg["nodes"][name].get("output_edges", [])]

    layers = {}
    for name in ws.compute_nodes():
        node = lg["nodes"][name]
        lhs, out = node["einsum_equation"].split("->")
        inputs = []
        sizes = {}
        for e, labs in zip(node["input_edges"], lhs.split(",")):
            ed = edges[e]
            shape = (ed.get("transform_chain") or {}).get("shapes", [ws.tensor_shape(ed["tensor_ref"])])[-1]
            sizes.update(dict(zip(labs, shape)))
            inputs.append({"tensor": ed["tensor_ref"], "source": ed["source_node"], "labels": labs,
                           "shape": list(shape), "is_weight": "weight" in ed["tensor_ref"]})
        contraction = [lab for lab in lhs.replace(",", "") if lab not in out]
        k = 1
        for lab in dict.fromkeys(contraction):
            k *= sizes[lab]
        shape = ws.out_shape(name)
        macs = k
        for s in shape:
            macs *= s
        layers[name] = {"einsum": node["einsum_equation"], "output_labels": out, "output_shape": shape,
                        "output": ws.node_tensor(name), "contraction_size": k, "macs": macs,
                        "inputs": inputs, "consumers": consumers(name), "dim_limits": list(ws.caps(name)),
                        "constraints": dict(node.get("partition_constraints") or {})}
    tensors = {}
    g0 = ws.group_lpsm(ws.init_lpsm)
    for name in ws.movable_tensors(g0):
        node = lg["nodes"][name]
        shape = ws.out_shape(name)
        n = 1
        for s in shape:
            n *= s
        tensors[name] = {"tensor": ws.node_tensor(name), "labels": ws.out_labels(name), "shape": shape,
                         "bytes": n, "producers": [edges[e]["source_node"] for e in node.get("input_edges", [])],
                         "consumers": consumers(name), "dim_limits": list(ws.caps(name)),
                         "constraints": dict(node.get("partition_constraints") or {})}
    routers = sorted(ws.cores + ws.drams)
    hw = {"grid_x": ws.grid_x, "grid_y": ws.grid_y, "cores": list(ws.cores), "drams": list(ws.drams),
          "mac_units_per_core": ws.hardware.get("core_config", {}).get("num_mac_units_per_core"),
          "timing": dict(ws.hardware.get("timing_config", {})),
          "network": dict(ws.hardware.get("network_config", {})),
          "chiplet_cut_x": list(ws.cut_x), "chiplet_cut_y": list(ws.cut_y),
          "xy": {r: ws.xy(r) for r in routers}, "chiplet": {r: ws.chiplet(r) for r in routers},
          "d2d_hops": {a: {b: ws.d2d_hops(a, b) for b in routers} for a in routers}}
    return freeze(layers), freeze(tensors), freeze(hw)


def build_context(static: Tuple[dict, dict, dict], *, iteration: int, n_iters: int, temperature: float,
                  objective: str, lpsm: dict, current: dict, logs, last_candidate,
                  history, best: dict, initial: dict) -> Context:
    """Read-only Context. Pass large parts (logs, history rows, last_candidate) already frozen
    (freeze()) to avoid copying them again every iteration."""
    layers, tensors, hw = static
    f = freeze
    return Context(iteration=iteration, n_iters=n_iters, temperature=temperature, objective=objective,
                   lpsm=f(lpsm), layers=f(layers), tensors=f(tensors), hw=f(hw), current=f(current),
                   logs=f(logs), last_candidate=f(last_candidate), history=f(history), best=f(best),
                   initial=f(initial))
