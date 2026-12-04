"""Baseline operators OP0-OP4 of the layer group, built from the 15 step functions of sa_operators.py.

For every step the fixed code here
  1. builds `candidates`: every option that still leads to a valid, changed LP-SM
     (options that would dead-end in a later step are left out),
  2. calls the step function of the policy module (the student's sa_operators.py, or the
     pristine baseline copy for the temperature calibration),
  3. checks that the returned value is one of the candidates (else StepError),
  4. applies it.
The operator itself is drawn uniformly among the applicable ones with the run's operator RNG.
"""

from __future__ import annotations

import copy
import itertools
import time
import traceback
from typing import Dict, List, Tuple

from .sandbox import StepRandom, guarded_call
from .workspace import Workspace, factorizations

# step label -> function name in sa_operators.py
STEP_FUNCTIONS = {
    "0-1": "op0_select_layer",
    "0-2": "op0_select_dims",
    "1-1": "op1_select_cores",
    "2-1": "op2_select_donor_receiver",
    "2-2": "op2_select_core_to_move",
    "2-3": "op2_select_dims",
    "2-4": "op2_select_insert_position",
    "3-1": "op3_select_tensor",
    "3-2": "op3_select_action",
    "3-3": "op3_select_dims",
    "3-4": "op3_select_dram_or_partition",
    "3-5": "op3_select_insert_position",
    "4-1": "op4_select_tensor",
    "4-2": "op4_select_partition",
    "4-3": "op4_select_dram",
}
OPERATORS = ("OP0", "OP1", "OP2", "OP3", "OP4")
OPERATOR_NAMES = {"OP0": "layer repartitioning", "OP1": "core swap", "OP2": "core transfer",
                  "OP3": "tensor repartitioning", "OP4": "tensor partition relocation"}


class StepError(Exception):
    def __init__(self, label: str, message: str):
        super().__init__(f"step [{label}] {STEP_FUNCTIONS[label]}(): {message}")
        self.label = label


class _Proposal:
    def __init__(self, policy, ctx, rng):
        self.policy, self.ctx, self.rng = policy, ctx, rng
        self.choices: Dict[str, object] = {}
        self.step_time = 0.0

    def ask(self, label: str, args: tuple, candidates) -> object:
        cands = tuple(candidates)
        fn = getattr(self.policy, STEP_FUNCTIONS[label])
        t0 = time.perf_counter()
        try:
            choice, violations = guarded_call(fn, self.ctx, *args, cands, self.rng)
        except Exception as exc:
            msg = "raised an exception:\n" + traceback.format_exc(limit=-3)
            if isinstance(exc, (TypeError, AttributeError)) and any(
                    k in str(exc) for k in ("mappingproxy", "tuple", "cannot assign to field", "StepRandom")):
                msg += ("\n  ctx, its contents and rng are read-only; copy what you want to change into a "
                        "local variable (ctx.mutable(x) gives a dict/list copy)")
            raise StepError(label, msg) from None
        finally:
            self.step_time += time.perf_counter() - t0
        if violations:
            raise StepError(label, "tried " + ", ".join(dict.fromkeys(violations)) + ": step functions "
                                   "may not start processes (e.g. the simulator), open files or load code")
        value = _as_tuple(choice)
        match = next((c for c in cands if type(value) is type(c) and value == c), _MISSING)
        if match is _MISSING:
            shown = ", ".join(repr(c) for c in cands[:10]) + (", ..." if len(cands) > 10 else "")
            raise StepError(label, f"returned {choice!r}, which is not one of the {len(cands)} "
                                   f"candidates ({shown})")
        self.choices[label] = match
        return match


_MISSING = object()


def _as_tuple(v):
    """Lists (also nested, e.g. a pair of partition_dims) compare like the candidate tuples."""
    return tuple(_as_tuple(x) for x in v) if isinstance(v, (list, tuple)) else v


def _caps(ws: Workspace, name: str) -> Tuple[int, ...]:
    return ws.caps(name)


def applicable(ws: Workspace, g: dict) -> Dict[str, bool]:
    """Which operators have at least one complete move from LP-SM group `g`."""
    return {"OP0": bool(_op0_layers(ws, g)), "OP1": len(_assigned_cores(g)) >= 2, "OP2": bool(_op2_donors(ws, g)[0]),
            "OP3": bool(_op3_tensors(ws, g)[0]), "OP4": bool(_op4_tensors(ws, g))}


def propose(ws: Workspace, g: dict, policy, ctx, op_rng, step_rng):
    """One neighbour of `g`: returns (operator, choices, new group LP-SM, seconds spent in the policy)."""
    ok = applicable(ws, g)
    ops = [op for op in OPERATORS if ok[op]]
    if not ops:
        raise RuntimeError("no operator is applicable to the current LP-SM")
    op = op_rng.choice(ops)
    new = copy.deepcopy(g)
    p = _Proposal(policy, ctx, StepRandom(step_rng))
    {"OP0": _op0, "OP1": _op1, "OP2": _op2, "OP3": _op3, "OP4": _op4}[op](ws, new, p)
    return op, p.choices, new, p.step_time


# ----- OP0 layer repartitioning --------------------------------------------------------------
def _op0_alternatives(ws, cn, layer):
    cur = tuple(cn[layer]["partition_dims"])
    return [f for f in factorizations(len(cn[layer]["router_ids"]), _caps(ws, layer)) if f != cur]


def _op0_layers(ws, g):
    cn = g["compute_nodes"]
    return [l for l in cn if l in ws.lg["nodes"] and _op0_alternatives(ws, cn, l)]


def _op0(ws, g, p):
    cn = g["compute_nodes"]
    layer = p.ask("0-1", (), _op0_layers(ws, g))
    dims = p.ask("0-2", (layer,), _op0_alternatives(ws, cn, layer))
    cn[layer]["partition_dims"] = list(dims)


# ----- OP1 core swap -------------------------------------------------------------------------
def _assigned_cores(g):
    """Router ids of the cores that hold a layer partition (each holds exactly one, rule R5)."""
    return sorted(r for ent in g["compute_nodes"].values() for r in ent["router_ids"])


def _slot_of(cn, router):
    for layer, ent in cn.items():
        if router in ent["router_ids"]:
            return layer, ent["router_ids"].index(router)
    raise KeyError(router)


def _op1(ws, g, p):
    cn = g["compute_nodes"]
    a, b = p.ask("1-1", (), itertools.combinations(_assigned_cores(g), 2))  # (a, b), a < b
    (la, ia), (lb, ib) = _slot_of(cn, a), _slot_of(cn, b)
    cn[la]["router_ids"][ia], cn[lb]["router_ids"][ib] = b, a


# ----- OP2 core transfer ---------------------------------------------------------------------
def _op2_donors(ws, g):
    cn = g["compute_nodes"]
    layers = [l for l in cn if l in ws.lg["nodes"]]
    n = {l: len(cn[l]["router_ids"]) for l in layers}
    receivers = [l for l in layers if factorizations(n[l] + 1, _caps(ws, l))]
    donors = [l for l in layers if n[l] >= 2 and factorizations(n[l] - 1, _caps(ws, l))
              and any(b != l for b in receivers)]
    return donors, receivers, n


def _op2(ws, g, p):
    cn = g["compute_nodes"]
    donors, receivers, n = _op2_donors(ws, g)
    a, b = p.ask("2-1", (), [(d, r) for d in donors for r in receivers if r != d])
    core = p.ask("2-2", (a, b), sorted(cn[a]["router_ids"]))
    idx = cn[a]["router_ids"].index(core)
    dims_a, dims_b = p.ask("2-3", (a, b, core), itertools.product(factorizations(n[a] - 1, _caps(ws, a)),
                                                                  factorizations(n[b] + 1, _caps(ws, b))))
    pos = p.ask("2-4", (a, b, core, dims_b), list(range(n[b] + 1)))
    cn[a]["router_ids"].pop(idx)
    cn[b]["router_ids"].insert(pos, core)
    cn[a]["partition_dims"] = list(dims_a)
    cn[b]["partition_dims"] = list(dims_b)


# ----- OP3 tensor repartitioning -------------------------------------------------------------
def _op3_actions(ws, tn, t) -> Dict[str, List[Tuple[int, ...]]]:
    ids, cur = tn[t]["router_ids"], tuple(tn[t]["partition_dims"])
    k, caps, acts = len(ids), _caps(ws, t), {}
    if any(r not in ids for r in ws.drams) and factorizations(k + 1, caps):
        acts["inc"] = list(factorizations(k + 1, caps))
    if k > 1 and factorizations(k - 1, caps):
        acts["dec"] = list(factorizations(k - 1, caps))
    keep = [f for f in factorizations(k, caps) if f != cur]
    if keep:
        acts["keep"] = keep
    return acts


def _op3_tensors(ws, g):
    tn = g["tensor_nodes"]
    acts = {t: _op3_actions(ws, tn, t) for t in ws.movable_tensors(g)}
    return [t for t in acts if acts[t]], acts


def _op3(ws, g, p):
    tn = g["tensor_nodes"]
    tensors, acts = _op3_tensors(ws, g)
    t = p.ask("3-1", (), tensors)
    action = p.ask("3-2", (t,), sorted(acts[t]))
    dims = p.ask("3-3", (t, action), acts[t][action])
    ids = tn[t]["router_ids"]
    if action == "inc":
        dram = p.ask("3-4", (t, action, dims), [r for r in ws.drams if r not in ids])
        pos = p.ask("3-5", (t, dram), list(range(len(ids) + 1)))
        ids.insert(pos, dram)
    elif action == "dec":
        idx = p.ask("3-4", (t, action, dims), list(range(len(ids))))
        ids.pop(idx)
    tn[t]["partition_dims"] = list(dims)


# ----- OP4 tensor partition relocation -------------------------------------------------------
def _op4_tensors(ws, g):
    return ws.movable_tensors(g) if len(ws.drams) >= 2 else []


def _op4(ws, g, p):
    tn = g["tensor_nodes"]
    t = p.ask("4-1", (), _op4_tensors(ws, g))
    ids = tn[t]["router_ids"]
    idx = p.ask("4-2", (t,), list(range(len(ids))))
    dram = p.ask("4-3", (t, idx), [r for r in ws.drams if r != ids[idx]])
    ids[idx] = dram  # another partition of the tensor may already sit on this DRAM: allowed
