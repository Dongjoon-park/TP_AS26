"""TP_AS26 term project: the step policies of the SA operators (the only file you edit).

Each function below is one step of a baseline operator OP0-OP4 (README "Operators and steps").
The fixed code (framework/operators.py) builds `candidates`, the valid choices of the step, calls the
function, checks that the returned value is one of `candidates` and applies it.  The default
body `return rng.choice(candidates)` is the baseline.

You may change ONLY the lines between "# EDIT CODE BELOW [...]" and "# EDIT CODE ABOVE [...]":
the body of each step function ([0-1] ... [4-3]) and the [helpers] region, where you may add
your own functions ("def" only) and call them from any step function.
check_fixed_regions.py checks this (and the rules below) before every run:
  - no import, global, nonlocal, open, exec, eval, getattr, setattr, ...
  - no names that start with "__", no attributes that start with "_" or "f_", "gi_", "tb_", ...
  - no assignment to an attribute (x.a = 1) and no item assignment into an object that is not a
    local variable of the function (e.g. some_helper_result[0] = 1 on a module-level name)
  - [helpers]: only "def" statements, no decorators, constant default values only
  - randomness only through `rng` (seeded from the run seed: same seed -> same run)
While a step function runs it cannot start a process (e.g. tlm_sim), open a file or load code.

Arguments of every step function:
  ctx         Context of this iteration (README "ctx": current LP-SM, layer/tensor/hardware info,
              current result and tlm_sim logs, last candidate, history).  READ-ONLY: dicts are
              read-only mappings, lists are tuples, and no field can be set or added.
              ctx.mutable(x) returns a normal (dict/list) deep copy of any part of it.
  candidates  tuple of the valid choices (never empty); return one of them
  rng         random numbers of this iteration (seeded by run seed + iteration; the same in every
              step): random, uniform, randint, randrange, choice, choices, sample, shuffle, gauss, ...
"""

import math
from collections import Counter, defaultdict
from statistics import fmean, mean, median, pstdev, quantiles, stdev


# =============================================================================================
# Helper functions shared by the step functions ("def" statements only)
# =============================================================================================
# EDIT CODE BELOW [helpers]
# Example:
# def core_finish_ns(ctx):
#     """router id -> compute completion time (ns) of the current LP-SM."""
#     return {row["router_id"]: row["compute_complete_ns"] for row in ctx.logs["execution_time.csv"]
#             if row["component_type"] == "core" and row["compute_complete_ns"] is not None}
# EDIT CODE ABOVE [helpers]


# =============================================================================================
# OP0  Layer repartitioning: one layer keeps its cores and gets another partition_dims
# =============================================================================================
def op0_select_layer(ctx, candidates, rng):
    """[0-1] Layer to re-partition.
    candidates: layer names (str) that have another valid partition_dims for their core count."""
    # EDIT CODE BELOW [0-1]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [0-1]


def op0_select_dims(ctx, layer, candidates, rng):
    """[0-2] New partition_dims of `layer`.
    candidates: tuples of int, same product (core count), different from the current dims."""
    # EDIT CODE BELOW [0-2]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [0-2]


# =============================================================================================
# OP1  Core swap: two partitions exchange their cores (same layer allowed)
# =============================================================================================
def op1_select_cores(ctx, candidates, rng):
    """[1-1] The two cores that exchange their partitions (same layer allowed: then the order
    of the layer's partitions changes).
    candidates: router-id pairs (a, b) with a < b, one per pair of cores (every core holds a
    layer partition); ctx.core_owner(r) gives the (layer, index) of the partition on core r."""
    # EDIT CODE BELOW [1-1]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [1-1]


# =============================================================================================
# OP2  Core transfer: a core moves from layer A (donor) to layer B (receiver)
# =============================================================================================
def op2_select_donor_receiver(ctx, candidates, rng):
    """[2-1] Donor layer A and receiver layer B, as the pair (donor, receiver). The order matters:
    (A, B) moves a core from A to B, (B, A) moves one from B to A.
    candidates: layer-name pairs (str, str); the donor has >= 2 cores and a valid partition_dims
    for one core fewer, the receiver a valid partition_dims for one core more."""
    # EDIT CODE BELOW [2-1]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [2-1]


def op2_select_core_to_move(ctx, donor, receiver, candidates, rng):
    """[2-2] Which core of the donor moves to the receiver.
    candidates: router ids (int) of the donor's cores; the partitions after it in the donor's
    router_ids shift up by one."""
    # EDIT CODE BELOW [2-2]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [2-2]


def op2_select_dims(ctx, donor, receiver, core, candidates, rng):
    """[2-3] New partition_dims of the donor (one core fewer) and of the receiver (one core more),
    as the pair (donor_dims, receiver_dims).
    candidates: every combination of the two; each dims is a tuple of int whose product is the
    new core count of that layer."""
    # EDIT CODE BELOW [2-3]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [2-3]


def op2_select_insert_position(ctx, donor, receiver, core, receiver_dims, candidates, rng):
    """[2-4] Where the moved `core` (router id) goes in the receiver's router_ids. Partition i of
    the receiver (row-major over `receiver_dims`, last dim fastest) runs on router_ids[i].
    candidates: indices 0 .. len(router_ids of receiver) (later ones shift down)."""
    # EDIT CODE BELOW [2-4]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [2-4]


# =============================================================================================
# OP3  Tensor repartitioning: a DRAM tensor gets one partition more / fewer / other dims
# =============================================================================================
def op3_select_tensor(ctx, candidates, rng):
    """[3-1] DRAM tensor to re-partition (weights are not candidates).
    candidates: tensor node names (str) of ctx.lpsm["tensor_nodes"] that have a valid change."""
    # EDIT CODE BELOW [3-1]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [3-1]


def op3_select_action(ctx, tensor, candidates, rng):
    """[3-2] "inc" (+1 partition on an unused DRAM), "dec" (-1 partition) or "keep" (same count, other dims).
    candidates: the applicable ones of "dec", "inc", "keep"."""
    # EDIT CODE BELOW [3-2]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [3-2]


def op3_select_dims(ctx, tensor, action, candidates, rng):
    """[3-3] New partition_dims of `tensor` (for "keep": different from the current dims).
    candidates: tuples of int whose product is the new partition count."""
    # EDIT CODE BELOW [3-3]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [3-3]


def op3_select_dram_or_partition(ctx, tensor, action, dims, candidates, rng):
    """[3-4] action "inc": the DRAM (router id) that gets the new partition; candidates = DRAMs the tensor does not use.
    action "dec": the partition removed; candidates = indices into the tensor's router_ids.
    (Not called for "keep".)"""
    # EDIT CODE BELOW [3-4]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [3-4]


def op3_select_insert_position(ctx, tensor, dram, candidates, rng):
    """[3-5] action "inc" only: where `dram` goes in the tensor's router_ids.
    candidates: indices 0 .. len(router_ids)."""
    # EDIT CODE BELOW [3-5]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [3-5]


# =============================================================================================
# OP4  Tensor partition relocation: one partition of a DRAM tensor moves to another DRAM
# =============================================================================================
def op4_select_tensor(ctx, candidates, rng):
    """[4-1] DRAM tensor whose partition moves (weights are not candidates).
    candidates: tensor node names (str)."""
    # EDIT CODE BELOW [4-1]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [4-1]


def op4_select_partition(ctx, tensor, candidates, rng):
    """[4-2] Partition that moves.
    candidates: indices into ctx.lpsm["tensor_nodes"][tensor]["router_ids"]."""
    # EDIT CODE BELOW [4-2]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [4-2]


def op4_select_dram(ctx, tensor, partition, candidates, rng):
    """[4-3] Destination DRAM (router id) of the partition.
    candidates: every DRAM except the current one; a DRAM that already holds another partition
    of the same tensor is allowed (both partitions then sit on it)."""
    # EDIT CODE BELOW [4-3]
    return rng.choice(candidates)
    # EDIT CODE ABOVE [4-3]
