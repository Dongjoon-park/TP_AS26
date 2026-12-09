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
# Values supplied by the framework
# - ctx is a Context from framework/context.py. framework/annealing.py creates it
#   at the start of each iteration. All steps share this read-only snapshot.
# - ctx.lpsm maps the current group's partitions to cores and DRAMs. Position in
#   router_ids determines the partition index. ctx.layers and ctx.tensors describe
#   shapes, axis labels, producers, consumers, and partition constraints.
# - ctx.hw holds the mesh, cores, DRAMs, router coordinates, chiplets, clocks, and
#   packet settings. ctx.xy and ctx.chiplet look up coordinates and chiplet IDs.
#   ctx.hops and ctx.d2d_hops count mesh hops and chiplet crossings, respectively.
# - ctx.current and ctx.logs hold the current placement's measured results and logs.
#   framework/evaluator.py reads flowID.csv. Its src, dst, amount, and dimN fields
#   describe the endpoints, payload size, and tensor bounds of each flow.
# - ctx.history records completed iterations, measured EDP, and acceptance decisions.
#   ctx.last_candidate holds the previous proposal. ctx.best and ctx.initial
#   hold the best result so far and the starting result, respectively.
# - framework/operators.py supplies valid candidates and choices from earlier steps.
#   Each step returns one candidate, which the framework applies to the new placement.
# - rng is seeded per iteration. The estimates here rank proposals. NetTLM measures
#   their actual EDP, which the simulated annealing loop uses for acceptance.
# - math provides arithmetic helpers. Counter and defaultdict aggregate or index flows.

# Return the directed path from source to target, moving along X before Y.
# Each edge is (from_router, to_router, kind). Self-edges represent injection and ejection.
def xy_links(ctx, source, target):
    """Directed XY links, including one injection and one ejection resource."""
    width = ctx.hw["grid_x"]
    sx, sy = ctx.xy(source)
    tx, ty = ctx.xy(target)
    current = source
    edges = [(source, source, 0)]
    for step, move in ((1 if tx > sx else -1, abs(tx - sx)),
                       (width if ty > sy else -width, abs(ty - sy))):
        for unused in range(move):
            nxt = current + step
            edges.append((current, nxt, 0))
            current = nxt
    edges.append((target, target, 1))
    return tuple(edges)


# Combine the paths from one sender to multiple destinations into a set.
# Count links shared by multicast paths once.
def route_resources(routes, source, destinations):
    """Count a multicast link once, including when paths share a prefix."""
    edges = set()
    for dest in destinations:
        edges.update(routes[source, dest])
    return edges


# Read a clock period from ctx.hw in nanoseconds. Numeric values pass through.
# Strip the ns suffix from strings and use default if the key is missing.
def clock_ns(ctx, key, default):
    value = ctx.hw["timing"].get(key, default)
    if isinstance(value, (float, int)):
        return value
    return float(value.removesuffix("ns"))


# Round the payload up to 32-byte body flits and compute the number of packets
# from the configured body flits per packet. Add one header flit per packet.
def wire_flits(ctx, payload):
    body = math.ceil(payload / 32)
    return body + math.ceil(body / ctx.hw["network"].get("num_body_flit", 16))


# Build a network model from the current simulation logs. Store XY paths, estimated
# energy per flit, clock periods, and flow indices associated with each router.
# Use flit count times clock period as link pressure. Return the peak and the sum
# of the fourth powers of the normalized pressures for scoring candidate changes.
def placement_model(ctx):
    routers = tuple(ctx.hw["xy"])
    routes = {(a, b): xy_links(ctx, a, b) for a in routers for b in routers}
    clocks = {}
    energy = {}
    noc = clock_ns(ctx, "noc_clk_period", 1)
    nop = clock_ns(ctx, "nop_clk_period", 2)
    dram = clock_ns(ctx, "dram_clk_period", 3)
    # Reuse measured pJ per hop when the current run exercises each fabric.
    bd = ctx.current.get("energy_breakdown", {})
    def hop_cost(kind, default):
        hops = bd.get(kind + "_hops", 0)
        pj = bd.get(kind + "_pj")
        return round(pj / hops, 8) if hops and pj is not None else default
    noc_energy = hop_cost("noc", 102.4)
    nop_energy = hop_cost("nop", 614.4)
    for path in routes.values():
        for edge in path:
            if edge in clocks:
                continue
            a, b, _ = edge
            boundary = ctx.chiplet(a) != ctx.chiplet(b)
            clocks[edge] = (dram if a in ctx.hw["drams"] else noc) if a == b else (nop if boundary else noc)
            energy[edge] = 0 if a == b else (nop_energy if boundary else noc_energy)

    flow_by_core = defaultdict(set)
    flows = []
    load = Counter()
    for row in ctx.logs.get("flowID.csv", ()):
        source = row["src"]
        dests = tuple(int(x) for x in str(row["dst"]).split("/") if x)
        if not dests:
            continue
        edges = route_resources(routes, source, dests)
        flits = wire_flits(ctx, row["amount"])
        for edge in edges:
            load[edge] += flits
        for router in (source,) + dests:
            flow_by_core[router].add(len(flows))
        flows.append((source, dests, flits, edges, row))

    pressure = {edge: load[edge] * period for edge, period in clocks.items()}
    peak = max(pressure.values(), default=0)
    norm4 = sum((t / max(peak, 1)) ** 4 for t in pressure.values())
    return routes, clocks, energy, flows, flow_by_core, pressure, peak, norm4


# Count how many flits each link gains or loses when a flow's endpoints change.
# Only links that differ between the old and new paths contribute to link_cost.
def placement_delta(ctx, model, moved):
    routes, clocks, energy, flows, by_core, pressure, peak, norm4 = model
    difference = Counter()
    for index, source, dests in moved:
        _, _, flits, before, _ = flows[index]
        after = route_resources(routes, source, dests)
        for edge in before - after:
            difference[edge] -= flits
        for edge in after - before:
            difference[edge] += flits
    return link_cost(ctx, model, difference)


# Check whether the average flow payload is at least 16 packets' worth of body data.
# OP2 uses traffic redistribution at or above this threshold and distance below it.
def use_link_model(ctx):
    """Use fractional traffic estimates for flows averaging at least 16 packets."""
    flows = ctx.logs.get("flowID.csv", ())
    packet_bytes = 32 * ctx.hw["network"].get("num_body_flit", 16)
    return bool(flows) and sum(f["amount"] for f in flows) >= len(flows) * 16 * packet_bytes


# Pick the core with the lowest average weighted distance to the receiving layer.
# Charge four extra hops per chiplet crossing. Break ties by existing traffic volume.
def local_transfer_core(ctx, receiver, candidates):
    flows = ctx.logs.get("flowID.csv", ())
    members = set(ctx.lpsm["compute_nodes"][receiver]["router_ids"])
    partners = Counter()
    for flow in flows:
        src = flow["src"]
        dests = tuple(int(r) for r in str(flow["dst"]).split("/") if r)
        if src in members:
            for d in dests:
                partners[d] += flow["amount"]
        if any(d in members for d in dests):
            partners[src] += flow["amount"]
    return min(candidates, key=lambda core: (
        sum(ctx.hops(core, r) + 4 * ctx.d2d_hops(core, r) for r in members) / len(members),
        -partners[core]))


# Model the donor's and receiver's partitions as one-dimensional intervals.
# Redistribute measured flow volumes in proportion to the old and new interval
# overlaps, accounting for shared multicast links. Score the resulting link changes
# with link_cost. This approximates the effect of multidimensional repartitioning.
def transfer_cost(ctx, model, donor, receiver, core, pos):
    """Approximate repartitioning by overlap of normalized partition intervals."""
    nodes = ctx.lpsm["compute_nodes"]
    source = nodes[donor]["router_ids"]
    target = nodes[receiver]["router_ids"]
    reduced = tuple(r for r in source if r != core)
    expanded = target[:pos] + (core,) + target[pos:]
    routes, clocks, energy, flows, by_core, pressure, peak, norm4 = model
    shares = {}
    affected = set()
    for old, new in ((source, reduced), (target, expanded)):
        n, m = len(old), len(new)
        for i, router in enumerate(old):
            left, right = i * m, (i + 1) * m
            shares[router] = [(new[j], (min(right, (j + 1) * n) - max(left, j * n)) / m)
                              for j in range(left // n, (right - 1) // n + 1)]
            affected.update(by_core.get(router, ()))
    delta = Counter()
    for index in affected:
        src, dests, flits, before, _ = flows[index]
        for edge in before:
            delta[edge] -= flits
        for start, fraction in shares.get(src, ((src, 1.0),)):
            # A multicast packet traverses a shared link at most once.
            unused = {}
            for dest in dests:
                probability = Counter()
                for end, weight in shares.get(dest, ((dest, 1.0),)):
                    if start != end:
                        for edge in routes[start, end]:
                            probability[edge] += weight
                for edge, prob in probability.items():
                    unused[edge] = unused.get(edge, 1.0) * (1.0 - prob)
            for edge, miss in unused.items():
                delta[edge] += flits * fraction * (1.0 - miss)
    return link_cost(ctx, model, delta, repartition=True)


# Estimate changes in network energy and latency from the link flit deltas.
# Fourth powers emphasize busy links. Only OP2 adjusts the baseline delay weight for repartitioning.
# For EDP, return (1 + relative energy change) * (1 + relative latency change) - 1.
def link_cost(ctx, model, difference, repartition=False):
    _, clocks, energy, _, _, pressure, peak, norm4 = model
    if not difference:
        return 0.0
    unit = max(peak, 1)
    updated4 = norm4
    net_pj = 0.0
    for edge, flits in difference.items():
        old = pressure[edge]
        new = old + clocks[edge] * flits
        updated4 += (new / unit) ** 4 - (old / unit) ** 4
        net_pj += energy[edge] * flits
    # Smooth peak service time over several busy links. Sum of flit-hops is
    # exact for a relocated fixed traffic matrix, including shared links.
    delay_change = unit * (max(updated4, 0) ** 0.25 - norm4 ** 0.25)
    e_change = net_pj / max(ctx.current["energy_mj"] * 1e9, 1)
    # Give congestion more weight when the busiest link is busy for most of the run.
    latency = max(ctx.current["latency_ns"], 1)
    sensitivity = max(0.15, min(0.5, peak / latency)) if repartition else 0.15
    t_change = sensitivity * delay_change / latency
    if ctx.objective == "latency":
        return t_change
    if ctx.objective == "energy":
        return e_change
    return (1 + e_change) * (1 + t_change) - 1


# Sort by score and randomly select among at most five candidates near the minimum.
# The tolerance scales with temperature. In the second half, v8 drops the 0.0015 floor.
def prefer(ctx, ranked, rng):
    """Explore close analytical choices and avoid repeating rejected moves."""
    ranked = sorted(ranked, key=lambda pair: pair[0])
    bound = ranked[0][0] + max(0.0015, ctx.temperature * 0.16)
    # As SA cools, narrow the near-tie band for all step scores.
    if ctx.iteration > ctx.n_iters // 2:
        bound = ranked[0][0] + ctx.temperature * 0.16
    shortlist = [choice for score, choice in ranked[:5] if score <= bound]
    return rng.choice(shortlist)


# Estimate the cost of swapping the partitions on cores a and b.
# Remap the sources and destinations of affected flows, then score the link changes.
def core_swap_score(ctx, model, a, b):
    _, _, _, flows, by_core, _, _, _ = model
    moved = []
    remap = {a: b, b: a}
    for i in by_core.get(a, set()) | by_core.get(b, set()):
        source, dests, _, _, _ = flows[i]
        moved.append((i, remap.get(source, source), tuple(remap.get(d, d) for d in dests)))
    return placement_delta(ctx, model, moved)


# Divide one axis into parts using alignment-sized blocks. Distribute extra blocks
# to the earliest partitions. Each interval includes its start and excludes its end.
def axis_tiles(size, parts, alignment):
    quotient, extra = divmod(size // alignment, parts)
    limits = []
    left = 0
    for i in range(parts):
        right = left + alignment * (quotient + (i < extra))
        limits.append((left, right))
        left = right
    return limits


# Combine aligned intervals across axes to get each tensor tile's bounds.
# The tile index along the last axis changes fastest.
def tensor_tiles(info, dims):
    tiles = [()]
    for size, label, parts in zip(info["shape"], info["labels"], dims):
        rule = info["constraints"].get(label, "")
        align = int(rule.split(":")[1]) if rule.startswith("aligned:") else 1
        limits = axis_tiles(size, parts, align)
        tiles = [tile + (interval,) for tile in tiles for interval in limits]
    return tiles


# Read the tensor range covered by a flow from its dim0, dim1, and later fields.
# Use the entire axis when its field is empty or missing.
def flow_box(row, shape):
    bounds = []
    for axis, size in enumerate(shape):
        cell = row.get("dim" + str(axis))
        bounds.append(tuple(map(int, str(cell).split("-"))) if cell else (0, size))
    return tuple(bounds)


# Multiply the overlap lengths across all axes to get the number of shared elements.
def box_overlap(a, b):
    return math.prod(max(0, min(hi, other_hi) - max(lo, other_lo))
                     for (lo, hi), (other_lo, other_hi) in zip(a, b))


# Resolve the tensor node to its logged tensor name and find the matching flow indices.
def tensor_flow_ids(ctx, model, tensor):
    name = ctx.tensors[tensor]["tensor"]
    return [i for i, flow in enumerate(model[3]) if flow[4]["tensor"] == name]


# Collect rejected values for a step since the most recent accepted move.
# When prefix is set, only include rows where the earlier step choices match.
def rejected_options(ctx, step, prefix=()):
    """Return choices rejected with this prefix in the current placement."""
    seen = set()
    # Carry rejected layer splits across small placement changes until a
    # repartition changes the underlying geometry. Expire evidence after 12 steps.
    if step == "0-2" and len(ctx.history) >= 10:
        for past in reversed(ctx.history[-12:]):
            if past["accepted"] and past["operator"] in ("OP0", "OP2", "OP3"):
                break
            c = past["choices"]
            if not past["accepted"] and past["delta"] > 0.02 and step in c and all(c.get(k) == v for k, v in prefix):
                seen.add(c[step])
    for row in reversed(ctx.history):
        if row["accepted"]:
            break
        choices = row["choices"]
        if step in choices and all(choices.get(k) == v for k, v in prefix):
            seen.add(choices[step])
    return seen


# Find OP4 moves rejected with an acceptance probability of 5% or less at this placement.
# Keep only moves that identify the tensor, partition, and destination DRAM.
def op4_rejected_moves(ctx):
    """Find fully specified OP4 moves rejected since the last accepted proposal."""
    rejected = set()
    for row in reversed(ctx.history):
        if row["accepted"]:
            break
        if row["operator"] == "OP4" and row["accept_prob"] <= 0.05:
            choices = row["choices"]
            if all(key in choices for key in ("4-1", "4-2", "4-3")):
                rejected.add((choices["4-1"], choices["4-2"], choices["4-3"]))
    return rejected


# Find flows that use the original DRAM and lie entirely inside the partition.
# Estimate the cost of moving those endpoints to another DRAM, skipping rejected moves.
# Return (score, (tensor, partition, destination DRAM)) entries in ascending score order.
def dram_moves(ctx, model, tensor, partitions, drams):
    rejected = op4_rejected_moves(ctx)
    info = ctx.tensors[tensor]
    entry = ctx.lpsm["tensor_nodes"][tensor]
    tiles = tensor_tiles(info, entry["partition_dims"])
    current = entry["router_ids"]
    flow_ids = tensor_flow_ids(ctx, model, tensor)
    ranked = []
    for part in partitions:
        source_dram = current[part]
        matching = []
        for i in flow_ids:
            src, dests, _, _, row = model[3][i]
            if src != source_dram and source_dram not in dests:
                continue
            box = flow_box(row, info["shape"])
            if box_overlap(box, tiles[part]) == math.prod(hi - lo for lo, hi in box):
                matching.append((i, src, dests))
        for dram in drams:
            if dram == source_dram or (tensor, part, dram) in rejected:
                continue
            moved = [(i, dram if src == source_dram else src,
                      tuple(dram if d == source_dram else d for d in dests))
                     for i, src, dests in matching]
            score = placement_delta(ctx, model, moved)
            if matching:
                ranked.append((score, (tensor, part, dram)))
    return sorted(ranked)


# Estimate layer service cost from the largest output tile and MAC parallelism.
# Include non-weight input and output access costs. If an output split uses an axis
# absent from an input, v8 also charges for partitions that read that input again.
def layer_profile(ctx, layer, dims):
    info = ctx.layers[layer]
    shape = info["output_shape"]
    labels = info["output_labels"]
    axes = []
    for size, label, parts in zip(shape, labels, dims):
        rule = info["constraints"].get(label, "")
        align = int(rule.split(":")[1]) if rule.startswith("aligned:") else 1
        axes.append(max(hi - lo for lo, hi in axis_tiles(size, parts, align)))
    lanes = max(1, round(math.sqrt(ctx.hw["mac_units_per_core"] or 1024)))
    contraction = math.ceil(info["contraction_size"] / lanes)
    calc = math.prod(axes[:-1]) * math.ceil(axes[-1] / lanes) * contraction
    factors = dict(zip(labels, dims))
    local_bytes = sum(math.prod(math.ceil(n / factors.get(label, 1))
                               for n, label in zip(inp["shape"], inp["labels"]))
                      for inp in info["inputs"] if not inp["is_weight"])
    # Price repeated input reads on axes absent from each input tensor.
    replicated = 0
    for inp in info["inputs"]:
        if not inp["is_weight"]:
            copies = math.prod(factors[k] for k in labels if k not in inp["labels"])
            replicated += (copies - 1) * math.prod(inp["shape"])
    # A replicated activation consumes receive bandwidth on multiple cores.
    # Use a sublinear fan-out penalty capped to account for multicast sharing.
    fanout_cost = min(4.0, math.sqrt(math.prod(dims)))
    return calc + (local_bytes + math.prod(axes) + fanout_cost * replicated / math.prod(dims)) / 32


# Use the proposed splits for the donor and receiver and the current splits elsewhere.
# Score the group as the largest layer cost plus 12% of the sum of all layer costs.
def layer_transfer_score(ctx, donor, receiver, dims_donor, dims_receiver):
    total = 0.0
    peak = 0.0
    for layer, entry in ctx.lpsm["compute_nodes"].items():
        dims = dims_donor if layer == donor else dims_receiver if layer == receiver else entry["partition_dims"]
        service = layer_profile(ctx, layer, dims)
        total += service
        peak = max(peak, service)
    return peak + 0.12 * total


# Recursively enumerate axis factors whose product is count and that respect caps.
# OP0 and OP2 use this for core partitions. OP3 uses it for DRAM tensor partitions.
def factorings(caps, count):
    if len(caps) == 1:
        return [(count,)] if count <= caps[0] else []
    return [(k,) + tail for k in range(1, min(count, caps[0]) + 1) if count % k == 0
            for tail in factorings(caps[1:], count // k)]


# Score the largest tile's relative size, producer/consumer split mismatch, and tile count.
# A smaller greatest common divisor indicates more split boundaries that do not align.
def tensor_split_score(ctx, tensor, dims):
    info = ctx.tensors[tensor]
    tile_largest = max(math.prod(hi - lo for lo, hi in tile) for tile in tensor_tiles(info, dims))
    fragmentation = 0.0
    for peer in info["producers"] + info["consumers"]:
        if peer not in ctx.layers:
            continue
        layer = ctx.layers[peer]
        peer_dims = ctx.lpsm["compute_nodes"][peer]["partition_dims"]
        if tuple(info["shape"]) == layer["output_shape"] and peer in info["producers"]:
            aligned_dims = peer_dims
        else:
            inputs = [i for i in layer["inputs"] if i["tensor"] == info["tensor"]]
            if not inputs or tuple(inputs[0]["shape"]) != info["shape"]:
                continue
            axes = dict(zip(layer["output_labels"], peer_dims))
            aligned_dims = [axes.get(label, 1) for label in inputs[0]["labels"]]
        for d, p in zip(dims, aligned_dims):
            fragmentation += (d - math.gcd(d, p)) * (0.3 if p == 1 else 1)
    partitions = math.prod(dims)
    return tile_largest / max(info["bytes"], 1) + 0.038 * fragmentation + 0.012 * partitions


# Estimate DRAM traffic from overlaps between logged flows and the proposed tiles.
# Combine the tensor's peak link load and transmission energy. No current step calls this.
def tensor_insertion_score(ctx, model, tensor, dims, routers):
    """Approximate a repartition by intersecting measured flows with new shards."""
    routes, clocks, energy, flows, _, _, _, _ = model
    info = ctx.tensors[tensor]
    tiles = tensor_tiles(info, dims)
    traffic = Counter()
    for i in tensor_flow_ids(ctx, model, tensor):
        source, destinations, _, _, row = flows[i]
        box = flow_box(row, info["shape"])
        size = math.prod(hi - lo for lo, hi in box)
        if not size:
            continue
        for dest_dram, tile in zip(routers, tiles):
            overlap = box_overlap(box, tile)
            if not overlap:
                continue
            src = dest_dram if source in ctx.hw["drams"] else source
            dests = tuple(dest_dram if d in ctx.hw["drams"] else d for d in destinations)
            flits = wire_flits(ctx, overlap * row["amount"] / size)
            for edge in route_resources(routes, src, dests):
                traffic[edge] += flits
    traffic_peak = max((n * clocks[e] for e, n in traffic.items()), default=0)
    traffic_pj = sum(n * energy[e] for e, n in traffic.items())
    return (traffic_peak / max(ctx.current["latency_ns"], 1)
            + traffic_pj / max(ctx.current["energy_mj"] * 1e9, 1))


# Remove this tensor's old DRAM traffic while retaining other traffic.
# Prepare traffic fragments for the new tiles and return a function that scores
# a DRAM order. Scoring reuses cached link loads for each tile and DRAM pair.
def dram_order_estimator(ctx, model, tensor, dims):
    """Estimate the change in network service pressure for each DRAM order."""
    routes, clocks, energy, flows, _, pressure, peak, _ = model
    info = ctx.tensors[tensor]
    tiles = tensor_tiles(info, dims)
    fragments = [[] for tile in tiles]
    background = pressure.copy()
    drams = set(ctx.hw["drams"])
    for index in tensor_flow_ids(ctx, model, tensor):
        src, dests, old_flits, old_edges, row = flows[index]
        if src not in drams and not any(d in drams for d in dests):
            continue
        box = flow_box(row, info["shape"])
        volume = math.prod(hi - lo for lo, hi in box)
        if volume <= 0:
            continue
        for edge in old_edges:
            background[edge] -= old_flits * clocks[edge]
        for tile_index, tile in enumerate(tiles):
            overlap = box_overlap(box, tile)
            if overlap:
                flits = wire_flits(ctx, row["amount"] * overlap / volume)
                fragments[tile_index].append((src, dests, flits))
    unit = max(peak, 1)
    baseline4 = sum((v / unit) ** 4 for v in background.values())
    cache = {}

    # Count the flits on each link when this tile is assigned to this DRAM.
    # Cache the result for repeated evaluations of the same tile and DRAM pair.
    def loads(tile_index, dram):
        key = (tile_index, dram)
        if key not in cache:
            counts = Counter()
            for src, dests, flits in fragments[tile_index]:
                source = dram if src in drams else src
                targets = tuple(dram if d in drams else d for d in dests)
                for edge in route_resources(routes, source, targets):
                    counts[edge] += flits
            cache[key] = counts
        return cache[key]

    # Add the new tiles' link loads to the background traffic. Normalize the extra
    # network service cost and transmission energy by the current measured values.
    def score(order):
        counts = Counter()
        for i, dram in enumerate(order):
            counts.update(loads(i, dram))
        delta4 = 0.0
        net_pj = 0.0
        for edge, flits in counts.items():
            before = background[edge] / unit
            after = before + flits * clocks[edge] / unit
            delta4 += after ** 4 - before ** 4
            net_pj += flits * energy[edge]
        extra_service = unit * ((baseline4 + delta4) ** 0.25 - baseline4 ** 0.25)
        return (extra_service / max(ctx.current["latency_ns"], 1)
                + net_pj / max(ctx.current["energy_mj"] * 1e9, 1))

    return score


# For each action, compare DRAM orders for up to two promising split shapes.
# Rank plans by network and split cost. The result includes the action, split, DRAM
# or partition to remove, and insertion position. Return None if no plan is available.
def op3_plan(ctx, tensor, actions, allowed_dims=None):
    """Rank (action, shape, DRAM order) by their estimated network impact."""
    entry = ctx.lpsm["tensor_nodes"][tensor]
    ids = entry["router_ids"]
    info = ctx.tensors[tensor]
    drams = tuple(sorted(set(ctx.hw["drams"]) - set(ids)))
    count = len(ids)
    shapes = []
    for action in actions:
        partitions = count + {"inc": 1, "dec": -1, "keep": 0}[action]
        if partitions < 1 or (action == "inc" and not drams):
            continue
        dims = allowed_dims if allowed_dims is not None else factorings(info["dim_limits"], partitions)
        ranked = sorted((tensor_split_score(ctx, tensor, d), d)
                        for d in dims if d != entry["partition_dims"])
        if ranked:
            shapes.append((action, ranked[:2]))
    # Build the routing model once per callback and use it across legal shapes.
    model = placement_model(ctx)
    has_traffic = any(src in ctx.hw["drams"] or any(d in ctx.hw["drams"] for d in dests)
                      for src, dests, _, _, row in model[3] if row["tensor"] == info["tensor"])
    best = None
    for action, ranked in shapes:
        if action == "inc":
            orders = [(ids[:i] + (dram,) + ids[i:], dram, i)
                      for dram in drams for i in range(count + 1)]
        elif action == "dec":
            orders = [(ids[:i] + ids[i+1:], i, 0) for i in range(count)]
        else:
            orders = [(ids, 0, 0)]
        for split_cost, dims in ranked:
            if has_traffic:
                score = dram_order_estimator(ctx, model, tensor, dims)
                network, dram_or_part, position = min((score(order), d, i) for order, d, i in orders)
            else:
                network = 0.0
                _, dram_or_part, position = orders[0]
            # The geometric score also keeps the analytical model from
            # treating a tiny difference in network cost as a strong signal.
            candidate = (network + 0.05 * split_cost, split_cost, action, dims, dram_or_part, position)
            if best is None or candidate < best:
                best = candidate
    return best
# EDIT CODE ABOVE [helpers]


# =============================================================================================
# OP0  Layer repartitioning: one layer keeps its cores and gets another partition_dims
# =============================================================================================
def op0_select_layer(ctx, candidates, rng):
    """[0-1] Layer to re-partition.
    candidates: layer names (str) that have another valid partition_dims for their core count."""
    # EDIT CODE BELOW [0-1]
    # Look for layers with untried splits that use the same number of cores.
    # Rank each layer by the cost difference between its current split and the best alternative.
    choices = []
    exhausted = []
    for layer in candidates:
        entry = ctx.lpsm["compute_nodes"][layer]
        old = entry["partition_dims"]
        alternatives = factorings(ctx.layers[layer]["dim_limits"], len(entry["router_ids"]))
        old_service = layer_profile(ctx, layer, old)
        seen = rejected_options(ctx, "0-2", (("0-1", layer),))
        valid = [d for d in alternatives if d != old]
        remaining = [d for d in valid if d not in seen]
        if not remaining:
            score = min(layer_profile(ctx, layer, d) for d in valid)
            exhausted.append(((score - old_service) / ctx.current["latency_ns"], layer))
            continue
        best = min(layer_profile(ctx, layer, d) for d in remaining)
        choices.append(((best - old_service) / ctx.current["latency_ns"], layer))
    return prefer(ctx, choices or exhausted, rng)
    # EDIT CODE ABOVE [0-1]


def op0_select_dims(ctx, layer, candidates, rng):
    """[0-2] New partition_dims of `layer`.
    candidates: tuples of int, same product (core count), different from the current dims."""
    # EDIT CODE BELOW [0-2]
    # Skip rejected splits for this layer and placement when alternatives remain.
    # Normalize their service estimates by current latency and call prefer.
    seen = rejected_options(ctx, "0-2", (("0-1", layer),))
    candidates = [d for d in candidates if d not in seen] or candidates
    service = [(layer_profile(ctx, layer, dims) / ctx.current["latency_ns"], dims) for dims in candidates]
    return prefer(ctx, service, rng)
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
    # Skip rejected swaps when alternatives remain. Use mixed sampling above 850 pairs.
    # Prefer estimated improvements if available, then sample among the closest scores.
    model = placement_model(ctx)
    rejected = rejected_options(ctx, "1-1")
    pool = [pair for pair in candidates if pair not in rejected] or candidates
    if len(pool) > 850:
        # Keep a random exploration budget and cover high-volume endpoints.
        traffic = Counter()
        for src, dests, flits, _, _ in model[3]:
            traffic[src] += flits
            for dest in dests:
                traffic[dest] += flits
        ordered = sorted(pool, key=lambda pair: -(traffic[pair[0]] + traffic[pair[1]]))
        pool = ordered[:425] + rng.sample(ordered[425:], 425)
    # After repeated failures on a stable placement, a low predicted
    # score may reflect model bias. Explore a different pair of endpoints.
    if len(ctx.history) >= 10 and len(rejected) >= 2:
        used = {router for pair in rejected for router in pair}
        pool = [pair for pair in pool if not used.intersection(pair)] or pool
    ranked = [(core_swap_score(ctx, model, a, b), (a, b)) for a, b in pool]
    improving = [item for item in ranked if item[0] < 0]
    return prefer(ctx, improving or ranked, rng)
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
    # Choose an ordered donor and receiver pair for a one-core transfer.
    # Prefer directions with fewer than two rejections at probabilities of 5% or less.
    # Compare group service costs after picking a split for each resulting core count.
    compute = ctx.lpsm["compute_nodes"]
    choices = []
    # After two failed cores, explore another transfer direction in this placement.
    failures = Counter()
    for row in reversed(ctx.history):
        if row["accepted"]:
            break
        if row["operator"] == "OP2" and row["accept_prob"] <= 0.05:
            failures[row["choices"]["2-1"]] += 1
    fresh = [pair for pair in candidates if failures[pair] < 2]
    for donor, receiver in fresh or candidates:
        a = factorings(ctx.layers[donor]["dim_limits"], len(compute[donor]["router_ids"]) - 1)
        b = factorings(ctx.layers[receiver]["dim_limits"], len(compute[receiver]["router_ids"]) + 1)
        best_a = min(a, key=lambda d: layer_profile(ctx, donor, d))
        best_b = min(b, key=lambda d: layer_profile(ctx, receiver, d))
        score = layer_transfer_score(ctx, donor, receiver, best_a, best_b)
        choices.append((score / ctx.current["latency_ns"], (donor, receiver)))
    return prefer(ctx, choices, rng)
    # EDIT CODE ABOVE [2-1]


def op2_select_core_to_move(ctx, donor, receiver, candidates, rng):
    """[2-2] Which core of the donor moves to the receiver.
    candidates: router ids (int) of the donor's cores; the partitions after it in the donor's
    router_ids shift up by one."""
    # EDIT CODE BELOW [2-2]
    # Skip cores rejected for this transfer direction when alternatives remain.
    # Use distance for light traffic. Otherwise score each core at its best insertion position.
    seen = rejected_options(ctx, "2-2", (("2-1", (donor, receiver)),))
    pool = [core for core in candidates if core not in seen] or candidates
    if not use_link_model(ctx):
        return local_transfer_core(ctx, receiver, pool)
    model = placement_model(ctx)
    size = len(ctx.lpsm["compute_nodes"][receiver]["router_ids"])
    return min(pool, key=lambda core: min(
        transfer_cost(ctx, model, donor, receiver, core, pos) for pos in range(size + 1)))
    # EDIT CODE ABOVE [2-2]


def op2_select_dims(ctx, donor, receiver, core, candidates, rng):
    """[2-3] New partition_dims of the donor (one core fewer) and of the receiver (one core more),
    as the pair (donor_dims, receiver_dims).
    candidates: every combination of the two; each dims is a tuple of int whose product is the
    new core count of that layer."""
    # EDIT CODE BELOW [2-3]
    # Rank valid pairs of donor and receiver splits by estimated group service cost.
    # The previous step selected the core. This step compares the partition shapes.
    choices = [(layer_transfer_score(ctx, donor, receiver, a, b) / ctx.current["latency_ns"], (a, b))
               for a, b in candidates]
    return prefer(ctx, choices, rng)
    # EDIT CODE ABOVE [2-3]


def op2_select_insert_position(ctx, donor, receiver, core, receiver_dims, candidates, rng):
    """[2-4] Where the moved `core` (router id) goes in the receiver's router_ids. Partition i of
    the receiver (row-major over `receiver_dims`, last dim fastest) runs on router_ids[i].
    candidates: indices 0 .. len(router_ids of receiver) (later ones shift down)."""
    # EDIT CODE BELOW [2-4]
    # Choose an index in the receiving layer's router_ids for the transferred core.
    # For heavy traffic, rank by link cost and break ties by locality. For light traffic,
    # rank by locality alone.
    routers = ctx.lpsm["compute_nodes"][receiver]["router_ids"]
    fastest = receiver_dims[-1]
    # Sum mesh distances and chiplet crossing penalties between consecutive cores.
    # Give neighbors within the same last-axis partition block a weight of 1.5.
    def locality(pos):
        order = routers[:pos] + (core,) + routers[pos:]
        return sum((1.5 if i % fastest else 1.0) *
                   (ctx.hops(a, b) + 4 * ctx.d2d_hops(a, b))
                   for i, (a, b) in enumerate(zip(order, order[1:]), 1))
    if not use_link_model(ctx):
        return min(candidates, key=locality)
    model = placement_model(ctx)
    return min(candidates, key=lambda pos: (
        transfer_cost(ctx, model, donor, receiver, core, pos), locality(pos)))
    # EDIT CODE ABOVE [2-4]


# =============================================================================================
# OP3  Tensor repartitioning: a DRAM tensor gets one partition more / fewer / other dims
# =============================================================================================
def op3_select_tensor(ctx, candidates, rng):
    """[3-1] DRAM tensor to re-partition (weights are not candidates).
    candidates: tensor node names (str) of ctx.lpsm["tensor_nodes"] that have a valid change."""
    # EDIT CODE BELOW [3-1]
    # Sample tensors with weights proportional to the square root of bytes per active DRAM.
    # Skip tensors rejected at this placement while other weighted options remain.
    compute = ctx.lpsm["tensor_nodes"]
    weights = [ctx.tensors[t]["bytes"] / max(1, len(set(compute[t]["router_ids"]))) for t in candidates]
    # A rejected split can otherwise be proposed again for the same tensor.
    rejected = rejected_options(ctx, "3-1")
    fresh = [0 if t in rejected else w for t, w in zip(candidates, weights)]
    weights = fresh if any(fresh) else weights
    return rng.choices(candidates, weights=[math.sqrt(w) for w in weights], k=1)[0]
    # EDIT CODE ABOVE [3-1]


def op3_select_action(ctx, tensor, candidates, rng):
    """[3-2] "inc" (+1 partition on an unused DRAM), "dec" (-1 partition) or "keep" (same count, other dims).
    candidates: the applicable ones of "dec", "inc", "keep"."""
    # EDIT CODE BELOW [3-2]
    # For inc, dec, and keep, compare the best attainable split score for each valid action.
    # The keep action preserves the number of partitions and changes their shape.
    entry = ctx.lpsm["tensor_nodes"][tensor]
    old = entry["partition_dims"]
    count = len(entry["router_ids"])
    caps = ctx.tensors[tensor]["dim_limits"]
    counts = {"inc": count + 1, "dec": count - 1, "keep": count}
    ranked = []
    # If a tensor must be revisited, try another action before repeating a failure.
    failed = rejected_options(ctx, "3-2", (("3-1", tensor),))
    for action in [a for a in candidates if a not in failed] or candidates:
        score = min(tensor_split_score(ctx, tensor, d)
                    for d in factorings(caps, counts[action]) if d != old)
        ranked.append((score, action))
    return min(ranked)[1]
    # EDIT CODE ABOVE [3-2]


def op3_select_dims(ctx, tensor, action, candidates, rng):
    """[3-3] New partition_dims of `tensor` (for "keep": different from the current dims).
    candidates: tuples of int whose product is the new partition count."""
    # EDIT CODE BELOW [3-3]
    # In the first half, rank shapes by tile size and agreement with adjacent layer splits.
    # In the second half, use op3_plan to consider DRAM routing when several shapes are valid.
    if ctx.iteration <= ctx.n_iters // 2:
        return min(candidates, key=lambda d: tensor_split_score(ctx, tensor, d))
    if len(candidates) == 1:
        return candidates[0]
    plan = op3_plan(ctx, tensor, (action,), candidates)
    return plan[3] if plan is not None else rng.choice(candidates)
    # EDIT CODE ABOVE [3-3]


def op3_select_dram_or_partition(ctx, tensor, action, dims, candidates, rng):
    """[3-4] action "inc": the DRAM (router id) that gets the new partition; candidates = DRAMs the tensor does not use.
    action "dec": the partition removed; candidates = indices into the tensor's router_ids.
    (Not called for "keep".)"""
    # EDIT CODE BELOW [3-4]
    # Prefer untried choices for the same tensor, action, and split.
    # For inc, return a DRAM ID. For dec, return the partition index to remove.
    # The keep action skips this step. When a later joint plan changes the split,
    # use its choice if still available.
    prefix = (("3-1", tensor), ("3-2", action), ("3-3", dims))
    seen = rejected_options(ctx, "3-4", prefix)
    candidates = [option for option in candidates if option not in seen] or candidates
    entry = ctx.lpsm["tensor_nodes"][tensor]
    count = len(entry["router_ids"])
    partitions = count + {"inc": 1, "dec": -1}[action]
    dims_options = factorings(ctx.tensors[tensor]["dim_limits"], partitions)
    baseline_dims = min(dims_options, key=lambda d: tensor_split_score(ctx, tensor, d))
    if ctx.iteration <= ctx.n_iters // 2 or dims == baseline_dims:
        model = placement_model(ctx)
        ids = ctx.lpsm["tensor_nodes"][tensor]["router_ids"]
        order_score = dram_order_estimator(ctx, model, tensor, dims)
        if action == "dec":
            return min(candidates, key=lambda i: order_score(ids[:i] + ids[i+1:]))
        # Return the lowest score across all insertion positions for this DRAM.
        # Step [3-5] selects the actual insertion position.
        def insert_score(dram):
            return min(order_score(ids[:i] + (dram,) + ids[i:])
                       for i in range(len(ids) + 1))
        return prefer(ctx, [(insert_score(dram), dram) for dram in candidates], rng)
    plan = op3_plan(ctx, tensor, (action,), (dims,))
    return plan[4] if plan is not None and plan[4] in candidates else rng.choice(candidates)
    # EDIT CODE ABOVE [3-4]


def op3_select_insert_position(ctx, tensor, dram, candidates, rng):
    """[3-5] action "inc" only: where `dram` goes in the tensor's router_ids.
    candidates: indices 0 .. len(router_ids)."""
    # EDIT CODE BELOW [3-5]
    # Choose the tile index that the new DRAM will serve.
    # Reuse the later joint plan's position if it picked this DRAM and the position is valid.
    # Otherwise score the available insertion positions.
    action = "inc"
    entry = ctx.lpsm["tensor_nodes"][tensor]
    count = len(entry["router_ids"])
    partitions = count + {"inc": 1, "dec": -1}[action]
    dims_options = factorings(ctx.tensors[tensor]["dim_limits"], partitions)
    baseline_dims = min(dims_options, key=lambda d: tensor_split_score(ctx, tensor, d))
    dims = baseline_dims
    if ctx.iteration > ctx.n_iters // 2:
        plan = op3_plan(ctx, tensor, (action,))
        if plan is not None and plan[3] != baseline_dims:
            if plan[4] == dram and plan[5] in candidates:
                return plan[5]
            dims = plan[3]
    ids = entry["router_ids"]
    order_score = dram_order_estimator(ctx, placement_model(ctx), tensor, dims)
    return min(candidates, key=lambda i: order_score(ids[:i] + (dram,) + ids[i:]))
    # EDIT CODE ABOVE [3-5]


# =============================================================================================
# OP4  Tensor partition relocation: one partition of a DRAM tensor moves to another DRAM
# =============================================================================================
def op4_select_tensor(ctx, candidates, rng):
    """[4-1] DRAM tensor whose partition moves (weights are not candidates).
    candidates: tensor node names (str)."""
    # EDIT CODE BELOW [4-1]
    # Compare each tensor by its best move across all partitions and destinations.
    # Prefer tensors with an estimated cost reduction when available.
    model = placement_model(ctx)
    scored = []
    for tensor in candidates:
        count = len(ctx.lpsm["tensor_nodes"][tensor]["router_ids"])
        ranked = dram_moves(ctx, model, tensor, range(count), ctx.hw["drams"])
        if ranked:
            scored.append((ranked[0][0], tensor))
    improving = [item for item in scored if item[0] < 0]
    return prefer(ctx, improving or scored, rng) if scored else rng.choice(candidates)
    # EDIT CODE ABOVE [4-1]


def op4_select_partition(ctx, tensor, candidates, rng):
    """[4-2] Partition that moves.
    candidates: indices into ctx.lpsm["tensor_nodes"][tensor]["router_ids"]."""
    # EDIT CODE BELOW [4-2]
    # Compare the selected tensor's partitions using each partition's best destination score.
    model = placement_model(ctx)
    ranked = dram_moves(ctx, model, tensor, candidates, ctx.hw["drams"])
    best_by_part = {}
    for score, (_, part, _) in ranked:
        best_by_part.setdefault(part, score)
    if not best_by_part:
        return rng.choice(candidates)
    options = [(score, part) for part, score in best_by_part.items()]
    return prefer(ctx, [x for x in options if x[0] < 0] or options, rng)
    # EDIT CODE ABOVE [4-2]


def op4_select_dram(ctx, tensor, partition, candidates, rng):
    """[4-3] Destination DRAM (router id) of the partition.
    candidates: every DRAM except the current one; a DRAM that already holds another partition
    of the same tensor is allowed (both partitions then sit on it)."""
    # EDIT CODE BELOW [4-3]
    # Rank destination DRAMs by the selected partition's estimated move cost.
    # If no score is available, randomly choose among destinations without a low-probability
    # rejection at this placement, or among all candidates if none remain.
    model = placement_model(ctx)
    ranked = dram_moves(ctx, model, tensor, [partition], candidates)
    if ranked:
        # Preserve the improvement filter through the final DRAM choice.
        options = [(score, dram) for score, (_, _, dram) in ranked]
        return prefer(ctx, [x for x in options if x[0] < 0] or options, rng)
    rejected = op4_rejected_moves(ctx)
    untried = [dram for dram in candidates if (tensor, partition, dram) not in rejected]
    return rng.choice(untried or candidates)
    # EDIT CODE ABOVE [4-3]
