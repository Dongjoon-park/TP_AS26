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


def route_resources(routes, source, destinations):
    """Count a multicast link once, including when paths share a prefix."""
    edges = set()
    for dest in destinations:
        edges.update(routes(source, dest))
    return edges


def clock_ns(ctx, key, default):
    value = ctx.hw["timing"].get(key, default)
    if isinstance(value, (float, int)):
        return value
    return float(value.removesuffix("ns"))


def wire_flits(ctx, payload):
    body = math.ceil(payload / 32)
    return body + math.ceil(body / ctx.hw["network"].get("num_body_flit", 16))


def placement_model(ctx):
    """Cache used XY paths locally and price each directed mesh edge once."""
    paths = {}

    def routes(a, b):
        key = (a, b)
        if key not in paths:
            paths[key] = xy_links(ctx, a, b)
        return paths[key]

    clocks = {}
    energy = {}
    noc = clock_ns(ctx, "noc_clk_period", 1)
    nop = clock_ns(ctx, "nop_clk_period", 2)
    dram = clock_ns(ctx, "dram_clk_period", 3)
    width, height = ctx.hw["grid_x"], ctx.hw["grid_y"]
    measured = ctx.current.get("energy_breakdown", {})
    def link_pj(kind, fallback):
        hops = measured.get(kind + "_hops", 0)
        cost = measured.get(kind + "_pj")
        return round(cost / hops, 8) if hops and cost is not None else fallback
    noc_pj, nop_pj = link_pj("noc", 102.4), link_pj("nop", 614.4)
    drams = set(ctx.hw["drams"])
    xcuts = {sum(ctx.hw["chiplet_cut_x"][:i]) for i in range(1, len(ctx.hw["chiplet_cut_x"]))}
    ycuts = {sum(ctx.hw["chiplet_cut_y"][:i]) for i in range(1, len(ctx.hw["chiplet_cut_y"]))}
    for a in range(width * height):
        for direction in (0, 1):
            edge = (a, a, direction)
            clocks[edge] = dram if a in drams else noc
            energy[edge] = 0
        y, x = divmod(a, width)
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < width and 0 <= ny < height:
                b = ny * width + nx
                crossed = (x != nx and max(x, nx) in xcuts) or (y != ny and max(y, ny) in ycuts)
                edge = (a, b, 0)
                clocks[edge] = nop if crossed else noc
                energy[edge] = nop_pj if crossed else noc_pj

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


def use_link_model(ctx):
    """Use fractional traffic estimates for flows averaging at least 16 packets."""
    flows = ctx.logs.get("flowID.csv", ())
    packet_bytes = 32 * ctx.hw["network"].get("num_body_flit", 16)
    return bool(flows) and sum(f["amount"] for f in flows) >= len(flows) * 16 * packet_bytes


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


def transfer_cost(ctx, model, donor, receiver, core, pos, route_cache=None):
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
        sources = tuple(shares.get(src, ((src, 1.0),)))
        destinations = tuple(tuple(shares.get(dest, ((dest, 1.0),))) for dest in dests)
        key = (index, sources, destinations)
        contributions = route_cache.get(key) if route_cache is not None else None
        if contributions is None:
            contributions = op2_route_contributions(routes, flits, sources, destinations)
            if route_cache is not None and len(route_cache) < 4096:
                route_cache[key] = contributions
        for edge, amount in contributions:
            delta[edge] += amount
    return link_cost(ctx, model, delta)


def op2_route_contributions(routes, flits, sources, destinations):
    contributions = []
    for start, fraction in sources:
        # A multicast packet traverses a shared link at most once.
        unused = {}
        for options in destinations:
            probability = Counter()
            for end, weight in options:
                if start != end:
                    for edge in routes(start, end):
                        probability[edge] += weight
            for edge, prob in probability.items():
                unused[edge] = unused.get(edge, 1.0) * (1.0 - prob)
        for edge, miss in unused.items():
            contributions.append((edge, flits * fraction * (1.0 - miss)))
    return contributions


def link_cost(ctx, model, difference):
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
    t_change = 0.15 * delay_change / max(ctx.current["latency_ns"], 1)
    if ctx.objective == "latency":
        return t_change
    if ctx.objective == "energy":
        return e_change
    return (1 + e_change) * (1 + t_change) - 1


def prefer(ctx, ranked, rng):
    """Explore close analytical choices and avoid repeating rejected moves."""
    ranked = sorted(ranked, key=lambda pair: pair[0])
    bound = ranked[0][0] + max(0.0015, ctx.temperature * 0.16)
    # As SA cools, narrow the near-tie band for all step scores.
    if ctx.iteration > ctx.n_iters // 2:
        bound = ranked[0][0] + ctx.temperature * 0.16
    shortlist = [choice for score, choice in ranked[:5] if score <= bound]
    return rng.choice(shortlist)


def core_swap_score(ctx, model, a, b):
    _, _, _, flows, by_core, _, _, _ = model
    moved = []
    remap = {a: b, b: a}
    for i in by_core.get(a, set()) | by_core.get(b, set()):
        source, dests, _, _, _ = flows[i]
        moved.append((i, remap.get(source, source), tuple(remap.get(d, d) for d in dests)))
    return placement_delta(ctx, model, moved)


def axis_tiles(size, parts, alignment):
    quotient, extra = divmod(size // alignment, parts)
    limits = []
    left = 0
    for i in range(parts):
        right = size if i == parts - 1 else left + alignment * (quotient + (i < extra))
        limits.append((left, right))
        left = right
    return limits


def tensor_tiles(info, dims):
    tiles = [()]
    for size, label, parts in zip(info["shape"], info["labels"], dims):
        rule = info["constraints"].get(label, "")
        align = int(rule.split(":")[1]) if rule.startswith("aligned:") else 1
        limits = axis_tiles(size, parts, align)
        tiles = [tile + (interval,) for tile in tiles for interval in limits]
    return tiles


def flow_box(row, shape):
    bounds = []
    for axis, size in enumerate(shape):
        cell = row.get("dim" + str(axis))
        bounds.append(tuple(map(int, str(cell).split("-"))) if cell else (0, size))
    return tuple(bounds)


def box_overlap(a, b):
    return math.prod(max(0, min(hi, other_hi) - max(lo, other_lo))
                     for (lo, hi), (other_lo, other_hi) in zip(a, b))


def tensor_flow_ids(ctx, model, tensor):
    name = ctx.tensors[tensor]["tensor"]
    return [i for i, flow in enumerate(model[3]) if flow[4]["tensor"] == name]


def rejected_options(ctx, step, prefix=()):
    """Return choices rejected with this prefix in the current placement."""
    seen = set()
    for row in reversed(ctx.history):
        if row["accepted"]:
            break
        choices = row["choices"]
        if step in choices and all(choices.get(k) == v for k, v in prefix):
            seen.add(choices[step])
    return seen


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
    return calc + (local_bytes + math.prod(axes) + replicated / math.prod(dims)) / 32


def layer_transfer_score(ctx, donor, receiver, dims_donor, dims_receiver):
    total = 0.0
    peak = 0.0
    for layer, entry in ctx.lpsm["compute_nodes"].items():
        dims = dims_donor if layer == donor else dims_receiver if layer == receiver else entry["partition_dims"]
        service = layer_profile(ctx, layer, dims)
        total += service
        peak = max(peak, service)
    return peak + 0.12 * total


def factorings(caps, count):
    if len(caps) == 1:
        return [(count,)] if count <= caps[0] else []
    return [(k,) + tail for k in range(1, min(count, caps[0]) + 1) if count % k == 0
            for tail in factorings(caps[1:], count // k)]


def tensor_split_score(ctx, tensor, dims):
    info = ctx.tensors[tensor]
    tile_largest = 1
    for size, label, parts in zip(info["shape"], info["labels"], dims):
        rule = info["constraints"].get(label, "")
        align = int(rule.split(":")[1]) if rule.startswith("aligned:") else 1
        tile_largest *= max(hi - lo for lo, hi in axis_tiles(size, parts, align))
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


def op3_observations(ctx, model, tensor):
    """Reconstruct measured reads and writes only when their old DRAM ownership matches."""
    _, clocks, energy, flows, _, pressure, _, _ = model
    info = ctx.tensors[tensor]
    entry = ctx.lpsm["tensor_nodes"][tensor]
    old_tiles = defaultdict(list)
    for dram, tile in zip(entry["router_ids"], tensor_tiles(info, entry["partition_dims"])):
        old_tiles[dram].append(tile)
    drams = set(ctx.hw["drams"])
    background = pressure.copy()
    records = []
    old_wire = 0.0
    for index in tensor_flow_ids(ctx, model, tensor):
        src, dests, flits, edges, row = flows[index]
        if src in drams and all(d not in drams for d in dests):
            owner, source, targets = src, None, dests
        elif len(dests) == 1 and dests[0] in drams and src not in drams:
            owner, source, targets = dests[0], src, ()
        elif src not in drams and all(d not in drams for d in dests):
            continue
        else:
            return None
        box = flow_box(row, info["shape"])
        if any(lo < 0 or hi <= lo or hi > limit for (lo, hi), limit in zip(box, info["shape"])):
            return None
        volume = math.prod(hi - lo for lo, hi in box)
        if row["amount"] <= 0 or sum(box_overlap(box, tile) for tile in old_tiles[owner]) != volume:
            return None
        records.append((source, targets, box, volume, row["amount"]))
        for edge in edges:
            background[edge] -= flits * clocks[edge]
            old_wire += flits * energy[edge]
    return (records, background, old_wire) if records else None


def op3_order_scores(ctx, model, observation, tensor, dims, orders):
    """Rank full DRAM orders. A convex bound skips orders that cannot win the proxy."""
    routes, clocks, energy, _, _, _, peak, current4 = model
    records, background, old_wire = observation
    unit = max(peak, 1)
    latency = max(ctx.current["latency_ns"], 1)
    total_pj = max(ctx.current["energy_mj"] * 1e9, 1)
    base = {edge: max(0, value) / unit for edge, value in background.items()}
    background4 = sum(value ** 4 for value in base.values())
    tiles = tensor_tiles(ctx.tensors[tensor], dims)
    fragments = [Counter() for tile in tiles]
    for source, targets, box, volume, amount in records:
        for index, tile in enumerate(tiles):
            overlap = box_overlap(box, tile)
            if overlap:
                payload = (amount * overlap + volume - 1) // volume
                fragments[index][(source, targets)] += wire_flits(ctx, payload)

    def objective(extra4, wire):
        energy_ratio = max(0, 1 + (wire - old_wire) / total_pj)
        if ctx.objective == "energy":
            return energy_ratio
        service_change = unit * ((background4 + extra4) ** 0.25 - current4 ** 0.25)
        # Aggregate link service explains only part of the critical-path latency.
        latency_ratio = max(0, 1 + 0.15 * service_change / latency)
        return latency_ratio if ctx.objective == "latency" else latency_ratio * energy_ratio

    cache = {}
    def tile_load(index, dram):
        key = (index, dram)
        if key not in cache:
            load = Counter()
            wire = 0.0
            for (source, targets), flits in fragments[index].items():
                edges = (route_resources(routes, dram, targets) if source is None
                         else routes(source, dram))
                for edge in edges:
                    load[edge] += flits * clocks[edge] / unit
                    wire += flits * energy[edge]
            standalone = sum((base[e] + v) ** 4 - base[e] ** 4 for e, v in load.items())
            cache[key] = (load, standalone, wire)
        return cache[key]

    bounded = []
    for order, target, pos in orders:
        lower4, wire = 0.0, 0.0
        for index, dram in enumerate(order):
            _, extra, cost = tile_load(index, dram)
            lower4 += extra
            wire += cost
        bounded.append((objective(lower4, wire), target, pos, wire, order))
    best = None
    for lower, target, pos, wire, order in sorted(bounded):
        if best is not None and lower > best[0] + 1e-12:
            break
        total = Counter()
        for index, dram in enumerate(order):
            total.update(tile_load(index, dram)[0])
        extra4 = sum((base[e] + v) ** 4 - base[e] ** 4 for e, v in total.items())
        choice = (objective(extra4, wire), target, pos)
        if best is None or choice < best:
            best = choice
    return best


def op3_rejected(ctx, tensor):
    moves = set()
    for row in reversed(ctx.history):
        if row["accepted"]:
            break
        c = row["choices"]
        if c.get("3-1") == tensor and row["accept_prob"] <= 0.05:
            moves.add((c["3-2"], tuple(c["3-3"]), c.get("3-4", 0), c.get("3-5", 0)))
    return moves


def op3_plan(ctx, tensor, actions, allowed_dims=None, targets=None, positions=None):
    """Choose one coherent count, shape and DRAM order across the four callbacks."""
    entry = ctx.lpsm["tensor_nodes"][tensor]
    ids, old = entry["router_ids"], entry["partition_dims"]
    info = ctx.tensors[tensor]
    k = len(ids)
    free = tuple(sorted(set(ctx.hw["drams"]) - set(ids)))
    model = placement_model(ctx)
    observation = op3_observations(ctx, model, tensor)
    rejected = op3_rejected(ctx, tensor)
    plans = []
    for action in actions:
        count = k + {"inc": 1, "dec": -1, "keep": 0}[action]
        if count < 1 or (action == "inc" and not free):
            continue
        dims_list = allowed_dims if allowed_dims is not None else factorings(info["dim_limits"], count)
        shapes = sorted((tensor_split_score(ctx, tensor, d), d) for d in dims_list
                        if math.prod(d) == count and d != old)
        if action == "inc":
            orders = [(ids[:p] + (dram,) + ids[p:], dram, p)
                      for dram in (free if targets is None else targets)
                      for p in (range(k + 1) if positions is None else positions)]
        elif action == "dec":
            orders = [(ids[:p] + ids[p+1:], p, 0) for p in (range(k) if targets is None else targets)]
        else:
            orders = [(ids, 0, 0)]
        for split, dims in shapes[:3]:
            fresh = [o for o in orders if (action, dims, o[1], o[2]) not in rejected]
            usable = fresh or orders
            if observation is None:
                pressure = model[5]
                def port_load(order):
                    return sum(pressure.get((r, r, 0), 0) + pressure.get((r, r, 1), 0) for r in order[0])
                _, target, pos = min(usable, key=lambda o: (port_load(o), o[1], o[2]))
                score = split
            else:
                network, target, pos = op3_order_scores(ctx, model, observation, tensor, dims, usable)
                score = network + 0.05 * split
            plans.append((not bool(fresh), score, split, action, dims, target, pos))
    priority = min(c[0] for c in plans)
    pool = [c for c in plans if c[0] == priority]
    best = min(pool)
    geometric = min(pool, key=lambda c: (c[2], c[3], c[4]))
    incumbent = min(c for c in pool if c[3] == geometric[3])
    if best[3] != incumbent[3] and incumbent[1] - best[1] <= max(0.002, ctx.temperature):
        best = incumbent
    return best[3:]


# EDIT CODE ABOVE [helpers]


# =============================================================================================
# OP0  Layer repartitioning: one layer keeps its cores and gets another partition_dims
# =============================================================================================
def op0_select_layer(ctx, candidates, rng):
    """[0-1] Layer to re-partition.
    candidates: layer names (str) that have another valid partition_dims for their core count."""
    # EDIT CODE BELOW [0-1]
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
    model = placement_model(ctx)
    rejected = rejected_options(ctx, "1-1")
    pool = [pair for pair in candidates if pair not in rejected] or candidates
    if len(pool) > 850:
        pool = rng.sample(pool, 850)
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
    seen = rejected_options(ctx, "2-2", (("2-1", (donor, receiver)),))
    pool = [core for core in candidates if core not in seen] or candidates
    if not use_link_model(ctx):
        return local_transfer_core(ctx, receiver, pool)
    model = placement_model(ctx)
    route_cache = {}
    size = len(ctx.lpsm["compute_nodes"][receiver]["router_ids"])
    return min(pool, key=lambda core: min(
        transfer_cost(ctx, model, donor, receiver, core, pos, route_cache) for pos in range(size + 1)))
    # EDIT CODE ABOVE [2-2]


def op2_select_dims(ctx, donor, receiver, core, candidates, rng):
    """[2-3] New partition_dims of the donor (one core fewer) and of the receiver (one core more),
    as the pair (donor_dims, receiver_dims).
    candidates: every combination of the two; each dims is a tuple of int whose product is the
    new core count of that layer."""
    # EDIT CODE BELOW [2-3]
    choices = [(layer_transfer_score(ctx, donor, receiver, a, b) / ctx.current["latency_ns"], (a, b))
               for a, b in candidates]
    return prefer(ctx, choices, rng)
    # EDIT CODE ABOVE [2-3]


def op2_select_insert_position(ctx, donor, receiver, core, receiver_dims, candidates, rng):
    """[2-4] Where the moved `core` (router id) goes in the receiver's router_ids. Partition i of
    the receiver (row-major over `receiver_dims`, last dim fastest) runs on router_ids[i].
    candidates: indices 0 .. len(router_ids of receiver) (later ones shift down)."""
    # EDIT CODE BELOW [2-4]
    routers = ctx.lpsm["compute_nodes"][receiver]["router_ids"]
    fastest = receiver_dims[-1]
    def locality(pos):
        order = routers[:pos] + (core,) + routers[pos:]
        return sum((1.5 if i % fastest else 1.0) *
                   (ctx.hops(a, b) + 4 * ctx.d2d_hops(a, b))
                   for i, (a, b) in enumerate(zip(order, order[1:]), 1))
    if not use_link_model(ctx):
        return min(candidates, key=locality)
    model = placement_model(ctx)
    route_cache = {}
    return min(candidates, key=lambda pos: (
        transfer_cost(ctx, model, donor, receiver, core, pos, route_cache), locality(pos)))
    # EDIT CODE ABOVE [2-4]


# =============================================================================================
# OP3  Tensor repartitioning: a DRAM tensor gets one partition more / fewer / other dims
# =============================================================================================
def op3_select_tensor(ctx, candidates, rng):
    """[3-1] DRAM tensor to re-partition (weights are not candidates).
    candidates: tensor node names (str) of ctx.lpsm["tensor_nodes"] that have a valid change."""
    # EDIT CODE BELOW [3-1]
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
    if len(candidates) == 1:
        return candidates[0]
    return op3_plan(ctx, tensor, candidates)[0]
    # EDIT CODE ABOVE [3-2]


def op3_select_dims(ctx, tensor, action, candidates, rng):
    """[3-3] New partition_dims of `tensor` (for "keep": different from the current dims).
    candidates: tuples of int whose product is the new partition count."""
    # EDIT CODE BELOW [3-3]
    if len(candidates) == 1:
        return candidates[0]
    return op3_plan(ctx, tensor, (action,), allowed_dims=candidates)[1]
    # EDIT CODE ABOVE [3-3]


def op3_select_dram_or_partition(ctx, tensor, action, dims, candidates, rng):
    """[3-4] action "inc": the DRAM (router id) that gets the new partition; candidates = DRAMs the tensor does not use.
    action "dec": the partition removed; candidates = indices into the tensor's router_ids.
    (Not called for "keep".)"""
    # EDIT CODE BELOW [3-4]
    if len(candidates) == 1:
        return candidates[0]
    return op3_plan(ctx, tensor, (action,), allowed_dims=(dims,), targets=candidates)[2]
    # EDIT CODE ABOVE [3-4]


def op3_select_insert_position(ctx, tensor, dram, candidates, rng):
    """[3-5] action "inc" only: where `dram` goes in the tensor's router_ids.
    candidates: indices 0 .. len(router_ids)."""
    # EDIT CODE BELOW [3-5]
    if len(candidates) == 1:
        return candidates[0]
    return op3_plan(ctx, tensor, ("inc",), targets=(dram,), positions=candidates)[3]
    # EDIT CODE ABOVE [3-5]


# =============================================================================================
# OP4  Tensor partition relocation: one partition of a DRAM tensor moves to another DRAM
# =============================================================================================
def op4_select_tensor(ctx, candidates, rng):
    """[4-1] DRAM tensor whose partition moves (weights are not candidates).
    candidates: tensor node names (str)."""
    # EDIT CODE BELOW [4-1]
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
    model = placement_model(ctx)
    ranked = dram_moves(ctx, model, tensor, candidates, ctx.hw["drams"])
    best_by_part = {}
    for score, (_, part, _) in ranked:
        best_by_part.setdefault(part, score)
    return prefer(ctx, [(score, part) for part, score in best_by_part.items()], rng) if best_by_part else rng.choice(candidates)
    # EDIT CODE ABOVE [4-2]


def op4_select_dram(ctx, tensor, partition, candidates, rng):
    """[4-3] Destination DRAM (router id) of the partition.
    candidates: every DRAM except the current one; a DRAM that already holds another partition
    of the same tensor is allowed (both partitions then sit on it)."""
    # EDIT CODE BELOW [4-3]
    model = placement_model(ctx)
    ranked = dram_moves(ctx, model, tensor, [partition], candidates)
    if ranked:
        return prefer(ctx, [(score, dram) for score, (_, _, dram) in ranked], rng)
    rejected = op4_rejected_moves(ctx)
    untried = [dram for dram in candidates if (tensor, partition, dram) not in rejected]
    return rng.choice(untried or candidates)
    # EDIT CODE ABOVE [4-3]
