"""Partition visualization for Stage 4 simulation.

Reads layer_group_*.json and LP-SM.json to visualize how each tensor_node
and compute_node is partitioned across PEs.

Uses the same partition-range algorithm as stage4_partition_info_generator.py
to compute exact (integer) chunk sizes per partition.

Box dimensions and cell sizes reflect actual value proportions.
Small dimensions (e.g. head=8) are clamped to a minimum visual size.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import Patch
import numpy as np

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label

logger = logging.getLogger(__name__)


# ── Data helpers ──────────────────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)


def build_send_tile_map(pass_info_path):
    """Load pass_info.json and return a nested dict for send-tile overlays.

    Returns:
        Dict[str, Dict[int, List[List[Tuple[int,int,int]]]]]
        tensor_name -> router_id -> list of tiles
        Each tile is a list of (dim_idx, start, end) tuples (one per tensor dim).
        An empty dict is returned when pass_info is absent or malformed.
    """
    if pass_info_path is None or not Path(pass_info_path).exists():
        return {}
    try:
        data = load_json(pass_info_path)
    except Exception:
        return {}

    result = {}
    # pass_info.json can be keyed by layer_group name or directly be a dict
    # with a 'traffic' list; handle both formats.
    all_traffic = []
    if isinstance(data, dict):
        for val in data.values():
            if isinstance(val, dict):
                all_traffic.extend(val.get('traffic', []))
            elif isinstance(val, list):
                all_traffic.extend(val)
    elif isinstance(data, list):
        all_traffic = data

    for flow in all_traffic:
        if not isinstance(flow, dict):
            continue
        tensor_id = flow.get('tensor_id')
        src = flow.get('src')
        tile_raw = flow.get('tile', [])
        if tensor_id is None or src is None:
            continue
        try:
            src_int = int(src)
        except (TypeError, ValueError):
            continue
        tile = []
        for entry in tile_raw:
            if isinstance(entry, dict):
                tile.append((int(entry['dim']), int(entry['start']), int(entry['end'])))
        if not tile:
            continue
        result.setdefault(tensor_id, {}).setdefault(src_int, []).append(tile)
    return result


def parse_einsum_output_dims(einsum_eq: str) -> List[str]:
    return list(einsum_eq.split('->')[1])


def get_node_shape(node_name: str, layer_group: dict) -> Optional[List[int]]:
    node = layer_group['nodes'][node_name]
    edges = layer_group['edges']
    registry = layer_group['tensor_registry']['tensors']

    if node['output_edges']:
        edge = edges[node['output_edges'][0]]
        tensor = registry.get(edge['tensor_ref'])
        if tensor:
            return tensor['shape']
    if node['input_edges']:
        edge = edges[node['input_edges'][0]]
        tensor = registry.get(edge['tensor_ref'])
        if tensor:
            return tensor['shape']
    return None


def get_output_tensor_name(node_name: str, layer_group: dict) -> Optional[str]:
    """Return the tensor_ref of the first output edge for a node."""
    node = layer_group['nodes'].get(node_name, {})
    edges = layer_group.get('edges', {})
    out_edges = node.get('output_edges', [])
    if out_edges:
        edge = edges.get(out_edges[0], {})
        return edge.get('tensor_ref')
    return None


# ── Partition chunk computation (ported from stage4_partition_info_generator.py)

def _get_partition_range(total_size, num_partitions, partition_idx, align=1):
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


def get_alignment(dim_idx, out_dims, constraints):
    if dim_idx < len(out_dims):
        char = out_dims[dim_idx]
        constraint = constraints.get(char, '')
        if isinstance(constraint, str) and constraint.startswith('aligned:'):
            try:
                return int(constraint.split(':')[1])
            except (IndexError, ValueError):
                pass
    return 1


def compute_dim_chunks(total_size, num_parts, align=1):
    return [
        _get_partition_range(total_size, num_parts, i, align)[1]
        - _get_partition_range(total_size, num_parts, i, align)[0]
        for i in range(num_parts)
    ]


def fmt_chunks(sizes):
    if not sizes:
        return ''
    groups = []
    current = sizes[0]
    count = 1
    for s in sizes[1:]:
        if s == current:
            count += 1
        else:
            groups.append((current, count))
            current = s
            count = 1
    groups.append((current, count))
    parts = []
    for size, cnt in groups:
        if cnt == 1:
            parts.append(str(size))
        else:
            parts.append(f'{size}\u00d7{cnt}')
    return ', '.join(parts)


# ── Proportional sizing helpers ───────────────────────────────────────────

def proportional_sizes(chunks, total_visual, min_frac=0.25):
    n = len(chunks)
    if n <= 1:
        return [0.0], [total_visual]
    max_c = max(chunks) if chunks else 1
    if max_c == 0:
        w = total_visual / n
        return [i * w for i in range(n)], [w] * n
    effective = [max(c / max_c, min_frac) for c in chunks]
    s = sum(effective)
    widths = [e / s * total_visual for e in effective]
    positions = []
    pos = 0.0
    for w in widths:
        positions.append(pos)
        pos += w
    return positions, widths


def compute_visual_dims(shape, base=4.2, base_depth=2.0, min_frac=0.2):
    max_s = max(shape) if shape else 1

    def _scaled(s, b):
        return max(math.sqrt(s / max_s), min_frac) * b

    if len(shape) == 2:
        return _scaled(shape[1], base), _scaled(shape[0], base)
    elif len(shape) == 3:
        return (_scaled(shape[2], base),
                _scaled(shape[1], base),
                _scaled(shape[0], base_depth))
    return tuple(_scaled(s, base) for s in shape)


# ── Color assignment (consistent with layer_mapping.py) ──────────────────────

def build_node_color_maps(lp_sm_data):
    """Build per-node color maps matching LayerMappingPlotter's assignment.

    Compute nodes use tab20 colormap, tensor nodes use Pastel1.
    Names are collected globally and sorted so the same node always
    gets the same color regardless of which group it appears in.
    """
    # Collect from both 'partitions' (dict) and 'groups' (list) formats
    partitions = lp_sm_data.get('partitions', {})
    groups = lp_sm_data.get('groups', [])
    all_parts = list(partitions.values()) if partitions else groups

    # Compute nodes → tab20
    compute_names = []
    for part in all_parts:
        cn = part.get('compute_nodes') or {}
        if isinstance(cn, dict):
            compute_names.extend(cn.keys())
    unique_compute = sorted(set(compute_names))
    cmap_compute = matplotlib.colormaps['tab20']
    compute_colors = {
        name: mcolors.to_hex(cmap_compute(idx % cmap_compute.N))
        for idx, name in enumerate(unique_compute)
    }

    # Tensor nodes → Pastel1 (same logic as LayerMappingPlotter._build_tensor_color_map)
    tensor_names = set()
    for part in all_parts:
        tn = part.get('tensor_nodes') or {}
        if not isinstance(tn, dict):
            continue
        for name, info in tn.items():
            if not isinstance(info, dict):
                continue
            if 'weight' in name:
                continue
            tensor_names.add(name)
            if info.get('is_reference'):
                source_tensor = str(info.get('source_tensor', name))
                tensor_names.add(source_tensor)
    cmap_tensor = matplotlib.colormaps['Pastel1']
    tensor_colors = {
        name: mcolors.to_hex(cmap_tensor(idx % cmap_tensor.N))
        for idx, name in enumerate(sorted(tensor_names))
    }

    return compute_colors, tensor_colors


def _derive_3d_face_colors(base_hex):
    """Derive (front, top, right) face colors by darkening the base."""
    r, g, b = mcolors.to_rgb(base_hex)
    top = mcolors.to_hex((r * 0.85, g * 0.85, b * 0.85))
    right = mcolors.to_hex((r * 0.75, g * 0.75, b * 0.75))
    return base_hex, top, right


# ── 2D Drawing ──────────────────────────────────────────────────────────────

def draw_2d(ax, name, shape, parts, labels, node_type, einsum, router_ids, constraints,
            face_color=None, send_tiles=None, batch_dim_removed=False,
            is_reference=False):
    rows, cols = parts
    W, H = compute_visual_dims(shape)

    face = face_color or ('#FFAAAA' if node_type == 'compute' else '#AACCFF')
    cell_hatch = '///' if is_reference else None

    align_0 = get_alignment(0, labels, constraints)
    align_1 = get_alignment(1, labels, constraints)
    row_chunks = compute_dim_chunks(shape[0], rows, align_0)
    col_chunks = compute_dim_chunks(shape[1], cols, align_1)

    col_x, col_w = proportional_sizes(col_chunks, W)
    row_pos, row_h = proportional_sizes(row_chunks, H)
    row_y = [H - row_pos[r] - row_h[r] for r in range(rows)]

    total = rows * cols
    rid_font = max(5, min(10, 70 / max(rows, cols, 1)))

    for r in range(rows):
        for c in range(cols):
            x = col_x[c]
            y = row_y[r]
            cw = col_w[c]
            ch = row_h[r]
            ax.add_patch(patches.Rectangle(
                (x, y), cw, ch,
                facecolor=face, edgecolor='#888', linewidth=0.6, alpha=0.85,
                hatch=cell_hatch))
            idx = r * cols + c
            if idx < len(router_ids):
                rid = router_ids[idx]
                ax.text(x + cw / 2, y + ch / 2, str(rid),
                        ha='center', va='center', fontsize=rid_font,
                        fontweight='bold', color='#333')

    border_color = '#cc5500' if is_reference else 'black'
    ax.add_patch(patches.Rectangle(
        (0, 0), W, H, linewidth=2.5 if is_reference else 2,
        edgecolor=border_color, facecolor='none',
        linestyle='--' if is_reference else '-'))

    chunk_font = min(11, max(8, rid_font - 0.5))
    for r in range(rows):
        y_mid = row_y[r] + row_h[r] / 2
        ax.text(W + 0.12, y_mid, str(row_chunks[r]),
                ha='left', va='center', fontsize=chunk_font, color='#555')

    for c in range(cols):
        x_mid = col_x[c] + col_w[c] / 2
        rot = 90 if cols > 8 else 0
        ax.text(x_mid, H + 0.12, str(col_chunks[c]),
                ha='center' if rot == 0 else 'left', va='bottom',
                fontsize=chunk_font, color='#555', rotation=rot)

    row_info = fmt_chunks(row_chunks)
    col_info = fmt_chunks(col_chunks)

    ax.annotate('', xy=(W, -0.18), xytext=(0, -0.18),
                arrowprops=dict(arrowstyle='<->', color='#444', lw=1.0))
    ax.text(W / 2, -0.40,
            f'{labels[1]}={shape[1]}  (\u00f7{cols} \u2192 {col_info})',
            ha='center', va='top', fontsize=12, color='#333')

    ax.annotate('', xy=(-0.18, H), xytext=(-0.18, 0),
                arrowprops=dict(arrowstyle='<->', color='#444', lw=1.0))
    ax.text(-0.40, H / 2,
            f'{labels[0]}={shape[0]}  (\u00f7{rows} \u2192 {row_info})',
            ha='right', va='center', fontsize=12, rotation=90, color='#333')

    tag = 'Compute' if node_type == 'compute' else 'Tensor'
    title_y = H + 0.9
    ax.text(W / 2, title_y,
            f'{name}  [{tag}]\n{einsum}   |   2D   |   {total} partitions',
            ha='center', va='bottom', fontsize=13, fontweight='bold', color='#222')

    ax.set_xlim(-2.2, W + 1.0)
    ax.set_ylim(-1.0, H + 2.0)
    ax.set_aspect('equal')
    ax.axis('off')


# ── 3D Drawing (isometric) ─────────────────────────────────────────────────

def draw_3d(ax, name, shape, parts, labels, node_type, einsum, router_ids, constraints,
            face_color=None, send_tiles=None, batch_dim_removed=False,
            is_reference=False):
    cell_hatch = '///' if is_reference else None
    d0, d1, d2 = parts
    s0, s1, s2 = shape

    W, H, D = compute_visual_dims(shape)

    angle = 30
    rad = np.radians(angle)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    dx_total = D * cos_a
    dy_total = D * sin_a

    if face_color:
        cf, ct, cr = _derive_3d_face_colors(face_color)
    else:
        palette = {
            'compute': ('#FFAAAA', '#FF8888', '#DD9999'),
            'tensor':  ('#AACCFF', '#88AADD', '#7799CC'),
        }
        cf, ct, cr = palette[node_type]

    align_0 = get_alignment(0, labels, constraints)
    align_1 = get_alignment(1, labels, constraints)
    align_2 = get_alignment(2, labels, constraints)
    depth_chunks = compute_dim_chunks(s0, d0, align_0)
    row_chunks = compute_dim_chunks(s1, d1, align_1)
    col_chunks = compute_dim_chunks(s2, d2, align_2)

    col_x, col_w = proportional_sizes(col_chunks, W)
    row_pos, row_h = proportional_sizes(row_chunks, H)
    row_y = [H - row_pos[r] - row_h[r] for r in range(d1)]
    dep_pos, dep_w = proportional_sizes(depth_chunks, D)

    dep_cum_dx = [p * cos_a for p in dep_pos]
    dep_cum_dy = [p * sin_a for p in dep_pos]
    dep_dx = [w * cos_a for w in dep_w]
    dep_dy = [w * sin_a for w in dep_w]

    max_face = max(d1, d2, 1)
    rid_font = max(5, min(9, 65 / max_face))
    depth_rid_font = max(4, min(7, 50 / max(d0, 1)))

    # ── Front face  (d1 x d2 at d0=0) ──
    for r in range(d1):
        for c in range(d2):
            x = col_x[c]
            y = row_y[r]
            cw = col_w[c]
            ch = row_h[r]
            verts = [(x, y), (x + cw, y),
                     (x + cw, y + ch), (x, y + ch)]
            ax.add_patch(patches.Polygon(
                verts, facecolor=cf, edgecolor='#999', linewidth=0.4, alpha=0.85,
                hatch=cell_hatch))
            idx_3d = 0 * (d1 * d2) + r * d2 + c
            if idx_3d < len(router_ids):
                rid = router_ids[idx_3d]
                ax.text(x + cw / 2, y + ch / 2, str(rid),
                        ha='center', va='center', fontsize=rid_font,
                        fontweight='bold', color='#333')

    # ── Top face  (d0 x d2) ──
    for dep in range(d0):
        for c in range(d2):
            ox = col_x[c] + dep_cum_dx[dep]
            oy = H + dep_cum_dy[dep]
            cw = col_w[c]
            ddx = dep_dx[dep]
            ddy = dep_dy[dep]
            verts = [(ox, oy), (ox + cw, oy),
                     (ox + cw + ddx, oy + ddy),
                     (ox + ddx, oy + ddy)]
            ax.add_patch(patches.Polygon(
                verts, facecolor=ct, edgecolor='#999', linewidth=0.4, alpha=0.75))
            if dep > 0:
                idx_3d = dep * (d1 * d2) + 0 * d2 + c
                if idx_3d < len(router_ids):
                    rid = router_ids[idx_3d]
                    cx = ox + cw / 2 + ddx / 2
                    cy = oy + ddy / 2
                    ax.text(cx, cy, str(rid),
                            ha='center', va='center', fontsize=depth_rid_font,
                            fontweight='bold', color='#444')

    # ── Right face  (d0 x d1) ──
    for dep in range(d0):
        for r in range(d1):
            ox = W + dep_cum_dx[dep]
            oy = row_y[r] + dep_cum_dy[dep]
            ch = row_h[r]
            ddx = dep_dx[dep]
            ddy = dep_dy[dep]
            verts = [(ox, oy), (ox + ddx, oy + ddy),
                     (ox + ddx, oy + ddy + ch),
                     (ox, oy + ch)]
            ax.add_patch(patches.Polygon(
                verts, facecolor=cr, edgecolor='#999', linewidth=0.4, alpha=0.75))
            if dep > 0 and d1 > 1:
                idx_3d = dep * (d1 * d2) + r * d2 + (d2 - 1)
                if idx_3d < len(router_ids):
                    rid = router_ids[idx_3d]
                    cx = ox + ddx / 2
                    cy = oy + ch / 2 + ddy / 2
                    ax.text(cx, cy, str(rid),
                            ha='center', va='center', fontsize=depth_rid_font,
                            fontweight='bold', color='#444')

    # Outer edges
    edge_color = '#cc5500' if is_reference else 'k'
    edge_style = '--' if is_reference else '-'
    for path in [
        [(0, 0), (W, 0), (W, H), (0, H), (0, 0)],
        [(0, H), (dx_total, H + dy_total),
         (W + dx_total, H + dy_total), (W, H)],
        [(W, 0), (W + dx_total, dy_total),
         (W + dx_total, H + dy_total), (W, H)],
    ]:
        ax.plot([v[0] for v in path], [v[1] for v in path],
                color=edge_color, linestyle=edge_style, linewidth=1.5)

    depth_info = fmt_chunks(depth_chunks)
    row_info = fmt_chunks(row_chunks)
    col_info = fmt_chunks(col_chunks)

    ax.annotate('', xy=(W, -0.55), xytext=(0, -0.55),
                arrowprops=dict(arrowstyle='<->', color='#444', lw=1.0))
    ax.text(W / 2, -0.75,
            f'{labels[2]}={s2}  (\u00f7{d2} \u2192 {col_info})',
            ha='center', va='top', fontsize=12, color='#333')

    ax.annotate('', xy=(-0.55, H), xytext=(-0.55, 0),
                arrowprops=dict(arrowstyle='<->', color='#444', lw=1.0))
    ax.text(-0.75, H / 2,
            f'{labels[1]}={s1}  (\u00f7{d1} \u2192 {row_info})',
            ha='right', va='center', fontsize=12, rotation=90, color='#333')

    ax.text(W + dx_total + 0.30, H / 2 + dy_total / 2,
            f'{labels[0]}={s0}\n(\u00f7{d0} \u2192 {depth_info})',
            ha='left', va='center', fontsize=12, color='#333')

    chunk_font = min(11, max(8, rid_font - 1))
    if d1 > 1:
        for r in range(d1):
            y_mid = row_y[r] + row_h[r] / 2
            ax.text(-0.12, y_mid, str(row_chunks[r]),
                    ha='right', va='center', fontsize=chunk_font, color='#555')
    if d2 > 1:
        for c in range(d2):
            x_mid = col_x[c] + col_w[c] / 2
            rot = 90 if d2 > 8 else 0
            ax.text(x_mid, -0.10, str(col_chunks[c]),
                    ha='center' if rot == 0 else 'left', va='top',
                    fontsize=chunk_font, color='#555', rotation=rot)

    total = d0 * d1 * d2
    tag = 'Compute' if node_type == 'compute' else 'Tensor'
    title_y = H + dy_total + 0.9
    ax.text((W + dx_total) / 2, title_y,
            f'{name}  [{tag}]\n{einsum}   |   3D   |   {total} partitions',
            ha='center', va='bottom', fontsize=13, fontweight='bold', color='#222')

    ax.set_xlim(-2.8, W + dx_total + 2.5)
    ax.set_ylim(-1.4, H + dy_total + 2.0)
    ax.set_aspect('equal')
    ax.axis('off')


# ── Reference (cross-layer-group) tensor derivation ──────────────────────────

def _candidate_tensor_refs(tensor_name, lg):
    """Tensor refs that may identify ``tensor_name`` on a consumer's input edge.

    A reference node may be referred to either by its own name or by the
    output tensor it produces (e.g. node ``x`` produces tensor ``x_output``).
    """
    candidates = {tensor_name}
    node = lg.get('nodes', {}).get(tensor_name)
    if node:
        out_ref = get_output_tensor_name(tensor_name, lg)
        if out_ref:
            candidates.add(out_ref)
    return candidates


def _reference_total_elems(tensor_name, lg, candidates):
    """Total element count of a reference tensor from the layer-group registry."""
    registry = lg.get('tensor_registry', {}).get('tensors', {})
    for ref in [tensor_name, *candidates]:
        entry = registry.get(ref)
        if entry and entry.get('shape'):
            shape = entry['shape']
            total = 1
            for s in shape:
                total *= int(s)
            return total
    return None


def _source_partition_view(tensor_name, src_gid, lp_sm, layer_groups, t_labels, label_size):
    """Map the producer's ACTUAL storage partition onto the consumer's labels.

    A reference tensor is physically laid out the way its producer (in the
    source layer group) split it — which the consumer's output-partition mapping
    does NOT capture (e.g. a producer that splits the sequence dim that the
    consumer then reduces over). We read the source group's tensor_node
    partition_dims + router_ids and place each *split* source axis onto the
    consumer label of equal size.

    Returns (pdims_aligned_to_t_labels, source_router_ids) or None to fall back.
    """
    if lp_sm is None or src_gid is None:
        return None
    parts = (lp_sm.get('partitions') or {})
    sg = parts.get('layer_group_%s' % src_gid)
    if not isinstance(sg, dict):
        return None
    src_info = (sg.get('tensor_nodes') or {}).get(tensor_name)
    if not isinstance(src_info, dict):
        return None
    src_pdims = src_info.get('partition_dims')
    src_routers = list(src_info.get('router_ids') or [])
    if not src_pdims:
        return None
    # Source shape (sizes per partitioned axis) from the source group registry.
    src_shape = None
    if layer_groups is not None:
        lg_src = layer_groups.get(src_gid)
        if lg_src is None:
            lg_src = layer_groups.get(str(src_gid))
        if lg_src is None:
            try:
                lg_src = layer_groups.get(int(src_gid))
            except (TypeError, ValueError):
                lg_src = None
        if lg_src:
            reg = (lg_src.get('tensor_registry') or {}).get('tensors') or {}
            for cand in (tensor_name, '%s_output' % tensor_name):
                if cand in reg and reg[cand].get('shape'):
                    src_shape = list(reg[cand]['shape'])
                    break
    if src_shape is None or len(src_shape) != len(src_pdims):
        return None
    pdim_by_label = {lab: 1 for lab in t_labels}
    used = set()
    placed = False
    for axis, p in enumerate(src_pdims):
        if p <= 1:
            continue
        size = src_shape[axis]
        match = next((lab for lab in t_labels
                      if lab not in used and label_size.get(lab) == size), None)
        if match is None:
            return None  # can't place this split cleanly → fall back
        pdim_by_label[match] = p
        used.add(match)
        placed = True
    if not placed:
        return None
    return [pdim_by_label[lab] for lab in t_labels], src_routers


def derive_reference_view(tensor_name, lg, group_data, lp_sm=None,
                          layer_groups=None, src_gid=None):
    """Derive how a cross-layer-group reference tensor is read by its consumer.

    The reference tensor T carries no partition info in the LP-SM (it is
    produced in another layer group). To draw it as the consumer in *this*
    layer group sees it, we:

      1. Find the consumer compute node C whose input edge references T and
         read T's einsum label string from C's einsum input terms.
      2. Size each of T's labels: labels shared with C's output use C's output
         sizes; the remaining (contracted) label is sized from T's own total
         element count.
      3. Partition each label with C's partition value for shared labels (and 1
         for contracted labels), aligned to C's *output* label order.
      4. Borrow the first ``product(T partition)`` of C's router_ids.

    Returns:
        (shape, pdims, labels, einsum_str_for_title, router_ids) using T's
        full (batch-included) label order, or ``None`` if the consumer or the
        label sizing cannot be resolved.
    """
    candidates = _candidate_tensor_refs(tensor_name, lg)

    # 1. Locate the consumer compute node C and T's einsum input term.
    consumer = None
    t_labels = None
    for cname in group_data.get('compute_nodes', {}):
        cnode = lg.get('nodes', {}).get(cname)
        if not cnode:
            continue
        in_edges = cnode.get('input_edges', []) or []
        einsum = cnode.get('einsum_equation', '')
        if '->' not in einsum or ',' not in einsum.split('->')[0]:
            in_terms = [einsum.split('->')[0]] if '->' in einsum else []
        else:
            in_terms = einsum.split('->')[0].split(',')
        for idx, ename in enumerate(in_edges):
            edge = lg.get('edges', {}).get(ename, {})
            if edge.get('tensor_ref') in candidates and idx < len(in_terms):
                consumer = cname
                t_labels = list(in_terms[idx])
                break
        if consumer:
            break

    if consumer is None or not t_labels:
        logger.debug('derive_reference_view: no consumer found for %s', tensor_name)
        return None

    cinfo = group_data['compute_nodes'][consumer]
    c_pdims = list(cinfo.get('partition_dims', []))
    c_router_ids = list(cinfo.get('router_ids', []))

    # 2. Output label sizes/partitions of the consumer.
    c_einsum = lg['nodes'][consumer].get('einsum_equation', '')
    c_out_labels = parse_einsum_output_dims(c_einsum)
    c_out_shape = get_node_shape(consumer, lg)
    if c_out_shape is None or len(c_out_shape) != len(c_out_labels):
        logger.debug('derive_reference_view: consumer %s output shape mismatch for %s',
                     consumer, tensor_name)
        return None
    label_size = {lab: int(sz) for lab, sz in zip(c_out_labels, c_out_shape)}
    label_pdim = {}
    for i, lab in enumerate(c_out_labels):
        label_pdim[lab] = c_pdims[i] if i < len(c_pdims) else 1

    # 3. Size T's labels; contracted (non-output) labels come from total elems.
    total_elems = _reference_total_elems(tensor_name, lg, candidates)
    known_product = 1
    unknown_labels = []
    for lab in t_labels:
        if lab in label_size:
            known_product *= label_size[lab]
        else:
            unknown_labels.append(lab)
    if len(unknown_labels) == 1:
        if total_elems is None or known_product == 0 or total_elems % known_product != 0:
            logger.debug('derive_reference_view: cannot size contracted dim for %s',
                         tensor_name)
            return None
        label_size[unknown_labels[0]] = total_elems // known_product
    elif len(unknown_labels) > 1:
        logger.debug('derive_reference_view: %d unresolved labels for %s',
                     len(unknown_labels), tensor_name)
        return None

    shape = [label_size[lab] for lab in t_labels]

    # 4. Partition + router IDs. Prefer the producer's ACTUAL storage partition
    #    (how the tensor was physically split in its source layer group); fall
    #    back to the consumer's output-partition mapping only if that source
    #    layout can't be resolved/placed.
    src_view = _source_partition_view(tensor_name, src_gid, lp_sm, layer_groups,
                                      t_labels, label_size)
    if src_view is not None:
        pdims, router_ids = src_view
    else:
        pdims = [label_pdim.get(lab, 1) for lab in t_labels]
        n_tiles = 1
        for p in pdims:
            n_tiles *= p
        router_ids = c_router_ids[:n_tiles] if c_router_ids else []

    einsum_for_title = f'{"".join(t_labels)}  (ref input to {consumer})'
    return shape, pdims, t_labels, einsum_for_title, router_ids


# ── Node collection ─────────────────────────────────────────────────────────

def collect_nodes(group_data, lg, send_tile_map=None, lp_sm=None, layer_groups=None):
    """Collect drawable nodes from a layer-group partition entry.

    Args:
        group_data: Partition dict for one group (from LP-SM.json).
        lg: Parsed layer_group_*.json for this group.
        send_tile_map: Optional dict from ``build_send_tile_map``.
            tensor_name → router_id → list of tiles.

    Returns:
        List of tuples:
        (name, ntype, shape, pdims, out_dims, einsum,
         router_ids, constraints, node_send_tiles, batch_removed)
    """
    if send_tile_map is None:
        send_tile_map = {}
    items = []
    for section, ntype in [('compute_nodes', 'compute'), ('tensor_nodes', 'tensor')]:
        for nname, ninfo in group_data.get(section, {}).items():
            if ninfo.get('is_reference'):
                # Cross-layer-group reference tensor: produced in another LG,
                # consumed here. Draw it as its consumer reads it (reshaped &
                # partitioned to the consumer), tagged as a reference input.
                src_group = ninfo.get('source_group', '?')
                view = derive_reference_view(nname, lg, group_data, lp_sm=lp_sm,
                                             layer_groups=layer_groups,
                                             src_gid=src_group)
                if view is None:
                    logger.debug('Skipping unresolved reference tensor %s', nname)
                    continue
                shape, pdims, out_dims, einsum, router_ids = view
                display_name = f'{nname}  [ref<-LG{src_group}]'
                constraints = {}
                shape = list(shape)
                batch_removed = bool(out_dims and out_dims[0] == 'b')
                if batch_removed:
                    shape = shape[1:]
                    pdims = pdims[1:]
                    out_dims = out_dims[1:]
                items.append((display_name, ntype, shape, pdims, out_dims,
                              einsum, router_ids, constraints, {}, batch_removed))
                continue
            pdims = list(ninfo['partition_dims'])
            router_ids = list(ninfo.get('router_ids', []))
            if nname not in lg['nodes']:
                continue
            lgn = lg['nodes'][nname]
            einsum = lgn['einsum_equation']
            out_dims = parse_einsum_output_dims(einsum)
            constraints = lgn.get('partition_constraints') or {}
            shape = get_node_shape(nname, lg)
            if shape is None:
                continue
            shape = list(shape)
            batch_removed = bool(out_dims and out_dims[0] == 'b')
            if batch_removed:
                shape = shape[1:]
                pdims = pdims[1:]
                out_dims = out_dims[1:]
            # Per-router send tiles for this node.
            # Compute nodes send their *output* tensor; look it up by output tensor name.
            if ntype == 'compute':
                out_tensor = get_output_tensor_name(nname, lg)
                node_send_tiles = send_tile_map.get(out_tensor, {}) if out_tensor else {}
            else:
                node_send_tiles = send_tile_map.get(nname, {})
            items.append((nname, ntype, shape, pdims, out_dims, einsum,
                          router_ids, constraints, node_send_tiles, batch_removed))
    return items


# ── Core visualize function ──────────────────────────────────────────────

def visualize(workspace, lp_sm_path=None, output_dir=None, show=False):
    """Generate partition visualization PNGs.

    Args:
        workspace: Workspace root path.
        lp_sm_path: Optional override for LP-SM.json path.
        output_dir: Optional override for output directory.
        show: If True, display plots interactively.

    Returns:
        List of saved file paths.
    """
    workspace = Path(workspace)

    if lp_sm_path is None:
        lp_sm_path = workspace / 'stage_4_simulation' / 'LP-SM.json'
    else:
        lp_sm_path = Path(lp_sm_path)

    lg_dir = workspace / 'stage_3_layer_grouping'

    if not lp_sm_path.exists():
        logger.warning("LP-SM.json not found: %s", lp_sm_path)
        return []
    if not lg_dir.exists():
        logger.warning("Layer grouping dir not found: %s", lg_dir)
        return []

    lp_sm = load_json(lp_sm_path)

    # Load pass_info for send-tile overlays (optional – silently skipped if absent).
    pass_info_path = lp_sm_path.parent / 'pass_info.json'
    send_tile_map = build_send_tile_map(pass_info_path)
    if send_tile_map:
        logger.debug('Loaded send-tile map for %d tensor(s) from %s',
                     len(send_tile_map), pass_info_path)

    # Build globally consistent color maps (same algorithm as LayerMappingPlotter)
    compute_colors, tensor_colors = build_node_color_maps(lp_sm)

    layer_groups = {}
    for f in sorted(lg_dir.glob('layer_group_*.json')):
        lg = load_json(f)
        layer_groups[lg['group_id']] = lg

    groups = lp_sm.get('groups')
    if groups:
        # 'groups' is a list of dicts with 'group_id' key
        groups_iter = [(str(g['group_id']), g) for g in groups]
    else:
        # 'partitions' is a dict keyed by "layer_group_N"
        partitions = lp_sm.get('partitions', {})
        groups_iter = []
        for key, val in partitions.items():
            # key is "layer_group_0" etc. — extract trailing number
            gid = key.rsplit('_', 1)[-1] if '_' in key else key
            groups_iter.append((gid, val))

    if output_dir is None:
        output_dir = workspace / 'stage_4_simulation' / 'plots'
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for gid, group_data in groups_iter:
        lg = layer_groups.get(gid)
        if lg is None:
            logger.warning('layer_group_%s.json not found, skipping', gid)
            continue

        items = collect_nodes(group_data, lg, send_tile_map,
                              lp_sm=lp_sm, layer_groups=layer_groups)
        if not items:
            continue

        n = len(items)
        ncols = min(4, n)
        nrows = math.ceil(n / ncols)

        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 7.0, nrows * 6.0))
        fig.suptitle(
            f'{lg_label(gid)} \u2014 Partition Visualization\n'
            f'(batch dim omitted  |  numbers = router IDs  |  '
            f'cell sizes \u221d actual chunk sizes)',
            fontsize=14, fontweight='bold', y=1.02,
            color='#222')

        if isinstance(axes, np.ndarray):
            axes_flat = axes.flatten()
        else:
            axes_flat = [axes]

        for i, (name, ntype, shape, pdims, dim_labels, einsum,
                rids, constr, node_tiles, batch_removed) in enumerate(items):
            ax = axes_flat[i]
            # Per-node color consistent with layer_mapping
            if ntype == 'compute':
                color = compute_colors.get(name, '#6baed6')
            else:
                color = tensor_colors.get(name, '#fdd0a2')

            is_ref = '[ref<-' in name
            ndim = len(shape)
            if ndim == 2:
                draw_2d(ax, name, shape, pdims, dim_labels, ntype, einsum,
                        rids, constr, face_color=color,
                        send_tiles=node_tiles, batch_dim_removed=batch_removed,
                        is_reference=is_ref)
            elif ndim == 3:
                draw_3d(ax, name, shape, pdims, dim_labels, ntype, einsum,
                        rids, constr, face_color=color,
                        send_tiles=node_tiles, batch_dim_removed=batch_removed,
                        is_reference=is_ref)
            else:
                ax.text(0.5, 0.5,
                        f'{name}\n{ndim}D  shape={shape}\nparts={pdims}',
                        ha='center', va='center',
                        transform=ax.transAxes, fontsize=11)
                ax.axis('off')

        for i in range(n, len(axes_flat)):
            axes_flat[i].axis('off')

        # Add legend matching layer_mapping style
        legend_patches = []
        seen = set()
        for name, ntype, *_ in items:
            if name in seen:
                continue
            seen.add(name)
            if ntype == 'compute':
                c = compute_colors.get(name, '#6baed6')
            else:
                c = tensor_colors.get(name, '#fdd0a2')
            tag = 'compute' if ntype == 'compute' else 'tensor'
            legend_patches.append(
                Patch(facecolor=c, edgecolor='#4a4a4a', label=f'{name} ({tag})'))

        if legend_patches:
            fig.legend(
                handles=legend_patches,
                loc='lower center',
                ncol=min(len(legend_patches), 6),
                fontsize=12,
                framealpha=0.9,
                bbox_to_anchor=(0.5, -0.02),
            )

        plt.tight_layout()

        out_path = output_dir / f'partition_vis_{lg_label(gid)}.png'
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        logger.info('Saved partition visualization: %s', out_path)
        saved.append(out_path)

        if show:
            plt.show()
        plt.close(fig)

    return saved


# ── BasePlotter integration ──────────────────────────────────────────────

class PartitionPlotter(BasePlotter):
    """Generate partition visualizations as part of the standard plot pipeline."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        config_entry = self.get_plot_config("partition", {"enabled": True})
        self._enabled = bool(config_entry.get("enabled", True))

    def generate(self):
        if not self._enabled:
            logger.info("Partition plotter disabled in config, skipping")
            return
        visualize(
            self.workspace_path,
            output_dir=self.output_path,
        )

    # Abstract method stubs (not used since generate() is overridden)
    def load_data(self):
        return None

    def plot(self, data):
        return None

    def save(self, fig):
        pass
