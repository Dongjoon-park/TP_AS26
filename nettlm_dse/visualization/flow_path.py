"""Per-flow path visualization on the NoC mesh topology.

For every flow in pass_info.json, draws the 2-D mesh grid and highlights
the XY-DOR routing path with directional arrows placed *on* each link
segment (not inside the router boxes).  A tensor tile panel on the right
shows the full tensor shape with the transferred tile highlighted.

Output goes to  <plots>/flows/flow_<id>.png
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label

logger = logging.getLogger(__name__)


# ── Topology helpers (same conventions as traffic_heatmap.py) ────────────

def rid_to_xy(router_id: int, grid_x: int, grid_y: int) -> Tuple[float, float]:
    x = router_id % grid_x
    y = router_id // grid_x
    return float(x), float(y)


def xy_to_rid(x: int, y: int, grid_x: int) -> int:
    return y * grid_x + x


def compute_xy_path(src: int, dst: int, grid_x: int, grid_y: int) -> List[int]:
    """Return the ordered list of router IDs along the XY-DOR path (inclusive)."""
    if src == dst:
        return [src]

    sx, sy = int(rid_to_xy(src, grid_x, grid_y)[0]), int(rid_to_xy(src, grid_x, grid_y)[1])
    dx, dy = int(rid_to_xy(dst, grid_x, grid_y)[0]), int(rid_to_xy(dst, grid_x, grid_y)[1])

    path = [src]
    cx, cy = sx, sy

    # X first
    step_x = 1 if dx > cx else -1
    while cx != dx:
        cx += step_x
        path.append(xy_to_rid(cx, cy, grid_x))

    # then Y
    step_y = 1 if dy > cy else -1
    while cy != dy:
        cy += step_y
        path.append(xy_to_rid(cx, cy, grid_x))

    return path


# ── Tensor shape deduction ───────────────────────────────────────────────

def build_tensor_shapes(traffic: List[dict]) -> Dict[str, List[int]]:
    """Scan all flows to deduce full tensor shape per tensor_id.

    For each tensor, the full extent of each dimension is the maximum
    ``end`` value observed across all flows carrying that tensor.
    NOTE: This heuristic underestimates dimensions that are never fully sent
    (e.g. a tensor of size 512 where only 0:192 is ever transferred).
    Use load_tensor_shapes_from_registry() to get accurate shapes.
    """
    shapes: Dict[str, List[int]] = {}
    for flow in traffic:
        tid = flow.get("tensor_id", "?")
        for t in flow.get("tile", []):
            dim = t["dim"]
            end = t["end"]
            if tid not in shapes:
                shapes[tid] = []
            while len(shapes[tid]) <= dim:
                shapes[tid].append(0)
            shapes[tid][dim] = max(shapes[tid][dim], end)
    return shapes


def load_tensor_shapes_from_registry(workspace: Path) -> Dict[str, List[int]]:
    """Load true tensor shapes from layer_group JSON tensor_registry entries.

    This is more accurate than build_tensor_shapes() because it reads the
    declared shape from the graph IR rather than inferring it from tile extents.
    """
    shapes: Dict[str, List[int]] = {}
    stage3 = workspace / "stage_3_layer_grouping"
    if not stage3.exists():
        return shapes
    for lg_file in sorted(stage3.glob("layer_group_*.json")):
        try:
            with lg_file.open("r", encoding="utf-8") as f:
                lg = json.load(f)
            for tname, tinfo in lg.get("tensor_registry", {}).get("tensors", {}).items():
                if "shape" in tinfo:
                    shapes[tname] = list(tinfo["shape"])
        except Exception:
            pass
    return shapes


# ── Drawing ──────────────────────────────────────────────────────────────

_NODE_SIZE = 0.60
_LINK_GAP = _NODE_SIZE / 2
_TYPE_COLORS = {"core": "#ffffff", "dram": "#bfbfbf"}
_SRC_COLOR = "#4daf4a"
_DST_COLOR = "#e41a1c"
_PATH_COLOR = "#377eb8"
_TILE_COLOR = "#377eb8"
_SRC_ALLOC_COLOR = "#a8c8e8"   # light blue: all tiles from same src router
_ARROW_LW = 2.5
_ARROW_HEAD = "simple,head_width=6,head_length=5"


def _draw_mesh(
    ax: plt.Axes,
    grid_x: int,
    grid_y: int,
    types_by_router: Dict[int, str],
) -> None:
    """Draw the base mesh: nodes and thin gray link lines."""
    for y in range(grid_y):
        for x in range(grid_x):
            cx, cy = float(x), float(y)
            if x + 1 < grid_x:
                ax.plot([cx + _NODE_SIZE / 2, cx + 1 - _NODE_SIZE / 2],
                        [cy, cy], color="#d0d0d0", lw=1.0, zorder=0)
            if y + 1 < grid_y:
                ax.plot([cx, cx],
                        [cy + _NODE_SIZE / 2, cy + 1 - _NODE_SIZE / 2],
                        color="#d0d0d0", lw=1.0, zorder=0)

    for y in range(grid_y):
        for x in range(grid_x):
            rid = xy_to_rid(x, y, grid_x)
            fc = _TYPE_COLORS.get(types_by_router.get(rid, "core"), "#ffffff")
            rect = Rectangle(
                (x - _NODE_SIZE / 2, y - _NODE_SIZE / 2),
                _NODE_SIZE, _NODE_SIZE,
                facecolor=fc, edgecolor="#4a4a4a", linewidth=0.6, zorder=2,
            )
            ax.add_patch(rect)
            ax.text(x, y, str(rid), ha="center", va="center",
                    fontsize=12, fontweight="bold", color="#333", zorder=3)


def _draw_flow_path(
    ax: plt.Axes,
    path_rids: List[int],
    grid_x: int,
    grid_y: int,
) -> None:
    """Draw directional arrows on each link of the path."""
    for i in range(len(path_rids) - 1):
        src_rid = path_rids[i]
        dst_rid = path_rids[i + 1]
        sx, sy = rid_to_xy(src_rid, grid_x, grid_y)
        dx, dy = rid_to_xy(dst_rid, grid_x, grid_y)

        dir_x = dx - sx
        dir_y = dy - sy
        length = math.hypot(dir_x, dir_y)
        if length == 0:
            continue

        start_x = sx + (dir_x / length) * (_NODE_SIZE / 2)
        start_y = sy + (dir_y / length) * (_NODE_SIZE / 2)
        end_x = dx - (dir_x / length) * (_NODE_SIZE / 2)
        end_y = dy - (dir_y / length) * (_NODE_SIZE / 2)

        arrow = FancyArrowPatch(
            (start_x, start_y), (end_x, end_y),
            arrowstyle=_ARROW_HEAD,
            color=_PATH_COLOR,
            lw=_ARROW_LW,
            zorder=5,
            mutation_scale=1.0,
        )
        ax.add_patch(arrow)


def _highlight_node(ax: plt.Axes, rid: int, grid_x: int, grid_y: int,
                    color: str, label: str) -> None:
    """Draw a colored border highlight around a node."""
    x, y = rid_to_xy(rid, grid_x, grid_y)
    highlight = Rectangle(
        (x - _NODE_SIZE / 2, y - _NODE_SIZE / 2),
        _NODE_SIZE, _NODE_SIZE,
        facecolor="none", edgecolor=color, linewidth=2.5, zorder=6,
    )
    ax.add_patch(highlight)


# ── Tensor tile panel (proportional 2D / isometric 3D) ──────────────────

_TILE_VIS_BASE = 3.5
_TILE_VIS_DEPTH = 2.0


def _scaled_dim(s: int, max_s: int, base: float = _TILE_VIS_BASE,
                min_frac: float = 0.25) -> float:
    """Scale a dimension to visual size with sqrt compression."""
    if max_s <= 0:
        return base
    return max(math.sqrt(s / max_s), min_frac) * base


def _tile_frac(tensor_shape: List[int], tile_map: Dict[int, Tuple[int, int]]) -> float:
    """Fraction of tensor volume covered by the tile."""
    tile_vol = 1
    full_vol = 1
    for i, s in enumerate(tensor_shape):
        full_vol *= s
        ts, te = tile_map.get(i, (0, s))
        tile_vol *= (te - ts)
    return tile_vol / full_vol if full_vol > 0 else 0


def _draw_tile_2d(
    ax: plt.Axes,
    tensor_shape: List[int],
    tile_map: Dict[int, Tuple[int, int]],
    dims: List[Tuple[int, int]],
    tensor_id: str,
    nbytes: int,
    frac: float,
    shape_str: str,
    all_src_tiles: Optional[List[List[dict]]] = None,
) -> None:
    """Draw proportional 2D tensor rectangle with tile highlighted."""
    dim_y_idx, dim_y_size = dims[0]
    dim_x_idx, dim_x_size = dims[1]

    max_s = max(dim_x_size, dim_y_size)
    W = _scaled_dim(dim_x_size, max_s)
    H = _scaled_dim(dim_y_size, max_s)

    # Full tensor (gray)
    ax.add_patch(Rectangle(
        (0, 0), W, H, facecolor="#e0e0e0", edgecolor="#999", lw=1.0, zorder=0))

    # All tiles allocated to the same src router (light overlay)
    if all_src_tiles:
        for atile in all_src_tiles:
            atm = {t["dim"]: (t["start"], t["end"]) for t in atile}
            aty_s, aty_e = atm.get(dim_y_idx, (0, dim_y_size))
            atx_s, atx_e = atm.get(dim_x_idx, (0, dim_x_size))
            avx0 = (atx_s / dim_x_size) * W
            avx1 = (atx_e / dim_x_size) * W
            avy_top = H * (1 - aty_s / dim_y_size)
            avy_bot = H * (1 - aty_e / dim_y_size)
            ax.add_patch(Rectangle(
                (avx0, avy_bot), avx1 - avx0, avy_top - avy_bot,
                facecolor=_SRC_ALLOC_COLOR, edgecolor="none", alpha=0.35, zorder=1))

    # Tile region (scaled to visual coords)
    ty_s, ty_e = tile_map.get(dim_y_idx, (0, dim_y_size))
    tx_s, tx_e = tile_map.get(dim_x_idx, (0, dim_x_size))
    vx0 = (tx_s / dim_x_size) * W
    vx1 = (tx_e / dim_x_size) * W
    vy_top = H * (1 - ty_s / dim_y_size)
    vy_bot = H * (1 - ty_e / dim_y_size)
    tw = vx1 - vx0
    th = vy_top - vy_bot

    ax.add_patch(Rectangle(
        (vx0, vy_bot), tw, th,
        facecolor=_TILE_COLOR, edgecolor="black", lw=1.2, alpha=0.6, zorder=2))

    # Dimension labels
    ax.text(W / 2, -0.15, f"dim{dim_x_idx} = {dim_x_size}",
            ha="center", va="top", fontsize=8, color="#333")
    ax.text(-0.15, H / 2, f"dim{dim_y_idx} = {dim_y_size}",
            ha="right", va="center", fontsize=8, color="#333", rotation=90)

    # Tile range annotation below (all dimensions)
    all_ranges = []
    for i, s in enumerate(tensor_shape):
        ts, te = tile_map.get(i, (0, s))
        all_ranges.append(f"d{i}[{ts}:{te}]")
    ax.text(W / 2, -0.5, " x ".join(all_ranges),
            ha="center", va="top", fontsize=7, color=_TILE_COLOR, fontweight="bold")

    ax.set_title(
        f"{tensor_id}  [{shape_str}]\n"
        f"tile: {nbytes:,} B  ({frac:.1%})",
        fontsize=9, fontweight="bold", pad=6)

    ax.set_xlim(-0.8, W + 0.5)
    ax.set_ylim(-0.9, H + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_tile_3d(
    ax: plt.Axes,
    tensor_shape: List[int],
    tile_map: Dict[int, Tuple[int, int]],
    dims: List[Tuple[int, int]],
    tensor_id: str,
    nbytes: int,
    frac: float,
    shape_str: str,
    all_src_tiles: Optional[List[List[dict]]] = None,
) -> None:
    """Draw isometric 3D tensor box with tile sub-block highlighted."""
    d0_idx, d0_size = dims[0]   # depth
    d1_idx, d1_size = dims[1]   # rows (vertical)
    d2_idx, d2_size = dims[2]   # cols (horizontal)

    max_s = max(d0_size, d1_size, d2_size)
    W = _scaled_dim(d2_size, max_s)
    H = _scaled_dim(d1_size, max_s)
    D = _scaled_dim(d0_size, max_s, base=_TILE_VIS_DEPTH)

    angle = 30
    rad = np.radians(angle)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    dx_total = D * cos_a
    dy_total = D * sin_a

    # Full tensor faces (light gray, semi-transparent)
    ax.add_patch(Polygon(
        [(0, 0), (W, 0), (W, H), (0, H)],
        facecolor="#e0e0e0", edgecolor="#999", lw=0.8, alpha=0.4, zorder=0))
    ax.add_patch(Polygon(
        [(0, H), (W, H), (W + dx_total, H + dy_total), (dx_total, H + dy_total)],
        facecolor="#d0d0d0", edgecolor="#999", lw=0.8, alpha=0.4, zorder=0))
    ax.add_patch(Polygon(
        [(W, 0), (W + dx_total, dy_total), (W + dx_total, H + dy_total), (W, H)],
        facecolor="#c8c8c8", edgecolor="#999", lw=0.8, alpha=0.4, zorder=0))

    # All tiles allocated to the same src router (light overlay, 3 visible faces)
    if all_src_tiles:
        ar, ag, ab = mcolors.to_rgb(_SRC_ALLOC_COLOR)
        for atile in all_src_tiles:
            atm = {t["dim"]: (t["start"], t["end"]) for t in atile}
            at0_s, at0_e = atm.get(d0_idx, (0, d0_size))
            at1_s, at1_e = atm.get(d1_idx, (0, d1_size))
            at2_s, at2_e = atm.get(d2_idx, (0, d2_size))
            avx0 = (at2_s / d2_size) * W if d2_size else 0
            avx1 = (at2_e / d2_size) * W if d2_size else W
            avy_bot = H * (1 - at1_e / d1_size) if d1_size else 0
            avy_top = H * (1 - at1_s / d1_size) if d1_size else H
            avz0 = (at0_s / d0_size) * D if d0_size else 0
            avz1 = (at0_e / d0_size) * D if d0_size else D
            az0_dx, az0_dy = avz0 * cos_a, avz0 * sin_a
            az1_dx, az1_dy = avz1 * cos_a, avz1 * sin_a
            ax.add_patch(Polygon(
                [(avx0 + az0_dx, avy_bot + az0_dy), (avx1 + az0_dx, avy_bot + az0_dy),
                 (avx1 + az0_dx, avy_top + az0_dy), (avx0 + az0_dx, avy_top + az0_dy)],
                facecolor=_SRC_ALLOC_COLOR, edgecolor="none", alpha=0.30, zorder=1))
            ax.add_patch(Polygon(
                [(avx0 + az0_dx, avy_top + az0_dy), (avx1 + az0_dx, avy_top + az0_dy),
                 (avx1 + az1_dx, avy_top + az1_dy), (avx0 + az1_dx, avy_top + az1_dy)],
                facecolor=mcolors.to_hex((ar * 0.88, ag * 0.88, ab * 0.88)),
                edgecolor="none", alpha=0.27, zorder=1))
            ax.add_patch(Polygon(
                [(avx1 + az0_dx, avy_bot + az0_dy), (avx1 + az1_dx, avy_bot + az1_dy),
                 (avx1 + az1_dx, avy_top + az1_dy), (avx1 + az0_dx, avy_top + az0_dy)],
                facecolor=mcolors.to_hex((ar * 0.80, ag * 0.80, ab * 0.80)),
                edgecolor="none", alpha=0.27, zorder=1))

    # Tile ranges
    t0_s, t0_e = tile_map.get(d0_idx, (0, d0_size))
    t1_s, t1_e = tile_map.get(d1_idx, (0, d1_size))
    t2_s, t2_e = tile_map.get(d2_idx, (0, d2_size))

    # Visual coords for tile sub-block
    vx0 = (t2_s / d2_size) * W if d2_size else 0
    vx1 = (t2_e / d2_size) * W if d2_size else W
    vy_bot = H * (1 - t1_e / d1_size) if d1_size else 0
    vy_top = H * (1 - t1_s / d1_size) if d1_size else H
    vz0 = (t0_s / d0_size) * D if d0_size else 0
    vz1 = (t0_e / d0_size) * D if d0_size else D

    z0_dx, z0_dy = vz0 * cos_a, vz0 * sin_a
    z1_dx, z1_dy = vz1 * cos_a, vz1 * sin_a

    # Tile face colors (shaded like partition.py)
    r, g, b = mcolors.to_rgb(_TILE_COLOR)
    tile_top_c = mcolors.to_hex((r * 0.85, g * 0.85, b * 0.85))
    tile_right_c = mcolors.to_hex((r * 0.75, g * 0.75, b * 0.75))

    # Tile sub-block faces (semi-transparent)
    ax.add_patch(Polygon(
        [(vx0 + z0_dx, vy_bot + z0_dy), (vx1 + z0_dx, vy_bot + z0_dy),
         (vx1 + z0_dx, vy_top + z0_dy), (vx0 + z0_dx, vy_top + z0_dy)],
        facecolor=_TILE_COLOR, edgecolor="none", lw=0, alpha=0.45, zorder=2))
    ax.add_patch(Polygon(
        [(vx0 + z0_dx, vy_top + z0_dy), (vx1 + z0_dx, vy_top + z0_dy),
         (vx1 + z1_dx, vy_top + z1_dy), (vx0 + z1_dx, vy_top + z1_dy)],
        facecolor=tile_top_c, edgecolor="none", lw=0, alpha=0.40, zorder=2))
    ax.add_patch(Polygon(
        [(vx1 + z0_dx, vy_bot + z0_dy), (vx1 + z1_dx, vy_bot + z1_dy),
         (vx1 + z1_dx, vy_top + z1_dy), (vx1 + z0_dx, vy_top + z0_dy)],
        facecolor=tile_right_c, edgecolor="none", lw=0, alpha=0.40, zorder=2))

    # ── Dashed guide lines showing tile position inside the tensor ──
    _G = dict(color=_TILE_COLOR, ls="--", lw=0.7, alpha=0.55, zorder=4)
    _eps = 0.01

    # Front face (z=0): cross-hair lines at tile boundaries
    for vy in (vy_bot, vy_top):
        if _eps < vy < H - _eps:
            ax.plot([0, W], [vy, vy], **_G)
    for vx in (vx0, vx1):
        if _eps < vx < W - _eps:
            ax.plot([vx, vx], [0, H], **_G)

    # Back face (z=D): cross-hair lines at tile boundaries
    for vy in (vy_bot, vy_top):
        if _eps < vy < H - _eps:
            ax.plot([dx_total, W + dx_total],
                    [vy + dy_total, vy + dy_total], **_G)
    for vx in (vx0, vx1):
        if _eps < vx < W - _eps:
            ax.plot([vx + dx_total, vx + dx_total],
                    [dy_total, H + dy_total], **_G)

    # Depth lines connecting front-face projection to tile front face (z0)
    if vz0 > _eps:
        for cx, cy in [(vx0, vy_bot), (vx1, vy_bot), (vx1, vy_top), (vx0, vy_top)]:
            ax.plot([cx, cx + z0_dx], [cy, cy + z0_dy], **_G)

    # Depth lines from tile back face (z1) toward tensor back
    if vz1 < D - _eps:
        for cx, cy in [(vx0, vy_bot), (vx1, vy_bot), (vx1, vy_top), (vx0, vy_top)]:
            ax.plot([cx + z1_dx, cx + dx_total], [cy + z1_dy, cy + dy_total], **_G)

    # Depth lines connecting front-face to back-face (at tile corners)
    for cx, cy in [(vx0, vy_bot), (vx1, vy_bot), (vx1, vy_top), (vx0, vy_top)]:
        ax.plot([cx, cx + dx_total], [cy, cy + dy_total], **_G)

    # Top face: column boundary lines
    for vx in (vx0, vx1):
        if _eps < vx < W - _eps:
            ax.plot([vx, vx + dx_total], [H, H + dy_total], **_G)
    # Top face: depth boundary lines
    for zdx, zdy, vz in [(z0_dx, z0_dy, vz0), (z1_dx, z1_dy, vz1)]:
        if _eps < vz < D - _eps:
            ax.plot([zdx, W + zdx], [H + zdy, H + zdy], **_G)

    # Right face: row boundary lines
    for vy in (vy_bot, vy_top):
        if _eps < vy < H - _eps:
            ax.plot([W, W + dx_total], [vy, vy + dy_total], **_G)
    # Right face: depth boundary lines
    for zdx, zdy, vz in [(z0_dx, z0_dy, vz0), (z1_dx, z1_dy, vz1)]:
        if _eps < vz < D - _eps:
            ax.plot([W + zdx, W + zdx], [zdy, H + zdy], **_G)

    # Left face: row boundary lines
    for vy in (vy_bot, vy_top):
        if _eps < vy < H - _eps:
            ax.plot([0, dx_total], [vy, vy + dy_total], **_G)
    # Left face: depth boundary lines
    for zdx, zdy, vz in [(z0_dx, z0_dy, vz0), (z1_dx, z1_dy, vz1)]:
        if _eps < vz < D - _eps:
            ax.plot([zdx, zdx], [zdy, H + zdy], **_G)

    # Bottom face: column boundary lines
    for vx in (vx0, vx1):
        if _eps < vx < W - _eps:
            ax.plot([vx, vx + dx_total], [0, dy_total], **_G)
    # Bottom face: depth boundary lines
    for zdx, zdy, vz in [(z0_dx, z0_dy, vz0), (z1_dx, z1_dy, vz1)]:
        if _eps < vz < D - _eps:
            ax.plot([zdx, W + zdx], [zdy, zdy], **_G)

    # Solid edges of tile sub-block
    _TE = dict(color=_TILE_COLOR, ls="-", lw=1.0, alpha=0.8, zorder=4)
    # Front face edges
    ax.plot([vx0 + z0_dx, vx1 + z0_dx, vx1 + z0_dx, vx0 + z0_dx, vx0 + z0_dx],
            [vy_bot + z0_dy, vy_bot + z0_dy, vy_top + z0_dy, vy_top + z0_dy, vy_bot + z0_dy], **_TE)
    # Top face edges
    ax.plot([vx0 + z0_dx, vx1 + z0_dx, vx1 + z1_dx, vx0 + z1_dx, vx0 + z0_dx],
            [vy_top + z0_dy, vy_top + z0_dy, vy_top + z1_dy, vy_top + z1_dy, vy_top + z0_dy], **_TE)
    # Right face edges
    ax.plot([vx1 + z0_dx, vx1 + z1_dx, vx1 + z1_dx, vx1 + z0_dx, vx1 + z0_dx],
            [vy_bot + z0_dy, vy_bot + z1_dy, vy_top + z1_dy, vy_top + z0_dy, vy_bot + z0_dy], **_TE)

    # Outer edges of full tensor (visible faces)
    for pts in [
        [(0, 0), (W, 0), (W, H), (0, H), (0, 0)],
        [(0, H), (dx_total, H + dy_total),
         (W + dx_total, H + dy_total), (W, H)],
        [(W, 0), (W + dx_total, dy_total),
         (W + dx_total, H + dy_total), (W, H)],
    ]:
        ax.plot([v[0] for v in pts], [v[1] for v in pts], "k-", lw=1.2, zorder=5)

    # Hidden outer edges (left face, bottom face, back edges)
    for pts in [
        [(0, 0), (dx_total, dy_total)],                         # bottom-left depth
        [(dx_total, dy_total), (W + dx_total, dy_total)],       # back bottom
        [(dx_total, dy_total), (dx_total, H + dy_total)],       # back left
    ]:
        ax.plot([v[0] for v in pts], [v[1] for v in pts],
                color="#999", ls="--", lw=0.8, alpha=0.4, zorder=1)

    # Dimension labels
    ax.text(W / 2, -0.2, f"dim{d2_idx}={d2_size}",
            ha="center", va="top", fontsize=8, color="#333")
    ax.text(-0.2, H / 2, f"dim{d1_idx}={d1_size}",
            ha="right", va="center", fontsize=8, color="#333", rotation=90)
    ax.text(W + dx_total + 0.15, H / 2 + dy_total / 2, f"dim{d0_idx}={d0_size}",
            ha="left", va="center", fontsize=8, color="#333")

    # Tile range annotation below
    ranges = []
    for di, ds in dims:
        ts, te = tile_map.get(di, (0, ds))
        ranges.append(f"d{di}[{ts}:{te}]")
    ax.text((W + dx_total) / 2, -0.5, " x ".join(ranges),
            ha="center", va="top", fontsize=7, color=_TILE_COLOR, fontweight="bold")

    ax.set_title(
        f"{tensor_id}  [{shape_str}]\n"
        f"tile: {nbytes:,} B  ({frac:.1%})",
        fontsize=9, fontweight="bold", pad=6)

    ax.set_xlim(-0.8, W + dx_total + 1.0)
    ax.set_ylim(-0.8, H + dy_total + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_tensor_tile(
    ax: plt.Axes,
    tensor_shape: List[int],
    tile: List[dict],
    tensor_id: str,
    nbytes: int,
    all_src_tiles: Optional[List[List[dict]]] = None,
) -> None:
    """Draw tensor with tile highlighted (proportional 2D or isometric 3D)."""
    tile_map = {t["dim"]: (t["start"], t["end"]) for t in tile}

    non_trivial = [(i, s) for i, s in enumerate(tensor_shape) if s > 1]
    if len(non_trivial) < 2:
        non_trivial = [(i, s) for i, s in enumerate(tensor_shape)]
    if len(non_trivial) < 2:
        ax.text(0.5, 0.5, f"{tensor_id}\nscalar", ha="center", va="center",
                transform=ax.transAxes, fontsize=10)
        ax.axis("off")
        return

    frac = _tile_frac(tensor_shape, tile_map)
    shape_str = "x".join(str(s) for s in tensor_shape)

    if len(non_trivial) >= 3:
        _draw_tile_3d(ax, tensor_shape, tile_map, non_trivial[-3:],
                      tensor_id, nbytes, frac, shape_str, all_src_tiles)
    else:
        _draw_tile_2d(ax, tensor_shape, tile_map, non_trivial[-2:],
                      tensor_id, nbytes, frac, shape_str, all_src_tiles)


# ── Main figure ──────────────────────────────────────────────────────────

def draw_flow_figure(
    flow: dict,
    grid_x: int,
    grid_y: int,
    types_by_router: Dict[int, str],
    layer_group_id: str,
    tensor_shapes: Dict[str, List[int]],
    all_src_tiles: Optional[List[List[dict]]] = None,
) -> plt.Figure:
    """Create a figure for a single flow with mesh + tensor tile panel."""
    flow_id = flow["flow_id"]
    src = flow["src"]
    dst_list = flow["dst_list"]
    tensor_id = flow.get("tensor_id", "?")
    nbytes = flow.get("bytes", 0)
    tiles = flow.get("tile", [])

    # Figure with two panels: mesh (left, wider) + tensor tile (right)
    fig = plt.figure(figsize=(max(8.0, grid_x * 1.1 + 4.0),
                              max(5.0, grid_y * 1.0 + 1.5)))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1.5], wspace=0.12)
    ax_mesh = fig.add_subplot(gs[0])
    ax_tile = fig.add_subplot(gs[1])

    # ── Left panel: mesh ──
    _draw_mesh(ax_mesh, grid_x, grid_y, types_by_router)

    for dst in dst_list:
        path = compute_xy_path(src, dst, grid_x, grid_y)
        _draw_flow_path(ax_mesh, path, grid_x, grid_y)

    _highlight_node(ax_mesh, src, grid_x, grid_y, _SRC_COLOR, "src")
    for dst in dst_list:
        _highlight_node(ax_mesh, dst, grid_x, grid_y, _DST_COLOR, "dst")

    dst_str = ",".join(str(d) for d in dst_list)

    ax_mesh.set_title(
        f"Flow {flow_id}  |  {lg_label(layer_group_id)}\n"
        f"{tensor_id}   src={src} \u2192 dst=[{dst_str}]   "
        f"{nbytes:,} bytes",
        fontsize=11, fontweight="bold", pad=10,
    )

    legend_items = [
        Patch(facecolor="none", edgecolor=_SRC_COLOR, linewidth=2.0, label=f"src ({src})"),
        Patch(facecolor="none", edgecolor=_DST_COLOR, linewidth=2.0,
              label=f"dst ({dst_str})"),
        Patch(facecolor=_PATH_COLOR, edgecolor="none", label="path link"),
        Patch(facecolor=_TYPE_COLORS["core"], edgecolor="#4a4a4a", label="core"),
        Patch(facecolor=_TYPE_COLORS["dram"], edgecolor="#4a4a4a", label="dram"),
    ]
    ax_mesh.legend(handles=legend_items, loc="upper center",
                   bbox_to_anchor=(0.5, -0.02),
                   ncol=len(legend_items), fontsize=9,
                   framealpha=0.9, handlelength=1.5, handleheight=1.2)

    ax_mesh.set_xlim(-0.6, grid_x - 0.4)
    ax_mesh.set_ylim(grid_y - 0.4, -0.6)
    ax_mesh.set_aspect("equal", adjustable="box")
    ax_mesh.axis("off")

    # ── Right panel: tensor tile ──
    tshape = tensor_shapes.get(tensor_id)
    if tshape and tiles:
        _draw_tensor_tile(ax_tile, tshape, tiles, tensor_id, nbytes, all_src_tiles)
    else:
        ax_tile.text(0.5, 0.5, f"{tensor_id}\n(no shape info)",
                     ha="center", va="center", transform=ax_tile.transAxes,
                     fontsize=9)
        ax_tile.axis("off")

    fig.tight_layout()
    return fig


# ── Public API ───────────────────────────────────────────────────────────

def generate_flow_plots(
    workspace: Path,
    pass_info_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    flow_ids: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Generate one PNG per flow found in pass_info.json.

    Args:
        workspace: Workspace directory containing hardware.json.
        pass_info_path: Override path to pass_info.json.
        output_dir: Override output directory.
        flow_ids: If given, only generate plots for these flow IDs.

    Returns list of saved file paths.
    """
    stage4 = workspace / "stage_4_simulation"
    if pass_info_path is None:
        pass_info_path = stage4 / "pass_info.json"
    if not pass_info_path.exists():
        logger.warning("pass_info.json not found: %s", pass_info_path)
        return []

    hw_path = workspace / "hardware.json"
    if not hw_path.exists():
        logger.warning("hardware.json not found: %s", hw_path)
        return []

    with pass_info_path.open("r", encoding="utf-8") as f:
        pass_info = json.load(f)
    with hw_path.open("r", encoding="utf-8") as f:
        hardware = json.load(f)

    grid_x = int(hardware["grid_config"]["grid_x"])
    grid_y = int(hardware["grid_config"]["grid_y"])
    types_by_router: Dict[int, str] = {
        int(e["router_id"]): str(e.get("type", "core"))
        for e in hardware.get("component_mapping", [])
        if isinstance(e, dict) and "router_id" in e
    }

    if output_dir is None:
        output_dir = stage4 / "plots" / "flows"
    output_dir.mkdir(parents=True, exist_ok=True)

    # True tensor shapes from graph IR (override heuristic deduction from tiles).
    true_tensor_shapes = load_tensor_shapes_from_registry(workspace)

    # Load partition ranges from partition_info.json.
    # Map: (lg_key, node_id, router_id) -> single tile (list of dim dicts) for the
    # owned partition range, used as the light-blue "src allocation" overlay.
    partition_tile_map: Dict[Tuple[str, str, int], List[dict]] = {}
    part_info_path = stage4 / "partition_info.json"
    if part_info_path.exists():
        try:
            with part_info_path.open("r", encoding="utf-8") as f:
                part_info = json.load(f)
            for lg_key, lg_routers in part_info.items():
                for router_key, entries in lg_routers.items():
                    rid = int(router_key.replace("router_", ""))
                    for entry in entries:
                        nid = entry.get("node_id", "")
                        lo = entry.get("range_lo")
                        hi = entry.get("range_hi")
                        if lo is not None and hi is not None:
                            tile = [{"dim": i, "start": lo[i], "end": hi[i]}
                                    for i in range(len(lo))]
                            partition_tile_map[(lg_key, nid, rid)] = tile
        except Exception:
            pass

    filter_set = set(flow_ids) if flow_ids is not None else None
    saved: List[Path] = []

    for lg_key, lg_data in pass_info.items():
        traffic = lg_data.get("traffic", [])

        # Deduce shapes from tile extents, then override with true shapes from registry.
        tensor_shapes = build_tensor_shapes(traffic)
        if true_tensor_shapes:
            tensor_shapes.update(true_tensor_shapes)

        for flow in traffic:
            fid = flow["flow_id"]
            if filter_set is not None and fid not in filter_set:
                continue
            tid = flow.get("tensor_id", "?")
            src = int(flow["src"])
            # Use partition_info range as single light-blue overlay tile.
            part_tile = partition_tile_map.get((lg_key, tid, src))
            all_src_tiles = [part_tile] if part_tile is not None else None
            fig = draw_flow_figure(
                flow, grid_x, grid_y, types_by_router, lg_key, tensor_shapes,
                all_src_tiles)
            out_path = output_dir / f"flow_{lg_label(lg_key)}_{fid:04d}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_path)

    logger.info("Saved %d flow path figures to %s", len(saved), output_dir)
    return saved


# ── BasePlotter integration ──────────────────────────────────────────────

class FlowPathPlotter(BasePlotter):
    """Generate per-flow path visualizations from pass_info.json."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)

    def generate(self):
        output_dir = self.output_path / "flows"
        saved = generate_flow_plots(self.workspace_path, output_dir=output_dir)
        if saved:
            print(f"  - Saved {len(saved)} flow path figures to {output_dir}")
        else:
            print("  - No flow path figures generated (missing pass_info.json?)")

    # Abstract method stubs (not used since generate() is overridden)
    def load_data(self):
        return None

    def plot(self, data):
        return None

    def save(self, fig):
        pass


# ── Standalone CLI ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Generate per-flow path visualizations from pass_info.json.")
    parser.add_argument(
        "--workspace", type=Path, required=True,
        help="Path to the workspace directory.")
    parser.add_argument(
        "--flow-id", type=int, nargs="+", default=None,
        help="Flow ID(s) to generate. If omitted, all flows are generated.")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Override output directory (default: <workspace>/stage_4_simulation/plots/flows).")
    args = parser.parse_args()

    if not args.workspace.is_dir():
        print(f"Error: workspace not found: {args.workspace}", file=sys.stderr)
        sys.exit(1)

    matplotlib.use("Agg")
    saved = generate_flow_plots(
        args.workspace,
        output_dir=args.output_dir,
        flow_ids=args.flow_id,
    )
    if saved:
        print(f"Saved {len(saved)} flow path figure(s):")
        for p in saved:
            print(f"  {p}")
    else:
        print("No flow path figures generated.")
