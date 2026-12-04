"""Traffic heatmap visualization for Stage 4 simulation logs."""

from __future__ import annotations

import json
import math
import csv
import re
from collections import defaultdict
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle

from nettlm_dse.visualization.base_plotter import BasePlotter, find_router_logs, lg_label


logger = logging.getLogger(__name__)


class TrafficPlotError(RuntimeError):
    """Raised when traffic heatmap generation fails."""


SUPPORTED_METRICS: Tuple[str, ...] = ("traffic", "analytical", "simulation")
# Metrics drawn when the config leaves "metric" blank ("simulation" only if router logs exist).
DEFAULT_METRICS: Tuple[str, ...] = ("traffic", "analytical", "simulation")

_TIME_UNITS_TO_SECONDS: Dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
    "fs": 1e-15,
}


@dataclass(frozen=True)
class TrafficPlotOptions:
    figure_width: float = 8.0
    colormap: str = "YlOrRd"
    metric: Optional[str] = None
    filter_ids: Set[int] = frozenset()
    filter_direction: str = "both"
    groups: Optional[Set[str]] = None
    output_prefix: str = "traffic_heatmap"


def _parse_time_literal(value: object, *, default: Optional[float] = None) -> float:
    if value is None:
        if default is not None:
            return default
        raise TrafficPlotError("Missing required timing value.")

    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        value = value.strip()
        if not value:
            if default is not None:
                return default
            raise TrafficPlotError("Timing value must be non-empty.")
        magnitude = ""
        unit = ""
        for char in value:
            if char.isdigit() or char == ".":
                magnitude += char
            else:
                unit += char
        if not magnitude:
            raise TrafficPlotError(f"Unable to parse timing literal '{value}'.")
        seconds = float(magnitude)
        unit = unit.lower() or "s"
        if unit not in _TIME_UNITS_TO_SECONDS:
            raise TrafficPlotError(f"Unsupported time unit '{unit}'.")
        seconds *= _TIME_UNITS_TO_SECONDS[unit]
    else:
        raise TrafficPlotError("Timing value must be a string or number.")

    if not math.isfinite(seconds) or seconds <= 0:
        raise TrafficPlotError("Timing value must be positive and finite.")
    return seconds


def _parse_router_ids(value: object) -> List[int]:
    """Parse router identifiers from flow log columns."""
    if value is None:
        return []

    if isinstance(value, int) and not isinstance(value, bool):
        return [int(value)]
    if isinstance(value, float):
        if math.isfinite(value):
            return [int(value)]
        return []

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []

    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]

    tokens = re.split(r"[/:,\s]+", text)
    results: List[int] = []
    for token in tokens:
        if not token:
            continue
        try:
            results.append(int(token))
        except ValueError:
            continue
    return results


def xy_to_rid(x: int, y: int, grid_x: int, grid_y: int) -> int:
    if not (0 <= x < grid_x and 0 <= y < grid_y):
        raise TrafficPlotError(f"Coordinate ({x}, {y}) is outside the mesh {grid_x}x{grid_y}.")
    return y * grid_x + x


def rid_to_xy(router_id: int, grid_x: int, grid_y: int) -> Tuple[float, float]:
    if router_id < 0 or router_id >= grid_x * grid_y:
        raise TrafficPlotError(f"Router id {router_id} outside the mesh {grid_x}x{grid_y}.")
    x = router_id % grid_x
    y = router_id // grid_x
    return float(x), float(y)


def enumerate_directed_edges(grid_x: int, grid_y: int) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for y in range(grid_y):
        for x in range(grid_x):
            src = xy_to_rid(x, y, grid_x, grid_y)
            if x + 1 < grid_x:
                east = xy_to_rid(x + 1, y, grid_x, grid_y)
                edges.append((src, east))
                edges.append((east, src))
            if y + 1 < grid_y:
                south = xy_to_rid(x, y + 1, grid_x, grid_y)
                edges.append((src, south))
                edges.append((south, src))
    return edges


def build_axis_group_lookup(total: int, cuts: Optional[Sequence[int]]) -> List[int]:
    if not cuts:
        return [0] * total

    groups: List[int] = [0] * total
    index = 0
    for group_id, width in enumerate(cuts):
        if not isinstance(width, int) or width <= 0:
            return [0] * total
        for _ in range(width):
            if index >= total:
                return [0] * total
            groups[index] = group_id
            index += 1
    if index != total:
        return [0] * total
    return groups


def compute_link_bandwidths(
    grid_x: int,
    grid_y: int,
    timing_config: Mapping[str, object],
    chiplet_config: Optional[Mapping[str, Sequence[int]]],
) -> Dict[Tuple[int, int], float]:
    noc_period_s = _parse_time_literal(timing_config.get("noc_clk_period"), default=1e-9)
    nop_period_s = _parse_time_literal(timing_config.get("nop_clk_period"), default=noc_period_s)

    column_groups = build_axis_group_lookup(grid_x, chiplet_config.get("cut_x") if chiplet_config else None)
    row_groups = build_axis_group_lookup(grid_y, chiplet_config.get("cut_y") if chiplet_config else None)

    onchip_bandwidth = 32.0 / noc_period_s
    offchip_bandwidth = 32.0 / nop_period_s

    bandwidths: Dict[Tuple[int, int], float] = {}
    for y in range(grid_y):
        for x in range(grid_x):
            src = xy_to_rid(x, y, grid_x, grid_y)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx = x + dx
                ny = y + dy
                if not (0 <= nx < grid_x and 0 <= ny < grid_y):
                    continue
                dst = xy_to_rid(nx, ny, grid_x, grid_y)
                is_slow = (column_groups[x] != column_groups[nx]) or (row_groups[y] != row_groups[ny])
                bandwidths[(src, dst)] = offchip_bandwidth if is_slow else onchip_bandwidth
    return bandwidths


def _add_node_direction_arrow(
    ax: plt.Axes,
    center_x: float,
    center_y: float,
    dir_x: int,
    dir_y: int,
    *,
    node_size: float,
    channel_width: float,
    perp_offset: float,
    arrow_type: str,
    facecolor: str,
) -> None:
    direction_length = math.hypot(dir_x, dir_y)
    if direction_length == 0:
        return

    if arrow_type not in {"tx", "rx"}:
        return

    dir_unit_x = dir_x / direction_length
    dir_unit_y = dir_y / direction_length
    perp_unit_x = -dir_unit_y
    perp_unit_y = dir_unit_x

    arrow_width_ratio = 0.5
    arrow_length_ratio = 0.1
    wall_offset_ratio = 0.05

    arrow_half_width = (channel_width * arrow_width_ratio) / 2.0
    wall_distance = max(node_size / 2 - node_size * wall_offset_ratio, 0.0)
    arrow_length = min(node_size * arrow_length_ratio, wall_distance)
    if arrow_length <= 0:
        return
    if arrow_type == "tx":
        tip_distance = wall_distance
        base_distance = max(tip_distance - arrow_length, -node_size / 2)
    else:
        base_distance = wall_distance
        tip_distance = max(base_distance - arrow_length, -node_size / 2)

    if dir_x == 0 and dir_y != 0:
        axis_offset_x = perp_offset
        axis_offset_y = 0.0
    elif dir_y == 0 and dir_x != 0:
        axis_offset_x = 0.0
        axis_offset_y = perp_offset
    else:
        axis_offset_x = perp_unit_x * perp_offset
        axis_offset_y = perp_unit_y * perp_offset

    tip_x = center_x + dir_unit_x * tip_distance + axis_offset_x
    tip_y = center_y + dir_unit_y * tip_distance + axis_offset_y
    base_center_x = center_x + dir_unit_x * base_distance + axis_offset_x
    base_center_y = center_y + dir_unit_y * base_distance + axis_offset_y

    vertex_a = (
        base_center_x + perp_unit_x * arrow_half_width,
        base_center_y + perp_unit_y * arrow_half_width,
    )
    vertex_b = (
        base_center_x - perp_unit_x * arrow_half_width,
        base_center_y - perp_unit_y * arrow_half_width,
    )

    arrow = Polygon(
        [vertex_a, vertex_b, (tip_x, tip_y)],
        closed=True,
        facecolor=facecolor,
        edgecolor="none",
        zorder=4,
    )
    ax.add_patch(arrow)


def _add_link_center_arrow(
    ax: plt.Axes,
    cx: float,
    cy: float,
    dir_x: int,
    dir_y: int,
    link_thickness: float,
    arrow_color: str,
) -> None:
    """Draw two small '>>' triangles at the centre of a link segment."""
    dir_len = math.hypot(dir_x, dir_y)
    if dir_len == 0:
        return
    ux = dir_x / dir_len
    uy = dir_y / dir_len
    px = -uy
    py = ux

    half_w = link_thickness * 0.20
    length  = link_thickness * 0.25
    gap     = link_thickness * 0.15   # spacing between the two triangles

    for offset in (-gap / 2 - length / 2, gap / 2 + length / 2):
        ocx = cx + ux * offset
        ocy = cy + uy * offset
        tip = (ocx + ux * length / 2, ocy + uy * length / 2)
        base_cx = ocx - ux * length / 2
        base_cy = ocy - uy * length / 2
        va = (base_cx + px * half_w, base_cy + py * half_w)
        vb = (base_cx - px * half_w, base_cy - py * half_w)
        ax.add_patch(Polygon(
            [va, vb, tip],
            closed=True,
            facecolor=arrow_color,
            edgecolor="none",
            zorder=5,
        ))


def draw_traffic_heatmap(
    link_values: Mapping[Tuple[int, int], float],
    grid_x: int,
    grid_y: int,
    types_by_router: Mapping[int, str],
    options: TrafficPlotOptions,
    colorbar_label: str,
    node_inject_values: Mapping[int, float],
    node_eject_values: Mapping[int, float],
    router_labels: Mapping[int, str] = {},
    fig_ax: Optional[Tuple[plt.Figure, plt.Axes]] = None,
    label_fontsize: Optional[int] = None,
    highlight_bottleneck: bool = True,
    vmax_override: Optional[float] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    if fig_ax is not None:
        fig, ax = fig_ax
    else:
        figure_height = options.figure_width * (grid_y / grid_x) if grid_x > 0 else options.figure_width
        fig, ax = plt.subplots(figsize=(options.figure_width, figure_height))

    node_size = 0.6
    link_thickness = 0.25
    direction_offset = link_thickness * 0.6
    arrow_color = "#707070"

    cmap = matplotlib.colormaps.get(options.colormap, matplotlib.colormaps["YlOrRd"])
    directed_edges = enumerate_directed_edges(grid_x, grid_y)
    values = [link_values.get(edge, 0.0) for edge in directed_edges]
    values.extend(node_inject_values.values())
    values.extend(node_eject_values.values())
    max_value = max(values) if values else 0.0
    if vmax_override is not None and vmax_override > 0:
        norm_vmax = vmax_override
    else:
        norm_vmax = max_value if max_value > 0 else 1.0
    norm = colors.Normalize(vmin=0.0, vmax=norm_vmax)
    zero_color = "#f5f5f5"
    link_arrows: List[Tuple[float, float, int, int]] = []

    if highlight_bottleneck:
        bottleneck_value = max(link_values.values()) if link_values else 0.0
        bottleneck_links = {k for k, v in link_values.items() if v == bottleneck_value and v > 0}
    else:
        bottleneck_links = set()

    for src, dst in directed_edges:
        value = link_values.get((src, dst), 0.0)
        color = cmap(norm(value)) if value > 0 else zero_color

        src_x, src_y = rid_to_xy(src, grid_x, grid_y)
        dst_x, dst_y = rid_to_xy(dst, grid_x, grid_y)

        is_bottleneck = (src, dst) in bottleneck_links

        if src_x == dst_x and abs(src_y - dst_y) == 1:
            y_min = min(src_y, dst_y) + node_size / 2
            height = 1.0 - node_size
            x_center = src_x
            if dst_y > src_y:
                x_center += direction_offset
            else:
                x_center -= direction_offset
            x_min = x_center - link_thickness / 2
            rect = Rectangle(
                (x_min, y_min),
                link_thickness,
                height,
                facecolor=color,
                edgecolor="none",
                linewidth=0,
            )
            if is_bottleneck:
                border = Rectangle(
                    (x_min, y_min), link_thickness, height,
                    facecolor="none", edgecolor="#cc0000", linewidth=1.5, zorder=6,
                )
                ax.add_patch(border)
            dir_x = 0
            dir_y = 1 if dst_y > src_y else -1
            link_cx = x_center
            link_cy = (src_y + dst_y) / 2.0
        elif src_y == dst_y and abs(src_x - dst_x) == 1:
            x_min = min(src_x, dst_x) + node_size / 2
            width = 1.0 - node_size
            y_center = src_y
            if dst_x > src_x:
                y_center -= direction_offset
            else:
                y_center += direction_offset
            y_min = y_center - link_thickness / 2
            rect = Rectangle(
                (x_min, y_min),
                width,
                link_thickness,
                facecolor=color,
                edgecolor="none",
                linewidth=0,
            )
            if is_bottleneck:
                border = Rectangle(
                    (x_min, y_min), width, link_thickness,
                    facecolor="none", edgecolor="#cc0000", linewidth=1.5, zorder=6,
                )
                ax.add_patch(border)
            dir_x = 1 if dst_x > src_x else -1
            dir_y = 0
            link_cx = (src_x + dst_x) / 2.0
            link_cy = y_center
        else:
            continue
        ax.add_patch(rect)
        link_arrows.append((link_cx, link_cy, int(dir_x), int(dir_y)))

    type_colors = {
        "core": "#ffffff",
        "dram": "#bfbfbf",
    }
    # Build physical index maps for label rendering
    core_routers = sorted(rid for rid, t in types_by_router.items() if t.lower() == "core")
    dram_routers = sorted(rid for rid, t in types_by_router.items() if t.lower() == "dram")
    _core_phys = {rid: i for i, rid in enumerate(core_routers)}
    _dram_phys = {rid: i for i, rid in enumerate(dram_routers)}

    def _phys_label(rid: int) -> str:
        t = types_by_router.get(rid, "").lower()
        if t == "core":
            idx = _core_phys.get(rid)
            return f"$C_{{P}}{idx}$" if idx is not None else f"$r_{{{rid}}}$"
        if t == "dram":
            idx = _dram_phys.get(rid)
            return f"$T_{{P}}{idx}$" if idx is not None else f"$r_{{{rid}}}$"
        return f"$r_{{{rid}}}$"

    if label_fontsize is None:
        label_fontsize = max(6, int(options.figure_width / max(grid_x, 1) * 3.5))
    for router_id, comp_type in types_by_router.items():
        x, y = rid_to_xy(router_id, grid_x, grid_y)
        rect = Rectangle(
            (x - node_size / 2, y - node_size / 2),
            node_size,
            node_size,
            facecolor=type_colors.get(comp_type.lower(), "#d3d3d3"),
            edgecolor="#4a4a4a",
            linewidth=0.6,
            zorder=2,
        )
        ax.add_patch(rect)
        placed_label = router_labels.get(router_id)
        if placed_label is not None:
            label = placed_label
            text_color = "#1a1a1a"
        else:
            label = _phys_label(router_id)
            text_color = "#b0b0b0"
        ax.text(
            x, y, label,
            ha="center", va="center",
            fontsize=label_fontsize,
            fontweight="bold" if placed_label is not None else "normal",
            color=text_color,
            zorder=3,
        )

    marker_radius = node_size * 0.22
    cross_half_extent = node_size * 0.22
    cross_linewidth = node_size * 5.0

    for router_id, value in node_inject_values.items():
        if value <= 0:
            continue
        center_x, center_y = rid_to_xy(router_id, grid_x, grid_y)
        color = cmap(norm(value)) if value > 0 else zero_color
        circle = Circle(
            (center_x, center_y),
            radius=marker_radius,
            facecolor=color,
            edgecolor="none",
            zorder=3.5,
        )
        ax.add_patch(circle)

    for router_id, value in node_eject_values.items():
        if value <= 0:
            continue
        center_x, center_y = rid_to_xy(router_id, grid_x, grid_y)
        color = cmap(norm(value)) if value > 0 else zero_color
        line_primary = Line2D(
            [center_x - cross_half_extent, center_x + cross_half_extent],
            [center_y - cross_half_extent, center_y + cross_half_extent],
            linewidth=cross_linewidth,
            color=color,
            solid_capstyle="round",
        )
        line_primary.set_zorder(3.6)
        ax.add_line(line_primary)
        line_secondary = Line2D(
            [center_x - cross_half_extent, center_x + cross_half_extent],
            [center_y + cross_half_extent, center_y - cross_half_extent],
            linewidth=cross_linewidth,
            color=color,
            solid_capstyle="round",
        )
        line_secondary.set_zorder(3.6)
        ax.add_line(line_secondary)

    for link_cx, link_cy, dir_x, dir_y in link_arrows:
        _add_link_center_arrow(
            ax,
            link_cx,
            link_cy,
            dir_x,
            dir_y,
            link_thickness=link_thickness,
            arrow_color=arrow_color,
        )

    ax.set_xlim(-0.5, grid_x - 0.5)
    ax.set_ylim(grid_y - 0.5, -0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])

    # Lay out the grid before placing the colorbar: tight_layout ignores the
    # manually added colorbar axes and would stretch the grid underneath it.
    if fig_ax is None:
        fig.tight_layout()
    # Force a layout pass so we can read the actual rendered axes extent
    # (set_aspect="equal" shrinks the drawn area).
    fig.canvas.draw()
    bbox = ax.get_position()
    cbar_width = 0.015
    cbar_pad = 0.01
    cax = fig.add_axes([
        bbox.x1 + cbar_pad,
        bbox.y0,
        cbar_width,
        bbox.height,
    ])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.ax.set_title(colorbar_label, fontsize=9, pad=6)
    return fig, ax


class TrafficHeatmapPlotter(BasePlotter):
    """Generate NoC traffic heatmaps for Stage 4 simulation logs."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {
            "enabled": True,
            "figure_width": 8.0,
            "colormap": "YlOrRd",
            "metric": "",
            "filter_ids": [],
            "filter_direction": "both",
            "groups": [],
            "output_prefix": "traffic_heatmap",
        }
        config_entry = self.get_plot_config("traffic_heatmap", defaults)
        config_entry = self.merge_legacy_config("vis_traffic_config.json", config_entry)
        self._enabled = bool(config_entry.get("enabled", False))
        self._vmax_override = config_entry.get("vmax")
        self._options = self._build_plot_options(config_entry)
        if not self._enabled:
            return
        self._hardware = self._load_hardware_config()
        self._grid_x = int(self._hardware["grid_config"]["grid_x"])
        self._grid_y = int(self._hardware["grid_config"]["grid_y"])
        mapping_entries = self._hardware.get("component_mapping", [])
        self._types_by_router: Dict[int, str] = {
            int(entry["router_id"]): str(entry.get("type", "core"))
            for entry in mapping_entries
            if isinstance(entry, Mapping) and "router_id" in entry
        }
        self._timing_config = self._hardware.get("timing_config", {})
        self._chiplet_config = self._hardware.get("chiplet_config")
        self._current_metric: Optional[str] = None
        self._current_group: Optional[str] = None
        self._bandwidth_lookup: Optional[Dict[Tuple[int, int], float]] = None
        self._path_cache: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def discover_groups(self) -> List[str]:
        if not self.log_path.exists():
            return []
        return sorted(
            p.name for p in self.log_path.iterdir() if p.is_dir() and p.name.startswith("layer_group_")
        )

    def generate(self):
        if not getattr(self, "_enabled", True):
            print("Traffic heatmap plot disabled via vis_report_config.json (plots.traffic_heatmap.enabled=false).")
            return

        groups = self.discover_groups()
        if not groups:
            print(f"No layer groups found in {self.log_path}")
            return

        if self._options.groups:
            groups = [g for g in groups if g in self._options.groups]
            if not groups:
                print("No layer groups matched traffic plot configuration.")
                return

        metric_list: List[str]
        if self._options.metric:
            metric_list = [self._options.metric]
        else:
            metric_list = list(DEFAULT_METRICS)

        if not self._options.metric and "simulation" in metric_list:
            has_router_logs = False
            for group_id in groups:
                if find_router_logs(self.log_path / group_id):
                    has_router_logs = True
                    break
            if not has_router_logs:
                metric_list.remove("simulation")

        bandwidths: Optional[Dict[Tuple[int, int], float]] = None
        if "analytical" in metric_list:
            bandwidths = compute_link_bandwidths(
                self._grid_x,
                self._grid_y,
                self._timing_config,
                self._chiplet_config,
            )

        self._bandwidth_lookup = bandwidths

        for metric_name in metric_list:
            self._current_metric = metric_name
            for group_id in groups:
                self._current_group = group_id
                try:
                    super().generate()
                except FileNotFoundError as exc:
                    print(f"  - Skipping {group_id}: {exc}")
                except TrafficPlotError as exc:
                    if "no traffic" in str(exc).lower():
                        print(f"  - Skipping {group_id} ({metric_name}): no traffic events found.")
                    else:
                        print(f"  - Failed to generate traffic heatmap for {group_id} ({metric_name}): {exc}")
                except Exception as exc:
                    print(f"  - Unexpected error for {group_id} ({metric_name}): {exc}")

        self._current_metric = None
        self._current_group = None
        self._bandwidth_lookup = None

    def load_data(self) -> Dict[str, object]:
        if not self._current_group:
            raise TrafficPlotError("No active layer group selected for plotting.")

        active_metric = self._current_metric or "traffic"

        group_log_dir = self.log_path / self._current_group
        if not group_log_dir.exists():
            raise FileNotFoundError(f"Log directory not found: {group_log_dir}")

        if active_metric == "simulation":
            return self._load_from_router_logs(group_log_dir, active_metric)

        flow_log_file = group_log_dir / "flowID.csv"
        if flow_log_file.exists():
            return self._load_from_flow_log(flow_log_file, active_metric)

        return self._load_from_router_logs(group_log_dir, active_metric)

    def _load_from_flow_log(self, flow_log_file: Path, active_metric: str) -> Dict[str, object]:
        try:
            df = pd.read_csv(flow_log_file, skipinitialspace=True)
        except Exception as exc:
            raise TrafficPlotError(f"Failed to parse flow log: {flow_log_file}") from exc

        if df.empty:
            raise TrafficPlotError("Flow log contains no traffic data")

        link_bytes: DefaultDict[Tuple[int, int], float] = defaultdict(float)
        inject_bytes: DefaultDict[int, float] = defaultdict(float)
        eject_bytes: DefaultDict[int, float] = defaultdict(float)
        
        # [추가] 링크별 Flow ID 리스트를 저장할 딕셔너리
        link_flow_map: DefaultDict[Tuple[int, int], List[Any]] = defaultdict(list)

        # Flow ID 컬럼 이름 확인 (대소문자 무관하게 flow_id, id, flow 등을 찾음)
        flow_id_col = next((col for col in df.columns if col.lower() in ["flow_id", "id", "flow"]), None)

        for row in df.itertuples(index=False):
            try:
                amount = float(row.amount)
            except (AttributeError, ValueError):
                continue

            if not math.isfinite(amount) or amount <= 0:
                continue

            # Flow ID 가져오기 (컬럼이 없으면 'unknown' 처리하거나 인덱스 사용)
            current_flow_id = getattr(row, flow_id_col) if flow_id_col else "unknown"

            src_candidates = _parse_router_ids(getattr(row, "src", None))
            dst_candidates = _parse_router_ids(getattr(row, "dst", None))
            
            if not src_candidates or not dst_candidates:
                continue

            src = src_candidates[0]
            recorded_inject = False
            handled = False
            
            # 멀티캐스트 처리를 위한 링크 집합 (Tree-based 가정)
            multicast_edges: Set[Tuple[int, int]] = set()

            for dst in dst_candidates:
                include_edge, include_inject, include_eject = self._evaluate_filter(src, dst)
                if not include_edge:
                    continue

                handled = True

                if src != dst:
                    # XY 라우팅 경로 계산 및 집합에 추가 (중복 경로 제거)
                    path_edges = self._get_xy_dor_path(src, dst)
                    multicast_edges.update(path_edges)

                if include_inject and not recorded_inject:
                    inject_bytes[src] += amount
                    recorded_inject = True

                if include_eject:
                    eject_bytes[dst] += amount

            if handled:
                # 수집된 링크들에 대해 트래픽 및 Flow ID 기록
                for edge in multicast_edges:
                    link_bytes[edge] += amount
                    # [추가] 해당 링크에 현재 Flow ID 추가
                    link_flow_map[edge].append(current_flow_id)

        if not link_bytes and not inject_bytes and not eject_bytes:
            raise TrafficPlotError("No traffic data available after filtering")

        # [추가] 수집된 링크별 Flow 정보를 CSV로 저장
        self._save_link_flows_csv(link_flow_map)

        return self._finalize_metric_values(
            link_bytes,
            inject_bytes,
            eject_bytes,
            active_metric,
            last_edge_time=None,
            last_inject_time=None,
            last_eject_time=None,
        )

    def _load_from_router_logs(self, group_log_dir: Path, active_metric: str) -> Dict[str, object]:
        records: List[Dict[str, float]] = []
        router_logs_with_amount = False
        for log_file in find_router_logs(group_log_dir):
            router_id = int(log_file.stem.split("_")[1])
            with log_file.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                if not header:
                    continue
                header = [token.strip() for token in header]
                try:
                    idx_sc_time = header.index("sc_time")
                    idx_from = header.index("from")
                    idx_to = header.index("to")
                    idx_direction = header.index("in_out")
                    idx_flit = header.index("flit_type")
                except ValueError as exc:
                    raise TrafficPlotError(f"Unexpected router log header in {log_file}: missing required columns.") from exc

                flow_idx = None
                flow_column_name: Optional[str] = None
                for candidate in ("flow", "flow_id"):
                    if candidate in header:
                        flow_idx = header.index(candidate)
                        flow_column_name = candidate
                        break

                if flow_idx is None or flow_column_name is None:
                    raise TrafficPlotError(f"Router log {log_file} is missing 'flow' or 'flow_id' column.")

                if flow_column_name == "flow":
                    router_logs_with_amount = True

                max_index = max(idx_sc_time, idx_from, idx_to, idx_direction, idx_flit, flow_idx)

                for row_values in reader:
                    if not row_values or len(row_values) <= max_index:
                        continue
                    row = [token.strip() for token in row_values]
                    try:
                        sc_time = float(row[idx_sc_time])
                        from_router = int(row[idx_from])
                        to_router = int(row[idx_to])
                        direction = int(row[idx_direction])
                        flit_type = int(row[idx_flit])
                    except ValueError:
                        continue

                    flow_amount: Optional[float] = None
                    flow_identifier: Optional[int] = None
                    flow_token = row[flow_idx]
                    if flow_column_name == "flow":
                        try:
                            flow_amount = float(flow_token)
                        except ValueError:
                            continue
                    else:
                        try:
                            flow_identifier = int(float(flow_token))
                        except ValueError:
                            continue

                    records.append(
                        {
                            "sc_time": sc_time,
                            "from_router": from_router,
                            "to_router": to_router,
                            "direction": direction,
                            "flit_type": flit_type,
                            "flow_amount": flow_amount,
                            "flow_id": flow_identifier,
                            "router_id": router_id,
                        }
                    )

        if not records:
            raise TrafficPlotError("No traffic data available")

        df = pd.DataFrame.from_records(records)

        if active_metric != "simulation" and not router_logs_with_amount:
            raise TrafficPlotError(
                "Router logs do not include byte counts. Provide flowID.csv to compute traffic metrics."
            )

        link_bytes: DefaultDict[Tuple[int, int], float] = defaultdict(float)
        inject_bytes: DefaultDict[int, float] = defaultdict(float)
        eject_bytes: DefaultDict[int, float] = defaultdict(float)
        last_edge_time: Dict[Tuple[int, int], float] = {}
        last_inject_time: Dict[int, float] = {}
        last_eject_time: Dict[int, float] = {}

        for row in df.itertuples(index=False):
            src = int(row.from_router)
            dst = int(row.to_router)
            timestamp = float(row.sc_time)
            direction_flag = int(getattr(row, "direction", 1))
            include_edge, include_inject, include_eject = self._evaluate_filter(src, dst)

            flow_amount = getattr(row, "flow_amount", None)
            has_valid_amount = flow_amount is not None and math.isfinite(flow_amount) and flow_amount > 0
            if active_metric != "simulation" and not has_valid_amount:
                # When traffic metrics are requested but router logs only contain flow IDs,
                # rely on the earlier guard to raise an error. Here we simply skip invalid entries.
                continue

            if src == dst:
                if direction_flag == 0 and include_inject:
                    if has_valid_amount:
                        inject_bytes[src] += float(flow_amount)
                    prev = last_inject_time.get(src)
                    if prev is None or timestamp > prev:
                        last_inject_time[src] = timestamp
                    continue
                if direction_flag == 1 and include_eject:
                    if has_valid_amount:
                        eject_bytes[dst] += float(flow_amount)
                    prev = last_eject_time.get(dst)
                    if prev is None or timestamp > prev:
                        last_eject_time[dst] = timestamp
                    continue
                # Unrecognized local-port entry; skip to avoid polluting link data.
                continue

            if not include_edge:
                continue

            if has_valid_amount:
                link_bytes[(src, dst)] += float(flow_amount)
            prev = last_edge_time.get((src, dst))
            if prev is None or timestamp > prev:
                last_edge_time[(src, dst)] = timestamp

        return self._finalize_metric_values(
            link_bytes,
            inject_bytes,
            eject_bytes,
            active_metric,
            last_edge_time=last_edge_time,
            last_inject_time=last_inject_time,
            last_eject_time=last_eject_time,
        )

    def plot(self, data: Mapping[str, object]):
        link_values = data["link_values"]
        inject_values = data["inject_values"]
        eject_values = data["eject_values"]
        label = data["colorbar_label"]
        vmax_override = None
        if self._vmax_override is not None:
            try:
                vmax_override = float(self._vmax_override)
            except (TypeError, ValueError):
                vmax_override = None
        fig, _ = draw_traffic_heatmap(
            link_values,
            self._grid_x,
            self._grid_y,
            self._types_by_router,
            self._options,
            label,
            inject_values,
            eject_values,
            vmax_override=vmax_override,
        )
        return fig

    def save(self, fig: plt.Figure):
        if not self._current_group:
            raise TrafficPlotError("No active group while saving figure.")

        if self._options.metric:
            outfile_name = f"{self._options.output_prefix}_{lg_label(self._current_group)}.png"
        else:
            metric_suffix = self._current_metric or "traffic"
            outfile_name = f"{self._options.output_prefix}_{metric_suffix}_{lg_label(self._current_group)}.png"
        outfile = self.output_path / outfile_name
        fig.savefig(outfile, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  - Saved: {outfile}")

    def _evaluate_filter(self, src: int, dst: int) -> Tuple[bool, bool, bool]:
        filter_ids = self._options.filter_ids
        if not filter_ids:
            return True, True, True

        direction = self._options.filter_direction
        include_src = direction in ("src", "both") and src in filter_ids
        include_dst = False
        if direction in ("dst", "both") and dst in filter_ids:
            include_dst = True
        if direction in ("src", "both") and include_src:
            include_dst = True
        if not include_dst:
            return False, False, False
        include_inject = include_src
        return True, include_inject, True

    def _get_xy_dor_path(self, src: int, dst: int) -> List[Tuple[int, int]]:
        if src == dst:
            return []

        key = (src, dst)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached

        try:
            current_x, current_y = map(int, rid_to_xy(src, self._grid_x, self._grid_y))
            target_x, target_y = map(int, rid_to_xy(dst, self._grid_x, self._grid_y))
        except TrafficPlotError:
            raise

        path: List[Tuple[int, int]] = []
        current_router = src

        if current_x != target_x:
            step_x = 1 if target_x > current_x else -1
            while current_x != target_x:
                next_x = current_x + step_x
                next_router = xy_to_rid(next_x, current_y, self._grid_x, self._grid_y)
                path.append((current_router, next_router))
                current_router = next_router
                current_x = next_x

        if current_y != target_y:
            step_y = 1 if target_y > current_y else -1
            while current_y != target_y:
                next_y = current_y + step_y
                next_router = xy_to_rid(current_x, next_y, self._grid_x, self._grid_y)
                path.append((current_router, next_router))
                current_router = next_router
                current_y = next_y

        self._path_cache[key] = path
        return path

    def _finalize_metric_values(
        self,
        link_bytes: Mapping[Tuple[int, int], float],
        inject_bytes: Mapping[int, float],
        eject_bytes: Mapping[int, float],
        active_metric: str,
        *,
        last_edge_time: Optional[Mapping[Tuple[int, int], float]],
        last_inject_time: Optional[Mapping[int, float]],
        last_eject_time: Optional[Mapping[int, float]],
    ) -> Dict[str, object]:
        if active_metric == "analytical":
            if not self._bandwidth_lookup:
                raise TrafficPlotError("Bandwidth table required for analytical metric")
            link_values: Dict[Tuple[int, int], float] = {}
            for edge, bytes_value in link_bytes.items():
                bw = self._bandwidth_lookup.get(edge) if self._bandwidth_lookup else None
                if not bw or bw <= 0:
                    continue
                link_values[edge] = (bytes_value * (17 / 16) / bw) * 1e9

            noc_period = _parse_time_literal(self._timing_config.get("noc_clk_period"), default=1e-9)
            onchip_bandwidth = 32.0 / noc_period
            node_inject_values = {
                router: (value / onchip_bandwidth) * 1e9
                for router, value in inject_bytes.items()
                if onchip_bandwidth > 0
            }
            node_eject_values = {
                router: (value / onchip_bandwidth) * 1e9
                for router, value in eject_bytes.items()
                if onchip_bandwidth > 0
            }
            label = "Link delay (ns)"
        elif active_metric == "simulation":
            if not last_edge_time or not last_inject_time or not last_eject_time:
                raise TrafficPlotError("Simulation metric requires router logs with timing data")
            link_values = dict(last_edge_time)
            node_inject_values = dict(last_inject_time)
            node_eject_values = dict(last_eject_time)
            label = "Last-flit transmission timestamp (ns)"
        else:
            link_values = dict(link_bytes)
            node_inject_values = dict(inject_bytes)
            node_eject_values = dict(eject_bytes)
            label = "Link traffic (bytes)"

        return {
            "link_values": link_values,
            "inject_values": node_inject_values,
            "eject_values": node_eject_values,
            "colorbar_label": label,
            "group_id": self._current_group,
            "metric": active_metric,
        }

    def _build_plot_options(self, config_data: Mapping[str, object]) -> TrafficPlotOptions:
        figure_width = float(config_data.get("figure_width", 8.0))
        colormap = str(config_data.get("colormap", "YlOrRd"))
        metric_raw = config_data.get("metric")
        metric: Optional[str]
        if metric_raw is None:
            metric = None
        else:
            metric_candidate = str(metric_raw).strip().lower()
            if not metric_candidate:
                metric = None
            elif metric_candidate not in SUPPORTED_METRICS:
                logger.warning(
                    "Unsupported traffic metric '%s'; falling back to 'traffic'. Valid metrics: %s",
                    metric_raw,
                    ", ".join(SUPPORTED_METRICS),
                )
                metric = "traffic"
            else:
                metric = metric_candidate
        filter_ids_raw = config_data.get("filter_id") or config_data.get("filter_ids")
        filter_ids: Set[int] = set()
        if isinstance(filter_ids_raw, Iterable) and not isinstance(filter_ids_raw, (str, bytes)):
            for item in filter_ids_raw:
                try:
                    filter_ids.add(int(item))
                except (TypeError, ValueError):
                    continue
        filter_direction = str(config_data.get("filter_direction", "both")).lower()
        if filter_direction not in {"src", "dst", "both"}:
            filter_direction = "both"

        groups_raw = config_data.get("groups")
        groups: Optional[Set[str]] = None
        if isinstance(groups_raw, Iterable) and not isinstance(groups_raw, (str, bytes)):
            groups = set()
            for item in groups_raw:
                if isinstance(item, int):
                    groups.add(f"layer_group_{item}")
                else:
                    groups.add(str(item))
            if not groups:
                groups = None

        output_prefix = str(config_data.get("output_prefix", "traffic_heatmap"))

        return TrafficPlotOptions(
            figure_width=figure_width,
            colormap=colormap,
            metric=metric,
            filter_ids=frozenset(filter_ids),
            filter_direction=filter_direction,
            groups=groups,
            output_prefix=output_prefix,
        )

    def _load_hardware_config(self) -> Mapping[str, object]:
        hardware_candidates = [
            self.workspace_path / "hardware.json",
            self.workspace_path.parent.parent / "hardware.json",
        ]
        hardware_path = next((p for p in hardware_candidates if p.exists()), None)
        if not hardware_path:
            raise FileNotFoundError(
                f"hardware.json not found. Checked: {', '.join(str(p) for p in hardware_candidates)}"
            )
        with hardware_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    
    def _save_link_flows_csv(self, link_flows: Dict[Tuple[int, int], List[Any]]) -> None:
        """링크별 통과 Flow ID 목록을 CSV 파일로 저장합니다."""
        if not self._current_group:
            return

        # 파일명 생성 (예: traffic_heatmap_link_flows_LG0.csv)
        filename = f"{self._options.output_prefix}_link_flows_{lg_label(self._current_group)}.csv"
        output_path = self.output_path / filename
        
        try:
            with output_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                # 헤더 작성
                writer.writerow(["src_router", "dst_router", "flow_ids", "flow_count"])
                
                # 링크를 Source, Destination 순으로 정렬
                sorted_links = sorted(link_flows.keys())
                
                for src, dst in sorted_links:
                    flows = link_flows[(src, dst)]
                    # Flow ID들을 세미콜론(;)으로 연결하여 하나의 문자열로 저장
                    flows_str = ";".join(str(fid) for fid in flows)
                    writer.writerow([src, dst, flows_str, len(flows)])
            
            print(f"  - Saved link flow analysis: {output_path}")
        except Exception as e:
            logger.error(f"Failed to save link flows CSV: {e}")