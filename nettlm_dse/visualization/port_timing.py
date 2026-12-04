"""Per-router port utilization timing diagram.

For each router, reads ``router_<id>_port_stats.csv`` and draws a timing
diagram where the x-axis is time, the y-axis lists the five ports
(Lo, N, E, S, W), and stacked colored segments show which flows occupied
each port during each time window.  Segment height is normalized by the
maximum possible flits per window (= window_duration_ns / clk_period_ns).

Output goes to  <plots>/port_timing/router_<id>_port_timing.png
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from nettlm_dse.visualization.base_plotter import BasePlotter, find_port_stats, lg_label

logger = logging.getLogger(__name__)

# Port ordering (matches CSV header)
PORT_NAMES = ["Lo", "N", "E", "S", "W"]
_PORT_DISPLAY = {"Lo": "Local", "N": "North", "E": "East", "S": "South", "W": "West"}

# 16 distinguishable base colours
_FLOW_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#bcbd22",
    "#17becf", "#aec7e8", "#ffbb78", "#98df8a",
    "#ff9896", "#c5b0d5", "#c49c94", "#9edae5",
]

# Hatch patterns to distinguish flows sharing the same base colour
_FLOW_HATCHES = ["", "//", "\\\\", "xx", "..", "oo", "++", "**"]


def _flow_style(flow_id: int) -> Tuple[str, str]:
    """Return (colour, hatch) for a flow ID."""
    color = _FLOW_PALETTE[flow_id % len(_FLOW_PALETTE)]
    hatch = _FLOW_HATCHES[(flow_id // len(_FLOW_PALETTE)) % len(_FLOW_HATCHES)]
    return color, hatch


# ── CSV parsing ───────────────────────────────────────────────────────────

def _parse_port_cell_flows(cell: str) -> Dict[int, int]:
    """Parse ``'0:476/247:485'`` → {0: 476, 247: 485}."""
    cell = cell.strip()
    if not cell:
        return {}
    flows: Dict[int, int] = {}
    for entry in cell.split("/"):
        parts = entry.split(":")
        if len(parts) == 2:
            try:
                flows[int(parts[0])] = int(parts[1])
            except ValueError:
                pass
    return flows


def _parse_time_window(tw: str) -> Tuple[int, int]:
    """Parse ``'2000-3000'`` into (start_ns, end_ns)."""
    m = re.match(r"(\d+)-(\d+)", tw.strip())
    if not m:
        return (0, 0)
    return int(m.group(1)), int(m.group(2))


# Per-flow breakdown: port -> list-of-dicts (one per window), each {flow_id: flits}
PortFlowData = Dict[str, List[Dict[int, int]]]


def load_port_stats(csv_path: Path) -> Tuple[List[Tuple[int, int]], PortFlowData]:
    """Load a router port stats CSV with per-flow breakdown.

    Returns:
        windows: sorted list of (start_ns, end_ns)
        port_flows: port name -> [{flow_id: flit_count}, ...] per window
    """
    windows: List[Tuple[int, int]] = []
    port_flows: PortFlowData = {p: [] for p in PORT_NAMES}

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tw = _parse_time_window(row.get("time_window", ""))
            if tw == (0, 0):
                continue
            windows.append(tw)
            for p in PORT_NAMES:
                port_flows[p].append(_parse_port_cell_flows(row.get(p, "")))

    return windows, port_flows


# ── Plotting helpers ─────────────────────────────────────────────────────

def _time_scale(t_max_ns: float) -> Tuple[float, str]:
    """Return (divisor, unit_label) for converting ns to a display unit."""
    if t_max_ns >= 1_000_000:
        return 1_000_000.0, "ms"
    if t_max_ns >= 1_000:
        return 1_000.0, "us"
    return 1.0, "ns"


def _draw_router_on_ax(
    ax: plt.Axes,
    router_id: int,
    windows: List[Tuple[int, int]],
    port_flows: PortFlowData,
    clk_ns: float,
    component_type: str,
    t_scale: float,
    t_unit: str,
    t_max: float,
    *,
    show_legend: bool = True,
    show_xlabel: bool = True,
    compact: bool = False,
) -> None:
    """Render a single router's timing diagram onto *ax*."""
    from matplotlib.ticker import MultipleLocator

    n_ports = len(PORT_NAMES)
    lane_h = 0.8

    for pi, pname in enumerate(PORT_NAMES):
        lane_bottom = pi
        for wi in range(len(windows)):
            ws, we = windows[wi]
            x_left = ws / t_scale
            x_width = (we - ws) / t_scale
            duration_ns = we - ws
            max_flits = duration_ns / clk_ns
            fmap = port_flows[pname][wi]
            if not fmap or max_flits <= 0:
                continue
            y_cursor = 0.0
            for fid in sorted(fmap.keys()):
                frac = fmap[fid] / max_flits
                seg_h = frac * lane_h
                fc, hatch = _flow_style(fid)
                ax.add_patch(Rectangle(
                    (x_left, lane_bottom + (1.0 - lane_h) / 2 + y_cursor),
                    x_width, seg_h,
                    facecolor=fc, hatch=hatch,
                    edgecolor="white" if hatch else "none",
                    linewidth=0.3 if hatch else 0,
                    alpha=0.85, zorder=2,
                ))
                y_cursor += seg_h

    # Horizontal grid
    for pi in range(n_ports + 1):
        ax.axhline(pi, color="#d0d0d0", lw=0.5, zorder=0)

    # Vertical grid every 1000 ns
    ax.xaxis.set_minor_locator(MultipleLocator(1000.0 / t_scale))
    ax.xaxis.grid(True, which="major", linestyle="--", linewidth=0.4, color="#d0d0d0", zorder=0)
    ax.xaxis.grid(True, which="minor", linestyle="--", linewidth=0.4, color="#d0d0d0", zorder=0)

    # Y-axis
    fs = 7 if compact else 10
    ax.set_yticks([i + 0.5 for i in range(n_ports)])
    ax.set_yticklabels([_PORT_DISPLAY.get(p, p) for p in PORT_NAMES], fontsize=fs)
    ax.set_ylim(n_ports, 0)

    # X-axis
    ax.set_xlim(0.0, t_max / t_scale)
    if show_xlabel:
        ax.set_xlabel(f"Time ({t_unit})", fontsize=fs)
    else:
        ax.tick_params(axis="x", labelbottom=False)

    # Title (left-aligned label for compact mode)
    type_tag = component_type.upper() if component_type else ""
    if compact:
        ax.set_ylabel(f"R{router_id}\n({type_tag})", fontsize=7,
                       rotation=0, ha="right", va="center", labelpad=30)
    else:
        ax.set_title(
            f"Router {router_id} ({type_tag})  —  Per-Flow Port Timing\n"
            f"clk = {clk_ns} ns,  window = {windows[0][1] - windows[0][0]} ns,  "
            f"max BW/port = {32 / clk_ns:.0f} GB/s",
            fontsize=11, fontweight="bold", pad=8,
        )

    # Legend
    if show_legend:
        all_flow_ids: set[int] = set()
        for pname in PORT_NAMES:
            for fmap in port_flows[pname]:
                all_flow_ids.update(fmap.keys())
        max_legend = 20
        if len(all_flow_ids) <= max_legend:
            legend_fids = sorted(all_flow_ids)
        else:
            fid_totals: Dict[int, int] = {}
            for pname in PORT_NAMES:
                for fmap in port_flows[pname]:
                    for fid, cnt in fmap.items():
                        fid_totals[fid] = fid_totals.get(fid, 0) + cnt
            legend_fids = sorted(fid_totals, key=lambda f: fid_totals[f],
                                 reverse=True)[:max_legend]
        patches = []
        for fid in legend_fids:
            fc, hatch = _flow_style(fid)
            patches.append(Patch(facecolor=fc, hatch=hatch,
                                 edgecolor="white" if hatch else fc,
                                 label=f"f{fid}"))
        if patches:
            ncol = min(len(patches), 10)
            ax.legend(handles=patches, loc="upper center",
                      bbox_to_anchor=(0.5, -0.12),
                      ncol=ncol, fontsize=7, framealpha=0.9,
                      handlelength=1.2, handleheight=0.9,
                      columnspacing=0.8, labelspacing=0.3)


# ── Single-router figure ─────────────────────────────────────────────────

def draw_port_timing(
    router_id: int,
    windows: List[Tuple[int, int]],
    port_flows: PortFlowData,
    clk_ns: float = 1.0,
    component_type: str = "core",
    global_t_max: Optional[float] = None,
) -> plt.Figure:
    """Create a per-flow timing-diagram figure for one router."""
    if not windows:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, f"Router {router_id}: no data", ha="center",
                va="center", transform=ax.transAxes, fontsize=12)
        ax.axis("off")
        return fig

    n_windows = len(windows)
    t_max = global_t_max if global_t_max is not None else float(windows[-1][1])
    t_scale, t_unit = _time_scale(t_max)

    if global_t_max is not None:
        window_dur = windows[0][1] - windows[0][0]
        n_win_g = int(global_t_max / window_dur) if window_dur > 0 else n_windows
    else:
        n_win_g = n_windows
    fig_w = max(10.0, n_win_g * 0.15 + 3.0)
    n_ports = len(PORT_NAMES)
    fig, ax = plt.subplots(figsize=(min(fig_w, 28), max(3.5, n_ports * 0.7 + 1.5)))

    _draw_router_on_ax(ax, router_id, windows, port_flows,
                       clk_ns, component_type, t_scale, t_unit, t_max)
    fig.tight_layout()
    return fig


# ── Combined figure (2D grid layout) ─────────────────────────────────────

def draw_combined_port_timing(
    router_data: List[Tuple[str, int, str, float,
                            List[Tuple[int, int]], PortFlowData]],
    global_t_max: float,
    grid_x: int = 8,
    grid_y: int = 6,
) -> plt.Figure:
    """Create one figure with routers arranged by their physical grid position.

    Each subplot is placed at (x, y) where x = rid % grid_x, y = rid // grid_x.
    """
    if not router_data:
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.text(0.5, 0.5, "No router data", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
        ax.axis("off")
        return fig

    t_scale, t_unit = _time_scale(global_t_max)

    # Index router data by router_id
    data_by_rid: Dict[int, Tuple[str, int, str, float,
                                  List[Tuple[int, int]], PortFlowData]] = {}
    for entry in router_data:
        data_by_rid[entry[1]] = entry

    cell_w = 3.5   # inches per grid column
    cell_h = 1.8   # inches per grid row
    fig, axes = plt.subplots(
        grid_y, grid_x,
        figsize=(grid_x * cell_w, grid_y * cell_h + 1.0),
        sharex=True, sharey=True,
    )

    for gy in range(grid_y):
        for gx in range(grid_x):
            ax = axes[gy][gx]
            rid = gy * grid_x + gx
            is_bottom = (gy == grid_y - 1)
            is_left = (gx == 0)

            if rid in data_by_rid:
                _, _, comp_type, clk, windows, port_flows = data_by_rid[rid]
                _draw_router_on_ax(
                    ax, rid, windows, port_flows,
                    clk, comp_type, t_scale, t_unit, global_t_max,
                    show_legend=False, show_xlabel=is_bottom, compact=True,
                )
            else:
                # Empty cell — no data for this router
                ax.set_xlim(0.0, global_t_max / t_scale)
                ax.set_ylim(len(PORT_NAMES), 0)
                ax.text(0.5, 0.5, f"R{rid}\nno data", ha="center",
                        va="center", transform=ax.transAxes,
                        fontsize=6, color="#999")

            # Router ID label at top-left of each cell
            type_tag = data_by_rid[rid][2].upper() if rid in data_by_rid else "?"
            ax.set_title(f"R{rid} ({type_tag})", fontsize=6, pad=2)

            # Only show y-tick labels on leftmost column
            if not is_left:
                ax.set_yticklabels([])
            else:
                ax.set_yticks([i + 0.5 for i in range(len(PORT_NAMES))])
                ax.set_yticklabels(
                    [_PORT_DISPLAY.get(p, p) for p in PORT_NAMES], fontsize=5)

            # Only show x-tick labels on bottom row
            if not is_bottom:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.tick_params(axis="x", labelsize=5)

    fig.suptitle("All Routers — Per-Flow Port Timing  (Grid Layout)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.subplots_adjust(hspace=0.35, wspace=0.15)
    return fig


# ── Public API ────────────────────────────────────────────────────────────

def generate_port_timing_plots(
    workspace: Path,
    output_dir: Optional[Path] = None,
    router_ids: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Generate port timing diagrams for routers in a workspace.

    Args:
        workspace: Workspace directory containing hardware.json.
        output_dir: Override output directory.
        router_ids: If given, only generate for these router IDs.

    Returns list of saved file paths.
    """
    stage4 = workspace / "stage_4_simulation"
    hw_path = workspace / "hardware.json"
    if not hw_path.exists():
        logger.warning("hardware.json not found: %s", hw_path)
        return []

    with hw_path.open("r", encoding="utf-8") as f:
        hardware = json.load(f)

    # Grid dimensions
    grid_cfg = hardware.get("grid_config", {})
    grid_x = int(grid_cfg.get("grid_x", 8))
    grid_y = int(grid_cfg.get("grid_y", 6))

    # Clock periods
    timing = hardware.get("timing_config", {})
    noc_clk = float(timing.get("noc_clk_period", "1ns").replace("ns", ""))
    dram_clk = float(timing.get("dram_clk_period", "1ns").replace("ns", ""))

    # Component type map
    types_by_router: Dict[int, str] = {}
    for e in hardware.get("component_mapping", []):
        if isinstance(e, dict) and "router_id" in e:
            types_by_router[int(e["router_id"])] = str(e.get("type", "core"))

    if output_dir is None:
        output_dir = stage4 / "plots" / "port_timing"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all log directories (one per layer_group)
    logs_dir = stage4 / "logs"
    if not logs_dir.exists():
        logger.warning("logs directory not found: %s", logs_dir)
        return []

    # First pass: load all CSV data and find global max time
    # Each entry: (lg_name, rid, comp_type, clk, windows, port_flows)
    router_data: List[Tuple[str, int, str, float,
                            List[Tuple[int, int]], PortFlowData]] = []
    global_t_max = 0.0

    for lg_dir in sorted(logs_dir.iterdir()):
        if not lg_dir.is_dir():
            continue
        lg_name = lg_dir.name

        csv_files = find_port_stats(lg_dir)
        for csv_path in csv_files:
            m = re.search(r"router_(\d+)_port_stats\.csv", csv_path.name)
            if not m:
                continue
            rid = int(m.group(1))
            if router_ids is not None and rid not in set(router_ids):
                continue

            comp_type = types_by_router.get(rid, "core")
            clk = dram_clk if comp_type == "dram" else noc_clk

            windows, port_flows = load_port_stats(csv_path)
            if not windows:
                continue

            router_data.append((lg_name, rid, comp_type, clk, windows, port_flows))
            local_max = float(windows[-1][1])
            if local_max > global_t_max:
                global_t_max = local_max

    # Second pass: draw individual figures with unified x-axis
    saved: List[Path] = []
    for lg_name, rid, comp_type, clk, windows, port_flows in router_data:
        fig = draw_port_timing(
            rid, windows, port_flows, clk, comp_type,
            global_t_max=global_t_max,
        )
        out_path = output_dir / f"port_timing_{lg_label(lg_name)}_router_{rid:03d}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    # Combined figure with all routers stacked
    if router_data:
        # Group by layer_group
        lg_groups: Dict[str, List[Tuple[str, int, str, float,
                                        List[Tuple[int, int]], PortFlowData]]] = {}
        for entry in router_data:
            lg_groups.setdefault(entry[0], []).append(entry)

        for lg_name, lg_entries in lg_groups.items():
            fig = draw_combined_port_timing(lg_entries, global_t_max,
                                               grid_x=grid_x, grid_y=grid_y)
            out_path = output_dir / f"port_timing_{lg_label(lg_name)}_combined.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_path)

    logger.info("Saved %d port timing figures to %s", len(saved), output_dir)
    return saved


# ── BasePlotter integration ──────────────────────────────────────────────

class PortTimingPlotter(BasePlotter):
    """Generate per-router port utilization timing diagrams."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)

    def generate(self):
        output_dir = self.output_path / "port_timing"
        saved = generate_port_timing_plots(self.workspace_path, output_dir=output_dir)
        if saved:
            print(f"  - Saved {len(saved)} port timing figures to {output_dir}")
        else:
            print("  - No port timing figures generated (missing CSV logs?)")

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
        description="Generate per-router port utilization timing diagrams.")
    parser.add_argument(
        "--workspace", type=Path, required=True,
        help="Path to the workspace directory.")
    parser.add_argument(
        "--router-id", type=int, nargs="+", default=None,
        help="Router ID(s) to generate. If omitted, all routers are generated.")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Override output directory.")
    args = parser.parse_args()

    if not args.workspace.is_dir():
        print(f"Error: workspace not found: {args.workspace}", file=sys.stderr)
        sys.exit(1)

    matplotlib.use("Agg")
    saved = generate_port_timing_plots(
        args.workspace,
        output_dir=args.output_dir,
        router_ids=args.router_id,
    )
    if saved:
        print(f"Saved {len(saved)} port timing figure(s):")
        for p in saved:
            print(f"  {p}")
    else:
        print("No port timing figures generated.")
