"""Per-router port utilization plot.

For each router, reads ``router_<id>_port_stats.csv`` and draws a step-line
chart where the x-axis is time, the y-axis lists the five ports
(Lo, N, E, S, W), and each lane's fill height + colour represents
the aggregate utilization during that time window.

When *target_flows* is specified, the total utilization is shown in grey
and the target flow's contribution is overlaid in blue.

Output goes to  <plots>/port_util/port_util_<lg>_router_<id>.png
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from nettlm_dse.visualization.base_plotter import BasePlotter, find_port_stats, lg_label

logger = logging.getLogger(__name__)

PORT_NAMES = ["Lo", "N", "E", "S", "W"]
_PORT_DISPLAY = {"Lo": "Local", "N": "North", "E": "East", "S": "South", "W": "West"}

# Per-flow breakdown type: port -> [{flow_id: flit_count}, ...] per window
PortFlowDetail = Dict[str, List[Dict[int, int]]]


# ── CSV parsing ──────────────────────────────────────────────────────────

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


def load_port_util_detail(
    csv_path: Path,
) -> Tuple[List[Tuple[int, int]], Dict[str, List[int]], PortFlowDetail]:
    """Load a router port stats CSV with per-flow detail.

    Returns:
        windows: sorted list of (start_ns, end_ns)
        port_flits: port name -> [total_flit_count per window]
        port_flow_detail: port name -> [{flow_id: flit_count}, ...] per window
    """
    windows: List[Tuple[int, int]] = []
    port_flits: Dict[str, List[int]] = {p: [] for p in PORT_NAMES}
    port_flow_detail: PortFlowDetail = {p: [] for p in PORT_NAMES}

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tw = _parse_time_window(row.get("time_window", ""))
            if tw == (0, 0):
                continue
            windows.append(tw)
            for p in PORT_NAMES:
                fmap = _parse_port_cell_flows(row.get(p, ""))
                port_flow_detail[p].append(fmap)
                port_flits[p].append(sum(fmap.values()))

    return windows, port_flits, port_flow_detail


# ── Plotting ─────────────────────────────────────────────────────────────

def _time_scale(t_max_ns: float) -> Tuple[float, str]:
    """Return (divisor, unit_label) for converting ns to a display unit."""
    if t_max_ns >= 1_000_000:
        return 1_000_000.0, "ms"
    if t_max_ns >= 1_000:
        return 1_000.0, "us"
    return 1.0, "ns"


def draw_port_util(
    router_id: int,
    windows: List[Tuple[int, int]],
    port_flits: Dict[str, List[int]],
    clk_ns: float = 1.0,
    component_type: str = "core",
    global_t_max: Optional[float] = None,
    target_flows: Optional[Set[int]] = None,
    port_flow_detail: Optional[PortFlowDetail] = None,
    analytical: bool = False,
) -> plt.Figure:
    """Create a port utilization figure for one router.

    Args:
        target_flows: If given, total utilization is drawn in grey
                      and the target flows' portion is overlaid in blue.
        port_flow_detail: Required when *target_flows* is set.
        analytical: If True, draw a vertical marker per port showing the
                    theoretical end time (total_flits * clk_ns).
    """
    if not windows:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, f"Router {router_id}: no data", ha="center",
                va="center", transform=ax.transAxes, fontsize=12)
        ax.axis("off")
        return fig

    n_windows = len(windows)
    t_max = global_t_max if global_t_max is not None else float(windows[-1][1])
    t_scale, t_unit = _time_scale(t_max)

    # Build utilization matrix (n_ports x n_windows)
    n_ports = len(PORT_NAMES)
    util_matrix = np.zeros((n_ports, n_windows))
    target_util_matrix = np.zeros((n_ports, n_windows))
    for pi, pname in enumerate(PORT_NAMES):
        for wi in range(n_windows):
            duration_ns = windows[wi][1] - windows[wi][0]
            max_flits = duration_ns / clk_ns
            if max_flits > 0:
                util_matrix[pi, wi] = port_flits[pname][wi] / max_flits
                if target_flows and port_flow_detail:
                    fmap = port_flow_detail[pname][wi]
                    target_total = sum(v for k, v in fmap.items()
                                       if k in target_flows)
                    target_util_matrix[pi, wi] = target_total / max_flits

    # Figure sizing
    if global_t_max is not None:
        window_dur = windows[0][1] - windows[0][0]
        n_win_g = int(global_t_max / window_dur) if window_dur > 0 else n_windows
    else:
        n_win_g = n_windows
    fig_w = max(10.0, n_win_g * 0.15 + 3.0)
    fig, ax = plt.subplots(figsize=(min(fig_w, 28), max(3.5, n_ports * 0.7 + 1.5)))

    # Prepare time points (window edges)
    t_pts: List[float] = []
    for w in windows:
        t_pts.append(w[0] / t_scale)
        t_pts.append(w[1] / t_scale)

    cmap = plt.cm.YlOrRd
    norm = Normalize(vmin=0.0, vmax=100.0)

    lane_gap = 0.12
    lane_h = 1.0 - lane_gap
    use_target = bool(target_flows and port_flow_detail)

    for pi, pname in enumerate(PORT_NAMES):
        lane_bottom = pi + 1.0 - lane_gap / 2
        step_y = [lane_bottom - util_matrix[pi, wi] * lane_h
                  for wi in range(n_windows)]
        if use_target:
            target_step_y = [lane_bottom - target_util_matrix[pi, wi] * lane_h
                             for wi in range(n_windows)]

        # Fill per window
        for wi in range(n_windows):
            x0 = t_pts[wi * 2]
            x1 = t_pts[wi * 2 + 1]
            if use_target:
                # Grey for total utilization
                ax.fill_between(
                    [x0, x1], [lane_bottom, lane_bottom],
                    [step_y[wi], step_y[wi]],
                    color="#cccccc", alpha=0.7, zorder=2, edgecolor="none",
                )
                # Blue for target flow portion
                ax.fill_between(
                    [x0, x1], [lane_bottom, lane_bottom],
                    [target_step_y[wi], target_step_y[wi]],
                    color="#0055ff", alpha=0.8, zorder=3, edgecolor="none",
                )
            else:
                color = cmap(norm(util_matrix[pi, wi] * 100.0))
                ax.fill_between(
                    [x0, x1], [lane_bottom, lane_bottom],
                    [step_y[wi], step_y[wi]],
                    color=color, alpha=0.7, zorder=2, edgecolor="none",
                )

        # Step line for total utilization
        line_x: List[float] = []
        line_y_vals: List[float] = []
        for wi in range(n_windows):
            x0 = t_pts[wi * 2]
            x1 = t_pts[wi * 2 + 1]
            if line_x and x0 != line_x[-1]:
                line_x.extend([line_x[-1], x0])
                line_y_vals.extend([lane_bottom, lane_bottom])
            line_x.extend([x0, x1])
            line_y_vals.extend([step_y[wi], step_y[wi]])
        t_end = t_max / t_scale
        if line_x and line_x[-1] < t_end:
            line_x.extend([line_x[-1], t_end])
            line_y_vals.extend([lane_bottom, lane_bottom])
        if line_x:
            line_color = "#888888" if use_target else "#222222"
            ax.plot(line_x, line_y_vals, color=line_color, linewidth=1.0,
                    alpha=0.8, zorder=4)

        # Step line for target flow
        if use_target:
            tgt_line_x: List[float] = []
            tgt_line_y: List[float] = []
            for wi in range(n_windows):
                x0 = t_pts[wi * 2]
                x1 = t_pts[wi * 2 + 1]
                if tgt_line_x and x0 != tgt_line_x[-1]:
                    tgt_line_x.extend([tgt_line_x[-1], x0])
                    tgt_line_y.extend([lane_bottom, lane_bottom])
                tgt_line_x.extend([x0, x1])
                tgt_line_y.extend([target_step_y[wi], target_step_y[wi]])
            if tgt_line_x and tgt_line_x[-1] < t_end:
                tgt_line_x.extend([tgt_line_x[-1], t_end])
                tgt_line_y.extend([lane_bottom, lane_bottom])
            if tgt_line_x:
                ax.plot(tgt_line_x, tgt_line_y, color="#0055ff",
                        linewidth=1.0, alpha=0.9, zorder=5)

    # Colorbar or legend
    if use_target:
        patches = [
            Patch(facecolor="#cccccc", alpha=0.7, label="Total"),
            Patch(facecolor="#0055ff", alpha=0.8,
                  label=f"Flow {','.join(str(f) for f in sorted(target_flows))}"),
        ]
        ax.legend(handles=patches, loc="upper right", fontsize=8,
                  framealpha=0.9)
    else:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02, aspect=20)
        cbar.set_label("Utilization (%)", fontsize=10)

    # Analytical end-time markers
    if analytical:
        for pi, pname in enumerate(PORT_NAMES):
            total_flits = sum(port_flits[pname])
            if total_flits > 0:
                ana_t_ns = total_flits * clk_ns
                ana_x = ana_t_ns / t_scale
                lane_top = pi + lane_gap / 2
                lane_bot = pi + 1.0 - lane_gap / 2
                ax.plot([ana_x, ana_x], [lane_top, lane_bot],
                        color="#0055ff", linewidth=1.5, linestyle="-",
                        alpha=0.9, zorder=6, clip_on=True)
                ax.plot(ana_x, lane_top, marker="v", color="#0055ff",
                        markersize=8, zorder=6, clip_on=False)

    # Lane bottom separator lines
    for pi in range(n_ports):
        ax.axhline(pi + 1.0 - lane_gap / 2, color="#aaaaaa", lw=0.8, zorder=1)

    # Y-axis
    ax.set_yticks([i + 0.5 for i in range(n_ports)])
    ax.set_yticklabels([_PORT_DISPLAY.get(p, p) for p in PORT_NAMES], fontsize=10)
    ax.set_ylim(n_ports, 0)

    # X-axis
    ax.set_xlim(0.0, t_max / t_scale)
    ax.set_xlabel(f"Time ({t_unit})", fontsize=10)

    # Vertical grid — major ticks at every window boundary
    window_dur_scaled = float(windows[0][1] - windows[0][0]) / t_scale
    ax.xaxis.set_major_locator(MultipleLocator(window_dur_scaled))
    ax.xaxis.grid(True, which="major", linestyle="--", linewidth=0.3,
                  color="#888888", zorder=3)

    fig.tight_layout()
    return fig


# ── Public API ────────────────────────────────────────────────────────────

def generate_port_util_plots(
    workspace: Path,
    output_dir: Optional[Path] = None,
    router_ids: Optional[Sequence[int]] = None,
    layer_groups: Optional[Sequence[int]] = None,
    target_flows: Optional[Sequence[int]] = None,
    analytical: bool = False,
) -> List[Path]:
    """Generate port utilization plots for routers in a workspace.

    Args:
        workspace: Workspace directory containing hardware.json.
        output_dir: Override output directory.
        router_ids: If given, only generate for these router IDs.
        layer_groups: If given, only generate for these layer group indices.
        target_flows: If given, highlight these flow IDs in blue over grey.
        analytical: If True, show theoretical end-time markers per port.

    Returns list of saved file paths.
    """
    stage4 = workspace / "stage_4_simulation"
    hw_path = workspace / "hardware.json"
    if not hw_path.exists():
        logger.warning("hardware.json not found: %s", hw_path)
        return []

    with hw_path.open("r", encoding="utf-8") as f:
        hardware = json.load(f)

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
        output_dir = stage4 / "plots" / "port_util"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all log directories
    logs_dir = stage4 / "logs"
    if not logs_dir.exists():
        logger.warning("logs directory not found: %s", logs_dir)
        return []

    target_set: Optional[Set[int]] = set(target_flows) if target_flows else None

    # First pass: load all CSV data and find per-layer-group max time
    RouterEntry = Tuple[str, int, str, float,
                        List[Tuple[int, int]], Dict[str, List[int]],
                        PortFlowDetail]
    router_data: List[RouterEntry] = []
    lg_t_max: Dict[str, float] = {}

    lg_name_set: Optional[set] = None
    if layer_groups is not None:
        lg_name_set = {f"layer_group_{i}" for i in layer_groups}

    for lg_dir in sorted(logs_dir.iterdir()):
        if not lg_dir.is_dir():
            continue
        lg_name = lg_dir.name
        if lg_name_set is not None and lg_name not in lg_name_set:
            continue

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

            windows, port_flits, flow_detail = load_port_util_detail(csv_path)
            if not windows:
                continue

            router_data.append(
                (lg_name, rid, comp_type, clk, windows, port_flits, flow_detail))
            local_max = float(windows[-1][1])
            if local_max > lg_t_max.get(lg_name, 0.0):
                lg_t_max[lg_name] = local_max

    # Second pass: draw figures
    saved: List[Path] = []
    for lg_name, rid, comp_type, clk, windows, port_flits, flow_detail in router_data:
        fig = draw_port_util(
            rid, windows, port_flits, clk, comp_type,
            global_t_max=lg_t_max[lg_name],
            target_flows=target_set,
            port_flow_detail=flow_detail,
            analytical=analytical,
        )
        suffix = ""
        if target_set:
            suffix = "_flow_" + "_".join(str(f) for f in sorted(target_set))
        out_path = output_dir / f"port_util_{lg_label(lg_name)}_router_{rid:03d}{suffix}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    logger.info("Saved %d port utilization figures to %s", len(saved), output_dir)
    return saved


# ── BasePlotter integration ──────────────────────────────────────────────

class PortUtilPlotter(BasePlotter):
    """Generate per-router port utilization plots."""

    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)

    def generate(self):
        output_dir = self.output_path / "port_util"
        saved = generate_port_util_plots(self.workspace_path, output_dir=output_dir)
        if saved:
            print(f"  - Saved {len(saved)} port utilization figures to {output_dir}")
        else:
            print("  - No port utilization figures generated (missing CSV logs?)")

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
        description="Generate per-router port utilization plots.")
    parser.add_argument(
        "--workspace", type=Path, required=True,
        help="Path to the workspace directory.")
    parser.add_argument(
        "--router-id", type=int, nargs="+", default=None,
        help="Router ID(s) to generate. If omitted, all routers are generated.")
    parser.add_argument(
        "--layer-group", type=int, nargs="+", default=None,
        help="Layer group index(es) to generate (e.g. 0 1). If omitted, all.")
    parser.add_argument(
        "--target-flow", type=int, nargs="+", default=None,
        help="Flow ID(s) to highlight. Grey=total, blue=target flow.")
    parser.add_argument(
        "--analytical", action="store_true", default=False,
        help="Show theoretical end-time marker per port (total_flits * clk).")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Override output directory.")
    args = parser.parse_args()

    if not args.workspace.is_dir():
        print(f"Error: workspace not found: {args.workspace}", file=sys.stderr)
        sys.exit(1)

    matplotlib.use("Agg")
    saved = generate_port_util_plots(
        args.workspace,
        output_dir=args.output_dir,
        router_ids=args.router_id,
        layer_groups=args.layer_group,
        target_flows=args.target_flow,
        analytical=args.analytical,
    )
    if saved:
        print(f"Saved {len(saved)} port utilization figure(s):")
        for p in saved:
            print(f"  {p}")
    else:
        print("No port utilization figures generated.")
