"""Per-flow actual vs theoretical transmission time bar chart.

For each flow in ``flowID.csv``, computes:
  * **Actual time** – ``t_last_eject_ns - t_first_inject_ns`` from CSV columns.
  * **Theoretical time** – ``ceil(amount / flit_width_byte) * clk_period_ns``,
    i.e. the time needed to serialise the payload over a single contention-free
    link.

Output: ``<plots>/flow_bw_LG<i>.png``
"""

from __future__ import annotations

import csv
import json
import logging
import re
from math import ceil
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label

logger = logging.getLogger(__name__)

FLIT_WIDTH_BYTE = 32


# ── data types ───────────────────────────────────────────────────────────────

class FlowRecord(NamedTuple):
    flow_id: int
    src: int
    dst: str          # "24" or "17/18/19"
    tensor: str
    amount: int
    t_actual_ns: float
    t_theoretical_ns: float
    src_type: str      # "core" | "dram"


# ── helpers ──────────────────────────────────────────────────────────────────

def _parse_time_str(s: str) -> float:
    """Parse a time string like ``'1ns'`` or ``'3.33ns'`` to nanoseconds."""
    s = s.strip().lower()
    m = re.match(r"^([0-9.]+)\s*(ns|us|ms|s)$", s)
    if not m:
        return 1.0
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "us":
        val *= 1_000
    elif unit == "ms":
        val *= 1_000_000
    elif unit == "s":
        val *= 1_000_000_000
    return val


def _time_scale(t_max_ns: float) -> Tuple[float, str]:
    if t_max_ns >= 1_000_000:
        return 1_000_000.0, "ms"
    if t_max_ns >= 1_000:
        return 1_000.0, "\u03bcs"
    return 1.0, "ns"


def _build_component_map(hardware: dict) -> Dict[int, str]:
    """router_id -> 'core' | 'dram'"""
    return {
        int(m["router_id"]): m["type"]
        for m in hardware.get("component_mapping", [])
    }


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    """Read a CSV file and return a list of row dicts."""
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        return list(reader)


# ── data loading ─────────────────────────────────────────────────────────────

def load_flow_timing(
    group_log_path: Path,
    hardware: dict,
) -> List[FlowRecord]:
    """Return a list of FlowRecord with actual and theoretical times."""

    flowid_csv = group_log_path / "flowID.csv"
    if not flowid_csv.exists():
        raise FileNotFoundError(f"{flowid_csv} not found")

    flow_rows = _read_csv_rows(flowid_csv)

    timing = hardware.get("timing_config", {})
    noc_clk_ns = _parse_time_str(timing.get("noc_clk_period", "1ns"))
    dram_clk_ns = _parse_time_str(timing.get("dram_clk_period", "1ns"))
    comp_map = _build_component_map(hardware)

    results: List[FlowRecord] = []

    for frow in flow_rows:
        fid = int(frow["flow_id"])
        src = int(frow["src"])
        dst_str = frow["dst"].strip()
        tensor = frow["tensor"].strip()
        amount = int(frow["amount"])

        t_first = float(frow["t_first_inject_ns"])
        t_last = float(frow["t_last_eject_ns"])
        t_actual = t_last - t_first

        s_type = comp_map.get(src, "core")
        clk_ns = dram_clk_ns if s_type == "dram" else noc_clk_ns

        n_flits = ceil(amount / FLIT_WIDTH_BYTE)
        t_theory = n_flits * clk_ns

        results.append(FlowRecord(
            flow_id=fid, src=src, dst=dst_str, tensor=tensor, amount=amount,
            t_actual_ns=t_actual, t_theoretical_ns=t_theory, src_type=s_type,
        ))

    results.sort(key=lambda r: r.t_actual_ns, reverse=True)
    return results


# ── plotting ─────────────────────────────────────────────────────────────────

def draw_flow_bandwidth(
    records: List[FlowRecord],
    layer_group_name: str = "",
    xmax_override: Optional[float] = None,
) -> plt.Figure:
    """Draw vertical overlapping bar chart: actual (back) vs theoretical (front)."""

    n_flows = len(records)
    fig_w = max(10.0, n_flows * 0.35 + 2)
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    x = np.arange(n_flows)

    t_actual_arr = np.array([r.t_actual_ns for r in records])
    t_theory_arr = np.array([r.t_theoretical_ns for r in records])

    t_max_ns = max(t_actual_arr.max(), t_theory_arr.max()) if n_flows else 1.0

    # Choose the unit scale from the (possibly overridden) axis limit so both
    # binaries render in the same unit and share the same time-axis extent.
    limit_ns = xmax_override if (xmax_override is not None and xmax_override > 0) else t_max_ns
    t_scale, t_unit = _time_scale(limit_ns)

    t_actual = t_actual_arr / t_scale
    t_theory = t_theory_arr / t_scale

    bar_w = 0.7

    # Actual time behind (drawn first, always >= theoretical)
    ax.bar(x, t_actual, width=bar_w, color="#4c72b0", alpha=0.85, label="Actual")
    # Theoretical time in front (drawn on top, shorter bar)
    ax.bar(x, t_theory, width=bar_w, color="#dd8452", alpha=0.85, label="Theoretical")

    ax.set_xticks(x)
    ax.set_xticklabels([f"F{r.flow_id}" for r in records], fontsize=7, rotation=90)
    ax.set_xlabel("Flow ID", fontsize=10)
    ax.set_ylabel(f"Transmission Time ({t_unit})", fontsize=10)
    ax.set_title(
        f"Per-Flow Transmission Time: Actual vs Theoretical"
        + (f"  [{lg_label(layer_group_name)}]" if layer_group_name else ""),
        fontsize=12,
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.4, color="#d0d0d0")

    if xmax_override is not None and xmax_override > 0:
        ax.set_ylim(0, xmax_override / t_scale)

    fig.tight_layout()
    return fig


# ── BasePlotter integration ──────────────────────────────────────────────────

class FlowBandwidthPlotter(BasePlotter):
    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {"enabled": True}
        config_entry = self.get_plot_config("flow_bandwidth", defaults)
        self._enabled = bool(config_entry.get("enabled", True))
        self._xmax_override = config_entry.get("xmax")

    def _discover_groups(self) -> List[str]:
        if not self.log_path.exists():
            return []
        return sorted(
            p.name for p in self.log_path.iterdir()
            if p.is_dir() and p.name.startswith("layer_group_")
        )

    def _load_hardware(self) -> dict:
        for candidate in [
            self.workspace_path / "hardware.json",
            self.workspace_path / "stage_4_simulation" / "hardware.json",
        ]:
            if candidate.exists():
                with candidate.open("r", encoding="utf-8") as f:
                    return json.load(f)
        return {}

    def generate(self):
        if not self._enabled:
            print("Flow bandwidth plot disabled.")
            return

        groups = self._discover_groups()
        if not groups:
            print(f"No layer groups found in {self.log_path}")
            return

        hardware = self._load_hardware()

        xmax_override = None
        if self._xmax_override is not None:
            try:
                xmax_override = float(self._xmax_override)
            except (TypeError, ValueError):
                xmax_override = None

        for gname in groups:
            try:
                records = load_flow_timing(self.log_path / gname, hardware)
                if not records:
                    print(f"  Skipped {gname} (empty)")
                    continue
                fig = draw_flow_bandwidth(records, gname, xmax_override=xmax_override)
                outfile = self.output_path / f"flow_bw_{lg_label(gname)}.png"
                fig.savefig(outfile, dpi=200)
                plt.close(fig)
                print(f"  Saved {outfile}")
            except Exception as e:
                print(f"  Error for {gname}: {e}")

    # Required by ABC but we use generate() override
    def load_data(self):
        return None

    def plot(self, data):
        return None

    def save(self, fig):
        pass


# ── standalone CLI ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    matplotlib.use("Agg")

    parser = argparse.ArgumentParser(description="Flow bandwidth bar chart")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--group", type=str, default=None,
                        help="Specific layer group (e.g. layer_group_0)")
    args = parser.parse_args()

    plotter = FlowBandwidthPlotter(args.workspace)
    if args.group:
        hw = plotter._load_hardware()
        log_dir = plotter.log_path / args.group
        records = load_flow_timing(log_dir, hw)
        fig = draw_flow_bandwidth(records, args.group)
        out = plotter.output_path / f"flow_bw_{lg_label(args.group)}.png"
        fig.savefig(out, dpi=200)
        print(f"Saved {out}")
    else:
        plotter.generate()
