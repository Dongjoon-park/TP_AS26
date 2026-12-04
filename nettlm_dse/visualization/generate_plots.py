import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Type


# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nettlm_dse.visualization.average_latency import AverageLatencyPlotter
from nettlm_dse.visualization.base_plotter import BasePlotter
from nettlm_dse.visualization.conflict_heatmap import ConflictHeatmapPlotter
from nettlm_dse.visualization.flow_bandwidth import FlowBandwidthPlotter
from nettlm_dse.visualization.flow_path import FlowPathPlotter
from nettlm_dse.visualization.layer_mapping import LayerMappingPlotter
from nettlm_dse.visualization.moving_average import MovingAveragePlotter
from nettlm_dse.visualization.partition import PartitionPlotter
from nettlm_dse.visualization.port_timing import PortTimingPlotter
from nettlm_dse.visualization.roofline import RooflinePlotter
from nettlm_dse.visualization.time_breakdown import TimeBreakdownPlotter
from nettlm_dse.visualization.traffic_heatmap import TrafficHeatmapPlotter


PLOTTERS = {
    "roofline": RooflinePlotter,
    "time_breakdown": TimeBreakdownPlotter,
    "traffic_heatmap": TrafficHeatmapPlotter,
    "conflict_heatmap": ConflictHeatmapPlotter,
    "layer_mapping": LayerMappingPlotter,
    "average_latency": AverageLatencyPlotter,
    "moving_average": MovingAveragePlotter,
    "partition": PartitionPlotter,
    "flow_path": FlowPathPlotter,
    "flow_bandwidth": FlowBandwidthPlotter,
    "port_timing": PortTimingPlotter,
}

# Plotters that are excluded from default runs (only run with explicit --plot-type)
ON_DEMAND_ONLY = {"flow_path", "port_timing", "partition", "conflict_heatmap", "flow_bandwidth"}


def load_vis_config(workspace: Path) -> dict:
    """
    Load visualization configuration from workspace.

    Args:
        workspace: Workspace path

    Returns:
        Dict with visualization config, or empty dict if not found
    """
    primary = workspace / "stage_4_simulation" / "vis_report_config.json"
    fallback = workspace / "vis_report_config.json"
    for config_path in (primary, fallback):
        if config_path.exists():
            try:
                with config_path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️  Warning: Failed to load config from {config_path}: {e}")
    return {}


def _get_plot_config_entry(config: dict, plot_type: str) -> Optional[dict]:
    """Return the config section for a plot (supports old + new formats)."""
    if not isinstance(config, dict):
        return None

    plots = config.get("plots")
    if isinstance(plots, dict):
        entry = plots.get(plot_type)
        if isinstance(entry, dict):
            return entry

    entry = config.get(plot_type)
    if isinstance(entry, dict):
        return entry

    return None


def is_plot_enabled(config: dict, plot_type: str) -> bool:
    """
    Check if a plot type is enabled in the configuration.

    Args:
        config: Visualization configuration dict
        plot_type: Name of the plot type

    Returns:
        True if enabled (or no config found), False if explicitly disabled
    """
    if not config:
        return True  # No config means all enabled
    plot_config = _get_plot_config_entry(config, plot_type)
    if not plot_config:
        return True
    return bool(plot_config.get("enabled", True))


def run_plotter(
    plotter_class: Type[BasePlotter], workspace: Path, plot_type: str
) -> tuple[str, bool, str]:
    """
    Run a single plotter in a separate process.

    Args:
        plotter_class: Plotter class to instantiate
        workspace: Workspace path
        plot_type: Name of the plot type for logging

    Returns:
        Tuple of (plot_type, success, error_message)
    """
    try:
        plotter = plotter_class(workspace)
        plotter.generate()
        return (plot_type, True, "")
    except Exception as e:
        return (plot_type, False, str(e))


def main():
    parser = argparse.ArgumentParser(
        description="Generate plots from simulation results.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "--plot-type traffic_heatmap usage:\n"
            '  "metric": "traffic" | "analytical" | "simulation" in vis_report_config.json\n'
            "  (blank = all three; simulation only when router logs exist)\n"
            "  node markers: filled o = local injection (local port → router), "
            "thick x = local ejection (router → local port)\n"
        ),
    )
    parser.add_argument(
        "--workspace", type=Path, required=True, help="Path to the workspace directory."
    )
    parser.add_argument(
        "--plot-type",
        type=str,
        nargs="*",
        choices=PLOTTERS.keys(),
        help="Type(s) of plot to generate. If omitted, all plots are generated.",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        default=True,
        help="Generate plots in parallel using multiple processes (default: True).",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Generate plots sequentially (overrides --parallel).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes for parallel execution (default: number of plotters).",
    )
    args = parser.parse_args()

    if not args.workspace.is_dir():
        print(f"Error: Workspace directory not found at {args.workspace}")
        return

    # Load visualization config to check enabled flags
    vis_config = load_vis_config(args.workspace)

    # Filter plot types based on config and command-line args
    if args.plot_type:
        # User specified specific plot types
        plot_types_to_run = args.plot_type
    else:
        # No specific types requested, run all enabled plots (excluding on-demand-only)
        plot_types_to_run = [
            plot_type for plot_type in PLOTTERS
            if plot_type not in ON_DEMAND_ONLY and is_plot_enabled(vis_config, plot_type)
        ]

    # Show which plots are disabled (if any)
    if vis_config:
        disabled_plots = [
            plot_type for plot_type in PLOTTERS if not is_plot_enabled(vis_config, plot_type)
        ]
        if disabled_plots:
            print(f"⏭️  Skipping disabled plots: {', '.join(disabled_plots)}")

    if not plot_types_to_run:
        print("⚠️  No plots to generate (all disabled in config)")
        return

    # Determine execution mode: sequential flag overrides default parallel behavior
    use_parallel = args.parallel and not args.sequential

    if use_parallel:
        # Parallel execution
        max_workers = args.workers if args.workers else len(plot_types_to_run)
        print(f"🚀 Generating plots in parallel with {max_workers} workers...")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all plotting tasks
            future_to_plot = {
                executor.submit(
                    run_plotter, PLOTTERS[plot_type], args.workspace, plot_type
                ): plot_type
                for plot_type in plot_types_to_run
            }

            # Collect results as they complete
            for future in as_completed(future_to_plot):
                plot_type, success, error_msg = future.result()
                if success:
                    print(f"✅ {plot_type} completed")
                else:
                    print(f"❌ {plot_type} failed: {error_msg}")
    else:
        # Sequential execution (original behavior)
        for plot_type in plot_types_to_run:
            print(f"--- Generating {plot_type} plot(s) ---")
            plotter_class = PLOTTERS[plot_type]
            plotter = plotter_class(args.workspace)
            plotter.generate()


if __name__ == "__main__":
    main()
