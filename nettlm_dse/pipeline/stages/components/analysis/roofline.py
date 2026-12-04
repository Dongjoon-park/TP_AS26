"""
Roofline Model Analyzer for Stage 4 post-processing.

Generates roofline plots from simulation CSV files.
Based on analysis/roofline_plot.py with workspace integration.
"""

import logging
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nettlm_dse.visualization.base_plotter import lg_label


# Use non-GUI backend for server environments
matplotlib.use("Agg")


logger = logging.getLogger(__name__)


class RooflineAnalyzer:
    """Generate roofline model plots from simulation data."""

    def __init__(
        self,
        peak_mac_per_cycle: int = 1024,
        frequency_hz: float = 1e9,
        bandwidth_Bps: float = 32e9,
    ):
        """
        Initialize roofline analyzer.

        Args:
            peak_mac_per_cycle: Peak MAC operations per cycle
            frequency_hz: Clock frequency in Hz
            bandwidth_Bps: Memory bandwidth in bytes per second
        """
        self.peak_mac_per_cycle = peak_mac_per_cycle
        self.frequency_hz = frequency_hz
        self.bandwidth_Bps = bandwidth_Bps

        # Derived values
        self.peak_compute = peak_mac_per_cycle * frequency_hz * 2  # MAC = 2 ops
        self.ridge_oi = self.peak_compute / bandwidth_Bps

        logger.info("RooflineAnalyzer initialized:")
        logger.info(f"  Peak compute: {self.peak_compute / 1e12:.2f} TFLOPS")
        logger.info(f"  Bandwidth: {bandwidth_Bps / 1e9:.1f} GB/s")
        logger.info(f"  Ridge point OI: {self.ridge_oi:.2f}")

    def analyze_group(
        self,
        log_dir: Path,
        output_path: Path,
        group_id: str,
    ) -> Tuple[Path, pd.DataFrame]:
        """
        Analyze single layer group and generate roofline plot.

        Args:
            log_dir: Directory containing CSV files (e.g., logs/layer_group_0/)
            output_path: Output path for plot (e.g., analysis/visualizations/roofline_LG0.png)
            group_id: Group identifier for title

        Returns:
            Tuple of (plot_path, dataframe with metrics)
        """
        log_dir = Path(log_dir)
        allocation_csv = log_dir / "allocation.csv"
        execution_csv = log_dir / "execution_time.csv"

        if not allocation_csv.exists():
            raise FileNotFoundError(f"allocation.csv not found in {log_dir}")
        if not execution_csv.exists():
            raise FileNotFoundError(f"execution_time.csv not found in {log_dir}")

        logger.info(f"Analyzing {group_id}...")

        # Load and merge data
        df = self._load_and_merge_csv(allocation_csv, execution_csv)

        # Compute derived metrics
        df = self._compute_metrics(df)

        # Generate plot
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._plot_roofline(df, output_path, group_id)

        logger.info(f"Roofline plot saved to {output_path}")
        return output_path, df

    def _load_and_merge_csv(self, allocation_csv: Path, execution_csv: Path) -> pd.DataFrame:
        """Load and merge allocation and execution CSV files."""
        df_alloc = pd.read_csv(allocation_csv)
        df_time = pd.read_csv(execution_csv, na_values=["NA", "NaN", ""])

        # Merge on common keys
        key_cols = ["component_name", "component_type", "router_id", "pass_index"]
        df = pd.merge(df_alloc, df_time, on=key_cols, how="inner")

        logger.debug(f"Merged {len(df)} records from CSV files")
        return df

    def _compute_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute operational intensity and performance metrics."""
        # Total bytes transferred
        df["total_bytes"] = df["total_load_bytes"] + df["total_store_bytes"]

        # Total operations (MAC count * 2 for multiply-add)
        df["num_ops"] = df["compute_mac_count"] * 2

        # Operational Intensity (ops per byte)
        df["OI"] = df["num_ops"] / df["total_bytes"].replace(0, np.nan)

        # Execution time = max(load, compute, store) in nanoseconds
        df["exec_time_ns"] = df[
            ["load_complete_ns", "compute_complete_ns", "store_complete_ns"]
        ].max(axis=1)
        df["exec_time_s"] = df["exec_time_ns"] * 1e-9

        # Achieved performance (ops per second)
        df["Perf"] = df["num_ops"] / df["exec_time_s"].replace(0, np.nan)

        # Filter out invalid entries
        valid_mask = df["OI"].notna() & df["Perf"].notna() & (df["Perf"] > 0) & (df["num_ops"] > 0)
        df_valid = df[valid_mask].copy()

        logger.debug(f"Computed metrics: {len(df_valid)} valid entries out of {len(df)}")
        return df_valid

    def _plot_roofline(self, df: pd.DataFrame, output_path: Path, group_id: str) -> None:
        """Generate roofline plot."""
        # Generate roofline curve
        x = np.logspace(-2, 4, 1000)
        y_bandwidth = self.bandwidth_Bps * x
        y_compute = np.full_like(x, self.peak_compute)
        y_roof = np.minimum(y_bandwidth, y_compute)

        # Create plot
        plt.figure(figsize=(10, 7))

        # Plot roofline
        plt.loglog(x, y_roof, "k-", linewidth=3, label="Roofline", zorder=1)
        plt.loglog(
            x,
            y_bandwidth,
            "k--",
            linewidth=1.5,
            alpha=0.7,
            label=f"Bandwidth limit ({self.bandwidth_Bps / 1e9:.0f} GB/s)",
        )
        plt.loglog(
            x,
            y_compute,
            "k--",
            linewidth=1.5,
            alpha=0.7,
            label=f"Compute limit ({self.peak_mac_per_cycle} MAC/cycle @ {self.frequency_hz / 1e9:.0f} GHz)",
        )

        # Plot data points by compute node
        unique_ops = df["compute_node"].dropna().unique()
        unique_count = len(unique_ops)

        if unique_count > 0:
            cmap = cm.get_cmap("rainbow", unique_count)
            colors = [cmap(i) for i in range(unique_count)]
            color_map = dict(zip(unique_ops, colors))

            for op in unique_ops:
                subset = df[df["compute_node"] == op]
                plt.scatter(
                    subset["OI"],
                    subset["Perf"],
                    color=color_map[op],
                    edgecolors="black",
                    linewidths=0.5,
                    s=100,
                    alpha=0.7,
                    label=op,
                    zorder=5,
                )

        # Labels and formatting
        plt.xlabel("Operational Intensity (Operations per Byte)", fontsize=12)
        plt.ylabel("Performance (Operations per Second)", fontsize=12)
        plt.title(f"Roofline Model - {lg_label(group_id)}", fontsize=14, fontweight="bold")
        plt.grid(True, which="both", linestyle=":", alpha=0.5)
        plt.legend(fontsize=9, loc="best")
        plt.tight_layout()

        # Save plot
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close()

    def analyze_all_groups(
        self, logs_dir: Path, output_dir: Path
    ) -> Dict[str, Tuple[Path, pd.DataFrame]]:
        """
        Analyze all layer groups in the logs directory.

        Args:
            logs_dir: Base logs directory (e.g., stage_4_simulation/logs/)
            output_dir: Output directory for plots (e.g., stage_4_simulation/analysis/visualizations/)

        Returns:
            Dictionary mapping group_id to (plot_path, dataframe)
        """
        logs_dir = Path(logs_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Find all group directories
        group_dirs = sorted(logs_dir.glob("layer_group_*"))
        if not group_dirs:
            logger.warning(f"No layer_group_* directories found in {logs_dir}")
            return {}

        results = {}
        for group_dir in group_dirs:
            group_id = group_dir.name
            output_path = output_dir / f"roofline_{lg_label(group_id)}.png"

            try:
                plot_path, df = self.analyze_group(group_dir, output_path, group_id)
                results[group_id] = (plot_path, df)
            except Exception as e:
                logger.error(f"Failed to analyze {group_id}: {e}")
                continue

        logger.info(f"Generated {len(results)} roofline plots")
        return results
