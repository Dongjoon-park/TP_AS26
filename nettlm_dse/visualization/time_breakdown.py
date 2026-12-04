"""
Execution Time Breakdown Plotter
"""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label


class TimeBreakdownPlotter(BasePlotter):
    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {"enabled": True, "figure_size": [16, 7]}
        config_entry = self.get_plot_config("time_breakdown", defaults)
        self._enabled = bool(config_entry.get("enabled", False))
        self._figure_size = self._coerce_figure_size(config_entry.get("figure_size"), defaults["figure_size"])
        self._ymax_override = config_entry.get("ymax")

    def discover_groups(self) -> list[str]:
        """Discover layer_group_* directories in the log path."""
        if not self.log_path.exists():
            return []
        groups = sorted(
            [
                p.name
                for p in self.log_path.iterdir()
                if p.is_dir() and p.name.startswith("layer_group_")
            ]
        )
        return groups

    def generate(self):
        """Generate a plot for each discovered layer group."""
        if not getattr(self, "_enabled", True):
            print("Time breakdown plot disabled via vis_report_config.json (plots.time_breakdown.enabled=false).")
            return

        groups = self.discover_groups()
        if not groups:
            print(f"No layer group log directories found in {self.log_path}")
            return

        print(f"Found {len(groups)} layer groups for time breakdown plot.")
        for group_id in groups:
            print(f"▶ Plotting time breakdown for {group_id}...")
            try:
                data = self.load_data(group_id)
                if data.empty:
                    print(f"  - Skipping {group_id} (no data to plot).")
                    continue
                fig = self.plot(data)
                self.save(fig, group_id)
            except FileNotFoundError as e:
                print(f"  - Skipping {group_id} (missing log files): {e}")
            except Exception as e:
                print(f"  - An unexpected error occurred for {group_id}: {e}")

    @staticmethod
    def _coerce_figure_size(value: object, fallback: Sequence[float]) -> tuple[float, float]:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                return (float(value[0]), float(value[1]))
            except (TypeError, ValueError):
                pass
        return (float(fallback[0]), float(fallback[1]))

    def load_data(self, group_id: str) -> pd.DataFrame:  # type: ignore[override]
        """
        Load and process data for a specific group.

        Includes all components (PE and DRAM) even if all timing values are zero.
        DRAM components may have missing (NA) values for compute stage, which are
        converted to 0 for visualization.
        """
        time_file = self.log_path / group_id / "execution_time.csv"

        if not time_file.exists():
            raise FileNotFoundError(f"{time_file.name} not found")

        df = pd.read_csv(time_file, na_values=["NA", "NaN", ""])

        # Fill NaN with 0 for DRAM (which may not have all three stages)
        # This ensures all components are included in the plot, even if some stages are not executed
        df["load_complete_ns"] = df["load_complete_ns"].fillna(0)
        df["compute_complete_ns"] = df["compute_complete_ns"].fillna(0)
        df["store_complete_ns"] = df["store_complete_ns"].fillna(0)

        if df.empty:
            return df

        # In a double-buffered system, the *_complete_ns values represent the duration of each stage.
        df["load_duration"] = df["load_complete_ns"]
        df["compute_duration"] = df["compute_complete_ns"]
        df["store_duration"] = df["store_complete_ns"]

        # The critical path is the max of the parallel stages.
        # Note: Components with all zeros (unused in this pass) will still be plotted
        df["total_duration"] = df[["load_duration", "compute_duration", "store_duration"]].max(
            axis=1
        )

        return df

    def plot(self, data: pd.DataFrame):
        """Generate the grouped bar chart figure."""
        import numpy as np

        df = data.copy()

        # Extract component type and ID for sorting
        df["comp_type"] = df["component_name"].str.extract(r"([a-z]+)_")[0]
        df["comp_id"] = df["component_name"].str.extract(r"_(\d+)")[0].astype(int)

        # Sort by component type (dram first, then pe) and then by ID
        df.sort_values(by=["comp_type", "comp_id"], ascending=[True, True], inplace=True)

        x_labels = df["component_name"]
        x = np.arange(len(x_labels))  # the label locations
        width = 0.25  # the width of the bars

        fig, ax = plt.subplots(figsize=self._figure_size)

        # Plotting the grouped bars vertically
        ax.bar(x - width, df["load_duration"], width, label="Load")
        ax.bar(x, df["compute_duration"], width, label="Compute")
        ax.bar(x + width, df["store_duration"], width, label="Store")

        # Auto y-axis max = tallest single bar across the three stages.
        auto_ymax = float(
            df[["load_duration", "compute_duration", "store_duration"]].to_numpy().max()
        ) if not df.empty else 0.0
        ymax = None
        if self._ymax_override is not None:
            try:
                ymax = float(self._ymax_override)
            except (TypeError, ValueError):
                ymax = None
        if ymax is None or ymax <= 0:
            ymax = auto_ymax
        # Headroom above the tallest bar so it never touches the top edge. The
        # override value is identical across the two binaries, so multiplying by
        # the same factor keeps the paired plots scale-matched.
        if ymax and ymax > 0:
            ax.set_ylim(0, ymax * 1.15)

        # Add some text for labels, title and axes ticks
        ax.set_ylabel("Execution Time (ns)")
        ax.set_xlabel("Component Name")
        ax.set_title("Execution Time Breakdown (All Components)")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=90, ha="right", fontsize=8)
        ax.legend()

        ax.grid(True, which="both", linestyle=":", axis="y")
        fig.tight_layout()

        return fig

    def save(self, fig, group_id: str):  # type: ignore[override]
        """Save the generated plot to a file named after the group."""
        outfile = self.output_path / f"time_breakdown_{lg_label(group_id)}.png"
        fig.savefig(outfile, dpi=200)
        print(f"  - Saved: {outfile}")
