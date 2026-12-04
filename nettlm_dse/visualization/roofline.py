"""
Roofline Model Plotter
"""

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nettlm_dse.visualization.base_plotter import BasePlotter, lg_label


class RooflinePlotter(BasePlotter):
    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {
            "enabled": True,
            "peak_mac_per_cycle": 1024,
            "frequency_hz": 1e9,
            "noc_bandwidth_bps": 32e9,
            "nop_bandwidth_bps": 16e9,
            "dram_bandwidth_bps": 10.667e9,  # 32 B / 3 ns (36core_12dram dram_clk)
            "figure_size": [14, 6],
            "detail_figure_size": [24, 18],
            "log_scale": True,
            "x_limits": [],
            "y_limits": [],
        }
        config_entry = self.get_plot_config("roofline", defaults)
        self._enabled = bool(config_entry.get("enabled", False))
        self.peak_mac_per_cycle = int(config_entry.get("peak_mac_per_cycle", defaults["peak_mac_per_cycle"]))
        self.frequency_hz = float(config_entry.get("frequency_hz", defaults["frequency_hz"]))
        self.noc_bandwidth_bps = float(config_entry.get("noc_bandwidth_bps", defaults["noc_bandwidth_bps"]))
        self.nop_bandwidth_bps = float(config_entry.get("nop_bandwidth_bps", defaults["nop_bandwidth_bps"]))
        self.dram_bandwidth_bps = float(config_entry.get("dram_bandwidth_bps", defaults["dram_bandwidth_bps"]))
        self._figure_size = self._coerce_figure_size(config_entry.get("figure_size"), defaults["figure_size"])
        self._detail_figure_size = self._coerce_figure_size(
            config_entry.get("detail_figure_size"), defaults["detail_figure_size"]
        )
        self._log_scale = bool(config_entry.get("log_scale", defaults["log_scale"]))
        self._x_limits = self._coerce_limits(config_entry.get("x_limits"))
        self._y_limits = self._coerce_limits(config_entry.get("y_limits"))
        self._num_cores, self._num_drams, self._grid_x, self._grid_y = self._load_hardware_shape()

    def _load_hardware_shape(self) -> Tuple[int, int, int, int]:
        """Return (cores, DRAMs, grid_x, grid_y) from the workspace hardware.json (36core_12dram if absent)."""
        for path in (self.workspace_path / "hardware.json", self.workspace_path.parent.parent / "hardware.json"):
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as handle:
                hardware = json.load(handle)
            types = [str(e.get("type", "core")).lower() for e in hardware.get("component_mapping", [])]
            grid = hardware.get("grid_config", {})
            return (
                max(types.count("core"), 1),
                max(types.count("dram"), 1),
                int(grid.get("grid_x", 8)),
                int(grid.get("grid_y", 6)),
            )
        return 36, 12, 8, 6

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
        if not getattr(self, "_enabled", True):
            print("Roofline plot disabled via vis_report_config.json (plots.roofline.enabled=false).")
            return

        """Generate a roofline plot for each discovered layer group."""
        groups = self.discover_groups()
        if not groups:
            print(f"No layer group log directories found in {self.log_path}")
            return

        print(f"Found {len(groups)} layer groups to plot.")
        for group_id in groups:
            print(f"▶ Plotting for {group_id}...")
            try:
                data = self.load_data(group_id)
                if data.empty:
                    print(f"  - Skipping {group_id} (no data to plot).")
                    continue
                figs = self.plot(data)
                self.save(figs, group_id)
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

    @staticmethod
    def _coerce_limits(value: object) -> Optional[Tuple[float, float]]:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                return (float(value[0]), float(value[1]))
            except (TypeError, ValueError):
                return None
        return None

    def load_data(self, group_id: str) -> pd.DataFrame:
        """Load and process data for a specific group (numpy 기반 최적화)."""
        group_log_path = self.log_path / group_id
        alloc_file = group_log_path / "allocation.csv"
        time_file = group_log_path / "execution_time.csv"

        if not alloc_file.exists() or not time_file.exists():
            raise FileNotFoundError(f"{alloc_file.name} or {time_file.name} not found")

        df_stats = pd.read_csv(alloc_file)
        df_time = pd.read_csv(time_file, na_values=["NA", "NaN", ""])

        key_cols = ["component_name", "component_type", "router_id", "pass_index"]
        df = pd.merge(df_stats, df_time, on=key_cols, how="inner")

        if df.empty:
            return df

        # ---- numpy 기반 파생 metric 계산 ----
        load_bytes = df["total_load_bytes"].to_numpy(dtype=float)
        store_bytes = df["total_store_bytes"].to_numpy(dtype=float)
        total_bytes = load_bytes + store_bytes

        mac_count = df["compute_mac_count"].to_numpy(dtype=float)
        num_ops = mac_count * 2.0

        # 0 division 방지: 0이면 np.nan으로
        with np.errstate(divide="ignore", invalid="ignore"):
            OI = num_ops / np.where(total_bytes == 0, np.nan, total_bytes)

        # 실행 시간: 3개의 완료 시간 컬럼 중 최대값
        time_cols = df[["load_complete_ns", "compute_complete_ns", "store_complete_ns"]].to_numpy(dtype=float)
        exec_time_ns = np.nanmax(time_cols, axis=1)
        exec_time_s = exec_time_ns * 1e-9

        with np.errstate(divide="ignore", invalid="ignore"):
            Perf = num_ops / exec_time_s

        # 다시 DataFrame에 넣어줌
        df["total_bytes"] = total_bytes
        df["num_ops"] = num_ops
        df["OI"] = OI
        df["exec_time_ns"] = exec_time_ns
        df["exec_time_s"] = exec_time_s
        df["Perf"] = Perf

        return df

    def plot(self, data: pd.DataFrame):
        """Generate the roofline plot figure."""
        df = data
        peak_compute = self.peak_mac_per_cycle * self.frequency_hz * 2

        # 단위 변환 (버그 방지 차원에서 좀 명확히)
        if peak_compute / 1e12 > 1:
            peak_compute_unit = peak_compute / 1e12
            ops_unit = "TOPS"
        else:
            peak_compute_unit = peak_compute / 1e9
            ops_unit = "GOPS"

        # 공통 x, y 곡선들 (numpy)
        x = np.logspace(-2, 4, 1000)
        y_noc_bandwidth = self.noc_bandwidth_bps * 2 * x
        y_nop_bandwidth = self.nop_bandwidth_bps * 2 * x
        y_dram_bandwidth = self.dram_bandwidth_bps * x
        y_compute = np.full_like(x, peak_compute)
        y_roof = np.minimum(y_noc_bandwidth, y_compute)

        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=self._figure_size)
        self._configure_axis(ax1)
        self._configure_axis(ax2)

        # ----- 전체 Roofline (좌측) -----
        self._plot_line(ax1, x, y_roof, linewidth=4, label="Roofline")
        self._plot_line(
            ax1,
            x,
            y_noc_bandwidth,
            linestyle="--",
            label=f"NoC Bandwidth limit (({self.noc_bandwidth_bps / 1e9:.3g} * 2) GB/s)",
        )
        self._plot_line(
            ax1,
            x,
            y_nop_bandwidth,
            linestyle="--",
            label=f"NoP Bandwidth limit (({self.nop_bandwidth_bps / 1e9:.3g} * 2) GB/s)",
        )
        self._plot_line(
            ax1,
            x,
            y_dram_bandwidth,
            linestyle="--",
            label=f"DRAM Bandwidth limit ({self.dram_bandwidth_bps / 1e9:.3g} GB/s)",
        )
        self._plot_line(
            ax1,
            x,
            y_compute,
            linestyle="--",
            label=f"Compute limit ({peak_compute_unit:.2f}{ops_unit} @ {self.frequency_hz / 1e9:.0f} GHz)",
        )

        # compute_node 별 색깔/scatter: groupby로 필터링 비용 줄임
        df_ops = df[df["compute_node"].notna()].copy()
        unique_ops = sorted(df_ops["compute_node"].unique())
        if len(unique_ops) > 0:
            unique_count = len(unique_ops)
            cmap = cm.get_cmap("viridis", unique_count)
            colors = [cmap(i) for i in range(unique_count)]
            color_map = dict(zip(unique_ops, colors))

            grouped_op = df_ops.groupby("compute_node", sort=True)
            for i, (op, subset) in enumerate(grouped_op):
                ax1.scatter(
                    subset["OI"].to_numpy(),
                    subset["Perf"].to_numpy(),
                    color=color_map[op],
                    edgecolors="black",
                    linewidths=0.5,
                    s=80,
                    alpha=0.6,
                    label=op,
                    zorder=5,
                )

        # bottleneck (exec_time_s 최대)
        idx = df["exec_time_s"].idxmax()
        ax1.scatter(
            df.loc[idx, "OI"],
            df.loc[idx, "Perf"],
            color="red",
            edgecolors="black",
            marker="*",
            linewidths=0.5,
            s=80,
            alpha=0.6,
            label="Bottleneck",
            zorder=5,
        )

        ax1.set_xlabel("Number of Operations per Byte (Operational Intensity)")
        ax1.set_ylabel("Operations per Second (OPS)")
        ax1.set_title("Roofline Model")
        ax1.legend(fontsize=8)

        # ----- System-level Roofline (우측) -----
        n_core, n_dram = self._num_cores, self._num_drams
        y_noc_bandwidth2 = self.noc_bandwidth_bps * 2 * n_core * x
        y_nop_bandwidth2 = self.nop_bandwidth_bps * 2 * x
        y_dram_bandwidth2 = self.dram_bandwidth_bps * n_dram * x
        y_compute2 = np.full_like(x, peak_compute * n_core)
        y_max_bandwidth = max(
            self.noc_bandwidth_bps * 2 * n_core,
            self.nop_bandwidth_bps * 2,
            self.dram_bandwidth_bps * n_dram,
        )
        y_roof2 = np.minimum(y_max_bandwidth * x, y_compute2)

        self._plot_line(ax2, x, y_roof2, linewidth=4, label="Roofline")
        self._plot_line(
            ax2,
            x,
            y_noc_bandwidth2,
            linestyle="--",
            label=f"NoC Bandwidth limit (({self.noc_bandwidth_bps / 1e9:.3g} * 2 * {n_core}) GB/s)",
        )
        self._plot_line(
            ax2,
            x,
            y_nop_bandwidth2,
            linestyle="--",
            label=f"NoP Bandwidth limit (({self.nop_bandwidth_bps / 1e9:.3g} * 2) GB/s)",
        )
        self._plot_line(
            ax2,
            x,
            y_dram_bandwidth2,
            linestyle="--",
            label=f"DRAM Bandwidth limit ({self.dram_bandwidth_bps / 1e9:.3g} * {n_dram} GB/s)",
        )
        self._plot_line(
            ax2,
            x,
            y_compute2,
            linestyle="--",
            label=f"Compute limit ({peak_compute_unit * n_core:.2f}{ops_unit} @ {self.frequency_hz / 1e9:.0f} GHz)",
        )

        df_cores = df[df["component_type"] == "core"]
        df_drams = df[df["component_type"] == "dram"]
        total_bytes = (df_drams["total_store_bytes"] + df_drams["total_load_bytes"]).sum()
        total_ops = df_cores["num_ops"].sum()
        total_exec_time = df["exec_time_s"].max()
        total_OI = total_ops / total_bytes if total_bytes != 0 else np.nan
        total_OPS = total_ops / total_exec_time if total_exec_time != 0 else np.nan

        print(
            f"total_bytes:{total_bytes}\n"
            f"total_ops:{total_ops}\n"
            f"total_exec_time:{total_exec_time}\n"
            f"total_OI:{total_OI}\n"
            f"total_OPS:{total_OPS}"
        )

        ax2.scatter(
            total_OI,
            total_OPS,
            color="blue",
            edgecolors="black",
            marker="*",
            linewidths=0.5,
            s=150,
            label="System",
            zorder=5,
        )

        ax2.set_xlabel("Number of Operations per Byte (Operational Intensity)")
        ax2.set_ylabel("Operations per Second (OPS)")
        ax2.set_title("Roofline Model")
        ax2.legend(fontsize=8)

        fig1.tight_layout()

        # ----- per-router 상세 플롯 (grid_y x grid_x, router_id = y * grid_x + x) -----
        fig2, ax3 = plt.subplots(self._grid_y, self._grid_x, figsize=self._detail_figure_size, squeeze=False)
        ax3 = ax3.flatten()

        # compute_node 있는 것만 대상으로 router_id 그룹화
        df_core_ops = df[df["compute_node"].notna()]
        grouped_router = df_core_ops.groupby("router_id")

        for src in range(self._grid_x * self._grid_y):
            ax = ax3[src]
            self._configure_axis(ax)

            if src not in grouped_router.groups:
                continue

            subset = grouped_router.get_group(src)
            if subset.empty:
                continue

            # 동일한 roofline/limit 곡선 재사용
            self._plot_line(ax, x, y_roof2, linewidth=1.5)
            self._plot_line(ax, x, y_noc_bandwidth2, linestyle="--")
            self._plot_line(ax, x, y_nop_bandwidth2, linestyle="--")
            self._plot_line(ax, x, y_dram_bandwidth2, linestyle="--")
            self._plot_line(ax, x, y_compute2, linestyle="--")

            ax.scatter(
                subset["OI"].to_numpy(),
                subset["Perf"].to_numpy(),
                edgecolors="black",
                linewidths=0.5,
                s=100,
                zorder=5,
            )
            ax.set_title(f"Router {src}", fontsize=8)

        fig2.tight_layout()

        return fig1, fig2

    def _plot_line(self, axis: plt.Axes, x: np.ndarray, y: np.ndarray, **kwargs) -> None:
        axis.plot(x, y, **kwargs)

    def _configure_axis(self, axis: plt.Axes) -> None:
        if self._log_scale:
            axis.set_xscale("log")
            axis.set_yscale("log")
        else:
            axis.set_xscale("linear")
            axis.set_yscale("linear")

        if self._x_limits:
            axis.set_xlim(self._x_limits)
            axis.set_autoscalex_on(False)
        if self._y_limits:
            axis.set_ylim(self._y_limits)
            axis.set_autoscaley_on(False)

        axis.grid(True, which="both" if self._log_scale else "major", linestyle=":")

    def save(self, figs, group_id: str):
        """Save the generated plot to a file named after the group."""
        outfile = self.output_path / f"roofline_{lg_label(group_id)}_all.png"
        figs[0].savefig(outfile, dpi=200)

        outfile = self.output_path / f"roofline_{lg_label(group_id)}_per_core.png"
        figs[1].savefig(outfile, dpi=200)
        print(f"  - Saved: {outfile}")
