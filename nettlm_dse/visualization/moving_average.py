"""
Roofline Model Plotter
"""

from pathlib import Path
from typing import Sequence

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nettlm_dse.visualization.base_plotter import BasePlotter, find_router_logs, lg_label


class MovingAveragePlotter(BasePlotter):
    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {
            "enabled": True,
            "figure_size": [24, 18],
            "t_window": 2000,
            "t_delta": 2000,
        }
        config_entry = self.get_plot_config("moving_average", defaults)
        self._enabled = bool(config_entry.get("enabled", False))
        self.t_window = int(config_entry.get("t_window", defaults["t_window"]))
        self.t_delta = int(config_entry.get("t_delta", defaults["t_delta"]))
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
        """Generate a roofline plot for each discovered layer group."""
        if not getattr(self, "_enabled", True):
            print("Moving average plot disabled via vis_report_config.json (plots.moving_average.enabled=false).")
            return

        groups = self.discover_groups()
        if not groups:
            print(f"No layer group log directories found in {self.log_path}")
            return

        print(f"Found {len(groups)} layer groups to plot.")
        for group_id in groups:
            print(f"▶ Plotting moving average for {group_id}...")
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

    def load_data(self, group_id: str) -> pd.DataFrame:
        """Load and process data for a specific group (numpy 기반 계산)."""
        t_window = self.t_window
        t_delta = self.t_delta
        group_log_path = self.log_path / group_id
        flowID_file = group_log_path / "flowID.csv"
        router_log_file = find_router_logs(group_log_path)

        if not flowID_file.exists():
            raise FileNotFoundError(f"{flowID_file.name} not found")

        df_flowID = pd.read_csv(flowID_file)
        df_routers = [pd.read_csv(file, skipinitialspace=True) for file in router_log_file]
        df_router = pd.concat(df_routers, ignore_index=True)

        if "flow" in df_router.columns:
            flow_column = "flow"
        elif "flow_id" in df_router.columns:
            flow_column = "flow_id"
        else:
            raise ValueError("Router logs must include 'flow' or 'flow_id' column.")

        # --- 여기부터 numpy 기반 처리 ---
        # 필드들을 numpy 배열로 꺼내둔다. (필터링은 이 배열들만 사용)
        arr_from = df_router["from"].to_numpy()
        arr_to = df_router["to"].to_numpy()
        arr_in_out = df_router["in_out"].to_numpy()
        arr_flow = df_router[flow_column].to_numpy()
        arr_time = df_router["sc_time"].to_numpy(dtype=float)

        self.t_end = float(arr_time.max())
        t_end = self.t_end

        # 윈도우 시작 시간들 (그대로 numpy array)
        self.t_window_starts = np.arange(0, t_end - t_window + 1, t_delta, dtype=float)
        t_window_starts = self.t_window_starts

        moving_avg: list[list[float]] = []

        # 각 flow 에 대해 처리
        for _, row in df_flowID.iterrows():
            flowID = row["flow_id"]
            src = int(row["src"])
            dsts = np.array([int(x) for x in str(row["dst"]).split("/")], dtype=int)

            # flowID 기반 전체 마스크
            mask_flow = (arr_flow == flowID)

            # src 기준 base mask (송신)
            mask_src_base = (
                (arr_from == src)
                & (arr_to == src)
                & (arr_in_out == 0)
                & mask_flow
            )
            src_times = arr_time[mask_src_base]

            # dst별 base mask (수신)
            dst_times_dict: dict[int, np.ndarray] = {}
            for dst in dsts:
                mask_dst_base = (
                    (arr_from == dst)
                    & (arr_to == dst)
                    & (arr_in_out == 1)
                    & mask_flow
                )
                dst_times = arr_time[mask_dst_base]
                dst_times_dict[dst] = dst_times

            moving_avg_flow: list[float] = []

            # 각 시간 윈도우에 대해 numpy mask만 갱신
            for t_window_start in t_window_starts:
                t_window_end = t_window_start + t_window

                # src 이벤트 중 윈도우에 들어오는 것만
                mask_win_src = (src_times >= t_window_start) & (src_times < t_window_end)
                src_win = src_times[mask_win_src]

                if src_win.size == 0:
                    # 이 윈도우에 해당 flow의 src 이벤트가 없으면 0
                    moving_avg_flow.append(0.0)
                    continue

                avg_latency = 0.0

                # 각 dst에 대해 지연 시간 계산
                for dst in dsts:
                    dst_times = dst_times_dict[dst]

                    # 원래 코드에서는 src 기반 idx_mask를 dst에도 그대로 썼기 때문에,
                    # 여기서도 src 윈도우 마스크와 같은 길이라고 가정하고 그대로 적용.
                    # (src_times와 dst_times 길이가 같다는 기존 전제를 유지)
                    if dst_times.size != src_times.size:
                        # 길이가 다르면 보수적으로 이 dst는 건너뛴다.
                        # (필요하면 여기 로직을 더 정교하게 수정 가능)
                        continue

                    dst_win = dst_times[mask_win_src]

                    if dst_win.size == 0:
                        continue

                    # numpy 벡터 연산으로 latency 합 계산
                    flit_latency_sum = np.sum(dst_win - src_win)
                    avg_latency += flit_latency_sum / src_win.size

                # dst 개수로 평균
                moving_avg_flow.append(avg_latency / max(len(dsts), 1))

            moving_avg.append(moving_avg_flow)

        df_flowID["moving_avg"] = moving_avg

        if df_flowID.empty:
            return df_flowID

        return df_flowID

    def plot(self, data: pd.DataFrame):
        """Generate the roofline plot figure."""
        df = data
        fig, axes = plt.subplots(6, 8, figsize=self._figure_size)
        axes = axes.flatten()

        t_window_starts = self.t_window_starts

        t_max = df['moving_avg'].apply(max).max()
        auto_ymax = float(t_max) * 1.1
        ymax_override = None
        if self._ymax_override is not None:
            try:
                ymax_override = float(self._ymax_override)
            except (TypeError, ValueError):
                ymax_override = None
        ylim_max = ymax_override if (ymax_override is not None and ymax_override > 0) else auto_ymax
        for src in range(0,48):
            ax = axes[src]
            subset = df[df['src'] == src]

            if subset.empty:
                pass
            else:
                #print(subset['moving_avg'].to_list()[0])
                for i, row in subset.iterrows():
                    ax.plot(t_window_starts, row['moving_avg'], label=row['flow_id'])
                    ax.set_xlabel("Time (ns)")
                    ax.set_ylabel("Average Latency (ns)")
                    ax.set_ylim(0, ylim_max)
                    ax.legend()
        
        fig.suptitle(f"Moving Average (t_window={self.t_window}ns, t_delta={self.t_delta})", fontsize=16, fontweight='bold')
        fig.tight_layout()
        
        return fig

    def save(self, fig, group_id: str):
        """Save the generated plot to a file named after the group."""
        outfile = self.output_path / f"moving_average_{lg_label(group_id)}.png"
        fig.savefig(outfile, dpi=200)
        print(f"  - Saved: {outfile}")
