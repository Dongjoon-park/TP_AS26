"""
Average Latency Plotter
"""

from pathlib import Path
from typing import Sequence

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nettlm_dse.visualization.base_plotter import BasePlotter, find_router_logs, lg_label


class AverageLatencyPlotter(BasePlotter):
    def __init__(self, workspace_path: Path):
        super().__init__(workspace_path)
        defaults = {"enabled": True, "figure_size": [24, 18]}
        config_entry = self.get_plot_config("average_latency", defaults)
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
        """Generate a roofline plot for each discovered layer group."""
        if not getattr(self, "_enabled", True):
            print("Average latency plot disabled via vis_report_config.json (plots.average_latency.enabled=false).")
            return

        groups = self.discover_groups()
        if not groups:
            print(f"No layer group log directories found in {self.log_path}")
            return

        print(f"Found {len(groups)} layer groups to plot.")
        for group_id in groups:
            print(f"▶ Plotting average latency for {group_id}...")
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
        """Load and process data for a specific group (numpy 기반 최적화 버전)."""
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

        # ---- 여기부터 numpy 배열로 한 번만 뽑아두고 사용 ----
        arr_from = df_router["from"].to_numpy()
        arr_to = df_router["to"].to_numpy()
        arr_in_out = df_router["in_out"].to_numpy()
        arr_flow = df_router[flow_column].to_numpy()
        arr_time = df_router["sc_time"].to_numpy(dtype=float)

        tmp_avg_latency_list: list[float] = []

        for _, row in df_flowID.iterrows():
            flowID = row["flow_id"]
            src = int(row["src"])
            dsts = np.array([int(x) for x in str(row["dst"]).split("/")], dtype=int)
            # tensor, amount 등은 여기선 계산에 안 쓰이므로 그대로 둠
            # tensor = row["tensor"]
            # amount = row["amount"]

            # flowID 공통 마스크
            mask_flow = (arr_flow == flowID)

            # src 에서 나가는 (in_out == 0) 이벤트
            mask_src = (
                (arr_from == src)
                & (arr_to == src)
                & (arr_in_out == 0)
                & mask_flow
            )
            src_times = arr_time[mask_src]

            if src_times.size == 0:
                # 소스 이벤트가 없으면 평균 지연 0으로 처리
                tmp_avg_latency_list.append(0.0)
                continue

            avg_latency = 0.0

            # 각 dst에 대해 지연 시간 누적
            for dst in dsts:
                mask_dst = (
                    (arr_from == dst)
                    & (arr_to == dst)
                    & (arr_in_out == 1)
                    & mask_flow
                )
                dst_times = arr_time[mask_dst]

                if dst_times.size == 0:
                    # 해당 dst로 도착한 게 없으면 스킵
                    continue

                # src와 dst의 길이가 다를 수 있으니 안전하게 최소 길이에 맞춰 자른다
                min_len = min(src_times.size, dst_times.size)
                if min_len == 0:
                    continue

                src_win = src_times[:min_len]
                dst_win = dst_times[:min_len]

                # numpy 벡터 연산으로 latency 합 계산
                flit_latency = np.sum(dst_win - src_win)

                # 원래 의도에 맞게 "플릿 개수" 기준으로 평균 (df_src.size 대신 df_src 행 수)
                avg_latency += flit_latency / src_times.size

            # dst 개수로 한 번 더 평균
            avg_latency /= max(len(dsts), 1)
            tmp_avg_latency_list.append(avg_latency)

        df_flowID["average_latency"] = tmp_avg_latency_list

        if df_flowID.empty:
            return df_flowID

        return df_flowID

    def plot(self, data: pd.DataFrame):
        """Generate the roofline plot figure."""
        df = data
        fig, axes = plt.subplots(6, 8, figsize=self._figure_size)
        axes = axes.flatten()
        #srcs = sorted(df['src'].unique())
        max_avg_latency = max(df['average_latency'])
        ymax_override = None
        if self._ymax_override is not None:
            try:
                ymax_override = float(self._ymax_override)
            except (TypeError, ValueError):
                ymax_override = None
        xlim_max = ymax_override if (ymax_override is not None and ymax_override > 0) else max_avg_latency * 1.1
        for src in range(0,48):
            ax = axes[src]
            subset = df[df['src'] == src]
            bars = ax.barh(subset['flow_id'].astype(str), subset['average_latency'])
            ax.bar_label(bars, fmt='%.1f', padding=3)
            ax.set_xlim(0, xlim_max)
            if subset.empty:
                ax.set_ylim(0,1)
            ax.set_xlabel("Average Latency (ns)")
            ax.set_ylabel("Flow ID")

        fig.tight_layout()

        return fig

    def save(self, fig, group_id: str):
        """Save the generated plot to a file named after the group."""
        outfile = self.output_path / f"packet_latency_{lg_label(group_id)}.png"
        fig.savefig(outfile, dpi=200)
        print(f"  - Saved: {outfile}")
