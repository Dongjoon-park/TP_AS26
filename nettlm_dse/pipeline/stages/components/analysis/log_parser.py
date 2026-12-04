"""
Router log parser for Stage 4 post-processing.

Parses router logs from TLM simulation and extracts traffic statistics.
"""

import logging
from pathlib import Path
from typing import Dict

import pandas as pd


logger = logging.getLogger(__name__)


class RouterLogParser:
    """Parse router logs and extract traffic statistics."""

    def __init__(self, log_dir: Path):
        """
        Initialize parser.

        Args:
            log_dir: Directory containing router logs (e.g., logs/layer_group_0/)
        """
        self.log_dir = Path(log_dir)
        if not self.log_dir.exists():
            raise FileNotFoundError(f"Log directory not found: {log_dir}")

    def parse_all_routers(self) -> pd.DataFrame:
        """
        Parse all router logs in the directory.

        Returns:
            DataFrame with columns: [sc_time, router_id, from, to, flow]
        """
        log_files = sorted(self.log_dir.glob("router_*.log"))
        if not log_files:
            logger.warning(f"No router logs found in {self.log_dir}")
            return pd.DataFrame()

        logger.info(f"Parsing {len(log_files)} router logs from {self.log_dir.name}")

        all_data = []
        for log_file in log_files:
            router_id = self._extract_router_id(log_file.name)
            df = self._parse_single_router(log_file, router_id)
            if not df.empty:
                all_data.append(df)

        if not all_data:
            logger.warning("No data parsed from router logs")
            return pd.DataFrame()

        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"Parsed {len(combined)} traffic events from {len(log_files)} routers")
        return combined

    def _extract_router_id(self, filename: str) -> int:
        """Extract router ID from filename (e.g., 'router_10.log' -> 10)."""
        return int(filename.replace("router_", "").replace(".log", ""))

    def _parse_single_router(self, log_file: Path, router_id: int) -> pd.DataFrame:
        """
        Parse a single router log file.

        Args:
            log_file: Path to router log
            router_id: Router ID

        Returns:
            DataFrame with traffic data
        """
        try:
            df = pd.read_csv(log_file, skipinitialspace=True)
            df["router_id"] = router_id
            # Reorder columns
            df = df[["sc_time", "router_id", "from", "to", "flow"]]
            return df
        except Exception as e:
            logger.error(f"Failed to parse {log_file.name}: {e}")
            return pd.DataFrame()

    def compute_statistics(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Compute traffic statistics from parsed data.

        Args:
            df: Parsed router traffic data

        Returns:
            Dictionary with statistics
        """
        if df.empty:
            return {}

        stats = {
            "total_events": len(df),
            "active_routers": df["router_id"].nunique(),
            "time_range_ns": {
                "start": float(df["sc_time"].min()),
                "end": float(df["sc_time"].max()),
                "duration": float(df["sc_time"].max() - df["sc_time"].min()),
            },
            "traffic_flow": {
                "total_bytes": int(df["flow"].sum()),
                "avg_bytes_per_event": float(df["flow"].mean()),
                "max_bytes_per_event": int(df["flow"].max()),
            },
            "router_utilization": self._compute_router_utilization(df),
        }

        return stats

    def _compute_router_utilization(self, df: pd.DataFrame) -> Dict[int, Dict]:
        """Compute per-router utilization statistics."""
        utilization = {}
        for router_id in df["router_id"].unique():
            router_df = df[df["router_id"] == router_id]
            utilization[int(router_id)] = {
                "events": len(router_df),
                "total_bytes": int(router_df["flow"].sum()),
                "avg_bytes": float(router_df["flow"].mean()),
            }
        return utilization

    def export_csv(self, df: pd.DataFrame, output_dir: Path, filename: str = "traffic_log.csv"):
        """
        Export parsed data to CSV.

        Args:
            df: Parsed data
            output_dir: Output directory
            filename: Output filename
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / filename
        df.to_csv(output_file, index=False)
        logger.info(f"Exported traffic log to {output_file}")
        return output_file
