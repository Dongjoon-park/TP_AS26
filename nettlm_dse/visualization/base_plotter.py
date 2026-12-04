from abc import ABC, abstractmethod
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional


logger = logging.getLogger(__name__)

_ROUTER_LOG_RE = re.compile(r"^router_(\d+)\.csv$")
_LAYER_GROUP_RE = re.compile(r"^(?:layer_group_([0-9A-Za-z]+)|(\d+))$")


def lg_label(group: Any) -> str:
    """Short layer-group name for plot titles and file names: 'layer_group_3' (or 3) -> 'LG3',
    'layer_group_A' -> 'LGA'.

    Anything else is returned unchanged.
    """
    m = _LAYER_GROUP_RE.match(str(group))
    return f"LG{m.group(1) or m.group(2)}" if m else str(group)


def find_router_logs(group_log_dir: Path) -> List[Path]:
    """Return the per-router flit traces (router_<id>.csv) of one layer group, sorted by router id.

    tlm_sim writes them under ``<group>/router/flit_trace/``; older builds wrote them in
    ``<group>/router/`` or directly in ``<group>/``. All layouts are searched, newest first.
    """
    for directory in (group_log_dir / "router" / "flit_trace", group_log_dir / "router", group_log_dir):
        matches = [(int(m.group(1)), f) for f in directory.glob("router_*.csv") if (m := _ROUTER_LOG_RE.match(f.name))]
        if matches:
            return [f for _, f in sorted(matches)]
    return []


def find_port_stats(group_log_dir: Path) -> List[Path]:
    """Return the router_<id>_port_stats.csv files of one layer group.

    tlm_sim writes them under ``<group>/router/port_stats/``; older builds wrote them in ``<group>/``.
    """
    for directory in (group_log_dir / "router" / "port_stats", group_log_dir):
        files = sorted(directory.glob("router_*_port_stats.csv"))
        if files:
            return files
    return []


class BasePlotter(ABC):
    """Common utilities for Stage 4 visualization plotters."""

    def __init__(self, workspace_path: Path):
        self.workspace_path = workspace_path
        # Prefer stage_4_simulation if present, otherwise flatten paths
        stage4 = workspace_path / "stage_4_simulation"
        if stage4.exists():
            self.log_path = stage4 / "logs"
            self.output_path = stage4 / "plots"
        else:
            self.log_path = workspace_path / "logs"
            self.output_path = workspace_path / "plots"
        self.output_path.mkdir(parents=True, exist_ok=True)
        self._vis_report_cache: Optional[Dict[str, Any]] = None

    def generate(self):
        """데이터 로드, 플롯 생성 및 저장을 총괄하는 메인 메서드"""
        data = self.load_data()
        fig = self.plot(data)
        self.save(fig)

    def _load_vis_report_config(self) -> Dict[str, Any]:
        """Load unified visualization config emitted during Stage 3."""
        if self._vis_report_cache is not None:
            return self._vis_report_cache

        primary = self.workspace_path / "stage_4_simulation" / "vis_report_config.json"
        fallback = self.workspace_path / "vis_report_config.json"
        config_path = primary if primary.exists() else fallback
        config: Dict[str, Any] = {}
        if config_path.exists():
            try:
                with config_path.open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    config = loaded
            except json.JSONDecodeError as exc:
                logger.warning("Failed to parse %s: %s", config_path, exc)
        self._vis_report_cache = config
        return config

    def get_plot_config(self, key: str, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Retrieve configuration for a specific plotter.

        Args:
            key: Plot name (matches nettlm_dse/visualization/generate_plots.py choices)
            defaults: Default option dictionary to merge
        """
        config = defaults.copy() if isinstance(defaults, dict) else {}
        vis_config = self._load_vis_report_config()

        entry: Optional[Dict[str, Any]] = None
        plots = vis_config.get("plots")
        if isinstance(plots, dict):
            candidate = plots.get(key)
            if isinstance(candidate, dict):
                entry = candidate

        # Backward compatibility: old configs stored plot keys at the root.
        if entry is None:
            legacy_candidate = vis_config.get(key)
            if isinstance(legacy_candidate, dict):
                entry = legacy_candidate

        if entry:
            config.update(entry)
        config.setdefault("enabled", False)
        return config

    def merge_legacy_config(self, filename: str, current: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge legacy visualization configuration if present.

        This preserves backwards compatibility with older per-plot JSON files.
        """
        candidates = [
            self.workspace_path / "stage_4_simulation" / filename,
            self.workspace_path / "stage_4_simulation" / "plots" / filename,
            self.workspace_path / filename,
            self.workspace_path / "plots" / filename,
        ]
        for legacy_path in candidates:
            if not legacy_path.exists():
                continue
            try:
                with legacy_path.open("r", encoding="utf-8") as handle:
                    legacy = json.load(handle)
            except json.JSONDecodeError as exc:
                logger.warning("Failed to parse legacy visualization config %s: %s", legacy_path, exc)
                continue
            if not isinstance(legacy, dict):
                continue
            merged = current.copy()
            for key, value in legacy.items():
                if key == "_usage":
                    continue
                merged[key] = value
            merged.setdefault("enabled", False)
            return merged
        return current

    @abstractmethod
    def load_data(self):
        """logs 폴더에서 플롯에 필요한 데이터를 로드하고 전처리합니다."""
        pass

    @abstractmethod
    def plot(self, data):
        """데이터를 사용하여 Matplotlib 또는 다른 라이브러리로 플롯을 생성합니다."""
        pass

    @abstractmethod
    def save(self, fig):
        """생성된 플롯을 파일로 저장합니다."""
        pass
