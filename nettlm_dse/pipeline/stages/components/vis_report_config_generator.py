"""
Visualization Report Config Generator - Auto-generate unified visualization configuration.

Generates vis_report_config.json for all visualization modules in nettlm_dse/visualization/.
This module creates a centralized configuration file that controls all visualization outputs
from Stage 4 simulation results.
"""

import logging
from pathlib import Path
from typing import Any, Dict

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


class VisReportConfigGenerator:
    """Generate unified visualization configuration for Stage 4 reports."""

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        workspace_name: str,
    ):
        """
        Initialize visualization report config generator.

        Args:
            workspace_manager: WorkspaceManager instance
            workspace_name: Name of the workspace
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.stage4_path = workspace_manager.get_stage_path(workspace_name, "simulation")

    def generate(self, hardware_config: Dict[str, Any]) -> Path:
        """
        Generate vis_report_config.json with default settings for all visualization modules.

        Args:
            hardware_config: Hardware configuration dict (for hardware-specific defaults)

        Returns:
            Path to generated config file
        """
        logger.info("Generating unified visualization report configuration")

        self.stage4_path.mkdir(parents=True, exist_ok=True)
        config_path = self.stage4_path / "vis_report_config.json"
        if config_path.exists():
            logger.info(
                "Visualization config already exists at %s (manual edits preserved)", config_path
            )
            return config_path

        # Get workspace relative path for _usage instructions
        workspace_path = self.workspace_manager.get_workspace_path(self.workspace_name)
        workspace_abs = workspace_path.resolve()
        cwd_abs = Path.cwd().resolve()
        try:
            workspace_rel = workspace_abs.relative_to(cwd_abs)
        except ValueError:
            workspace_rel = workspace_path

        cmd_prefix = f"python -m nettlm_dse.visualization.generate_plots --workspace {workspace_rel}"

        # Roofline defaults from the hardware preset (per core / per link / per DRAM channel)
        timing_config = hardware_config.get("timing_config", {})
        core_config = hardware_config.get("core_config", {})

        peak_mac_per_cycle = int(core_config.get("num_mac_units_per_core", 1024))

        noc_clk_period = self._parse_time_literal(timing_config.get("noc_clk_period", "1ns"))
        nop_clk_period = self._parse_time_literal(
            timing_config.get("nop_clk_period", noc_clk_period)
        )
        core_clk_period = self._parse_time_literal(
            timing_config.get("core_clk_period", noc_clk_period)
        )
        dram_clk_period = self._parse_time_literal(timing_config.get("dram_clk_period", "3ns"))
        frequency_hz = round(1.0 / core_clk_period) if core_clk_period > 0 else 1e9

        # 32-B flit per clock: NoC/NoP links, and the DRAM channel inside a DRAM component
        noc_bandwidth_bps = round(32.0 / noc_clk_period) if noc_clk_period > 0 else 32e9
        nop_bandwidth_bps = round(32.0 / nop_clk_period) if nop_clk_period > 0 else 32e9
        dram_bandwidth_bps = round(32.0 / dram_clk_period) if dram_clk_period > 0 else 10.667e9

        plots = {
            "layer_mapping": {
                "_usage": f"{cmd_prefix} --plot-type layer_mapping",
                "enabled": True,
                "figure_width": 8.0,
                "chiplet_gap": 0.12,
                "hide_weights": False,
                "label": "logical",
                "partition_view": True,
            },
            "traffic_heatmap": {
                "_usage": f"{cmd_prefix} --plot-type traffic_heatmap",
                "enabled": True,
                "figure_width": 8.0,
                "colormap": "YlOrRd",
                "metric": "",
                "filter_ids": [],
                "filter_direction": "both",
                "groups": [],
                "output_prefix": "traffic_heatmap",
            },
            "roofline": {
                "_usage": f"{cmd_prefix} --plot-type roofline",
                "enabled": True,
                "peak_mac_per_cycle": peak_mac_per_cycle,
                "frequency_hz": frequency_hz,
                "noc_bandwidth_bps": noc_bandwidth_bps,
                "nop_bandwidth_bps": nop_bandwidth_bps,
                "dram_bandwidth_bps": dram_bandwidth_bps,
                "figure_size": [14, 6],
                "detail_figure_size": [24, 18],
                "log_scale": True,
                "x_limits": [],
                "y_limits": [],
            },
            "time_breakdown": {
                "_usage": f"{cmd_prefix} --plot-type time_breakdown",
                "enabled": True,
                "figure_size": [16, 7],
            },
            "moving_average": {
                "_usage": f"{cmd_prefix} --plot-type moving_average",
                "enabled": True,
                "figure_size": [24, 18],
                "t_window": 2000,
                "t_delta": 2000,
            },
            "average_latency": {
                "_usage": f"{cmd_prefix} --plot-type average_latency",
                "enabled": True,
                "figure_size": [24, 18],
            },
        }

        config = {
            "_usage": cmd_prefix,
            "_note": "Unified visualization configuration for all plot types. Set plots.<name>.enabled=false to skip specific plots.",
            "plots": plots,
        }

        ConfigManager.save_config_compact(config_path, config)
        logger.info(f"Visualization config generated: {config_path}")
        logger.info(f"  - Configured {len(plots)} visualization modules")

        return config_path

    @staticmethod
    def _parse_time_literal(value: Any) -> float:
        """
        Parse time literal string to seconds.

        Args:
            value: Time value (number or string like "1ns", "10ms")

        Returns:
            Time in seconds
        """
        if isinstance(value, (int, float)):
            return float(value)

        if not isinstance(value, str):
            return 1e-9  # Default 1ns

        value = value.strip().lower()
        if not value:
            return 1e-9

        # Extract magnitude and unit
        magnitude = ""
        unit = ""
        for char in value:
            if char.isdigit() or char == ".":
                magnitude += char
            else:
                unit += char

        if not magnitude:
            return 1e-9

        time_seconds = float(magnitude)

        # Convert to seconds based on unit
        units_to_seconds = {
            "s": 1.0,
            "ms": 1e-3,
            "us": 1e-6,
            "ns": 1e-9,
            "ps": 1e-12,
            "fs": 1e-15,
        }

        unit = unit.strip() or "s"
        multiplier = units_to_seconds.get(unit, 1.0)

        return time_seconds * multiplier
