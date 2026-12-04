"""
Visualization orchestrator for Stage 4 post-processing.

Coordinates multiple analysis tools and generates comprehensive visualizations.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

from .roofline import RooflineAnalyzer


logger = logging.getLogger(__name__)


class AnalysisVisualizer:
    """Orchestrate analysis and visualization generation."""

    def __init__(self, workspace_path: Path, hardware_config: Optional[Dict] = None):
        """
        Initialize visualizer.

        Args:
            workspace_path: Path to workspace root
            hardware_config: Hardware configuration (for roofline parameters)
        """
        self.workspace_path = Path(workspace_path)
        self.hardware_config = hardware_config or {}

        # Extract hardware parameters for roofline
        self.peak_mac = self.hardware_config.get("peak_mac_per_cycle", 1024)
        self.frequency = self.hardware_config.get("frequency_hz", 1e9)
        self.bandwidth = self.hardware_config.get("bandwidth_Bps", 32e9)

    def run_analysis(self) -> Dict[str, any]:
        """
        Run complete analysis pipeline.

        Generates:
        - Roofline plots for each layer group
        - Summary statistics

        Returns:
            Dictionary with analysis results
        """
        stage4_dir = self.workspace_path / "stage_4_simulation"
        logs_dir = stage4_dir / "logs"
        analysis_dir = stage4_dir / "analysis"

        if not logs_dir.exists():
            logger.warning(f"Logs directory not found: {logs_dir}")
            return {}

        logger.info("=" * 60)
        logger.info("Starting post-processing analysis...")
        logger.info("=" * 60)

        results = {}

        # 1. Generate roofline plots
        try:
            roofline_results = self._generate_roofline_plots(logs_dir, analysis_dir)
            results["roofline"] = roofline_results
            logger.info(f"✅ Generated {len(roofline_results)} roofline plots")
        except Exception as e:
            logger.error(f"❌ Roofline analysis failed: {e}")
            results["roofline"] = {}

        # 2. Save analysis summary
        try:
            summary_path = analysis_dir / "analysis_summary.json"
            self._save_analysis_summary(results, summary_path)
            logger.info(f"✅ Analysis summary saved to {summary_path}")
        except Exception as e:
            logger.error(f"❌ Failed to save analysis summary: {e}")

        logger.info("=" * 60)
        logger.info("Post-processing analysis complete")
        logger.info("=" * 60)

        return results

    def _generate_roofline_plots(self, logs_dir: Path, analysis_dir: Path) -> Dict[str, Dict]:
        """Generate roofline plots for all groups."""
        viz_dir = analysis_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)

        # Initialize roofline analyzer with hardware parameters
        analyzer = RooflineAnalyzer(
            peak_mac_per_cycle=self.peak_mac,
            frequency_hz=self.frequency,
            bandwidth_Bps=self.bandwidth,
        )

        # Analyze all groups
        results = analyzer.analyze_all_groups(logs_dir, viz_dir)

        # Convert results to serializable format
        serializable_results = {}
        for group_id, (plot_path, df) in results.items():
            serializable_results[group_id] = {
                "plot_path": str(plot_path.relative_to(self.workspace_path)),
                "num_components": len(df),
                "total_ops": int(df["num_ops"].sum()) if len(df) > 0 else 0,
                "avg_OI": float(df["OI"].mean()) if len(df) > 0 else 0.0,
                "avg_perf": float(df["Perf"].mean()) if len(df) > 0 else 0.0,
            }

        return serializable_results

    def _save_analysis_summary(self, results: Dict, output_path: Path) -> None:
        """Save analysis summary to JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        summary = {
            "workspace": str(self.workspace_path.name),
            "hardware_config": {
                "peak_mac_per_cycle": self.peak_mac,
                "frequency_hz": self.frequency,
                "bandwidth_Bps": self.bandwidth,
            },
            "analysis_results": results,
        }

        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
