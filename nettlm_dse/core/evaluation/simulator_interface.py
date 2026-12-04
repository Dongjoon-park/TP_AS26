"""
Abstract interface for TLM simulator.

This interface allows different simulator implementations
(TLM, Analytical, Mock) to be used interchangeably.
"""

from pathlib import Path
from typing import Any, Dict, Protocol


class SimulatorInterface(Protocol):
    """
    Protocol for TLM simulator implementations.

    This enables dependency inversion: both Pipeline and DSE layers
    depend on this abstraction, not concrete implementations.

    This follows the Dependency Inversion Principle (DIP) from SOLID:
    - High-level modules (Pipeline, DSE) should not depend on low-level modules
    - Both should depend on abstractions (this Protocol)
    """

    def run_simulation(self, schedule_file: Path, group_id: str) -> Dict[str, Any]:
        """
        Execute simulation on a schedule file.

        Args:
            schedule_file: Path to group schedule JSON
            group_id: Group identifier for logging

        Returns:
            Dict with metrics:
            {
                "execution_time": float,  # ns
                "energy": float,          # mJ
                "area": float,            # mm²
                "cost": float,            # USD
                "success": bool
            }

        Raises:
            RuntimeError: If simulation fails
        """
        ...

    def run_simulation_with_config(
        self, group_file: Path, config_file: Path, group_id: str, pass_mode: str = "external"
    ) -> Dict[str, Any]:
        """
        Execute simulation with separate group and partition placement files.

        Args:
            group_file: Path to group.json
            config_file: Path to LP-SM.json
            group_id: Group identifier
            pass_mode: pass_info handling mode ("internal", "external", "compare")

        Returns:
            Same as run_simulation()

        Raises:
            RuntimeError: If simulation fails
        """
        ...
