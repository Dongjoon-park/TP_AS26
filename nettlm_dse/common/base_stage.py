"""Base stage class and result for manual pipeline stages."""

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class StageResult:
    """Result from a pipeline stage execution."""

    stage_name: str
    success: bool
    message: str
    data: Dict[str, Any]


class BaseStage:
    """Base class for pipeline stages."""

    def __init__(self, stage_name: str, workspace_manager, workspace_name: str):
        """
        Initialize base stage.

        Args:
            stage_name: Name of the stage
            workspace_manager: Workspace manager instance
            workspace_name: Name of the workspace
        """
        self.stage_name = stage_name
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name

    def execute(self) -> StageResult:
        """Execute the stage. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement execute()")
