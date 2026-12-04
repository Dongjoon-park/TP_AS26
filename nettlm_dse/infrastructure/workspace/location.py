"""
Workspace location management for DSE Framework.

Provides unified handling of workspace paths for both manual and DSE modes.
Now with automatic validation using Pydantic.
"""

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class WorkspaceLocation(BaseModel):
    """
    Encapsulates workspace location information with automatic validation.

    Attributes:
        path: Absolute path to the workspace directory
        name: Display/logging name for the workspace
        is_direct_path: Whether this is a direct path (DSE mode) or named workspace (manual mode)
    """

    path: Path = Field(..., description="Absolute path to workspace directory")
    name: str = Field(..., min_length=1, description="Workspace display name")
    is_direct_path: bool = Field(default=False, description="Whether using direct path mode")

    class Config:
        """Pydantic configuration"""

        # Allow Path objects
        arbitrary_types_allowed = True
        # Enable JSON serialization of Path
        json_encoders = {Path: str}

    @field_validator("path")
    @classmethod
    def validate_path(cls, v: Path) -> Path:
        """Ensure path is absolute."""
        if not v.is_absolute():
            v = v.resolve()
        return v

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Ensure name is not empty."""
        v = v.strip()
        if not v:
            raise ValueError("Workspace name cannot be empty")
        return v

    def get_stage_dir(self, stage_name: str) -> Path:
        """
        Get the directory path for a specific stage.

        Args:
            stage_name: Name of the stage (e.g., 'simulation', 'partitioning')

        Returns:
            Path to the stage directory
        """
        # Stage directory mappings
        stage_dirs = {
            "setup": "stage_1_setup",
            "filter_graph": "stage_2_filter_graph",
            "layer_grouping": "stage_3_layer_grouping",
            "simulation": "stage_4_simulation",
        }
        stage_dir = stage_dirs.get(stage_name, f"stage_{stage_name}")
        return self.path / stage_dir

    def exists(self) -> bool:
        """Check if the workspace directory exists."""
        return self.path.exists()

    def __str__(self) -> str:
        """String representation for logging."""
        if self.is_direct_path:
            return f"Workspace at {self.path}"
        else:
            return f"Workspace '{self.name}'"


class WorkspaceResolver:
    """
    Resolves workspace locations from various input formats.

    Handles both manual mode (workspace names) and DSE mode (direct paths).
    """

    def __init__(self, workspace_manager):
        """
        Initialize the resolver.

        Args:
            workspace_manager: WorkspaceManager instance for resolving named workspaces
        """
        self.workspace_manager = workspace_manager

    def resolve(
        self, workspace_name: Optional[str] = None, workspace_path: Optional[str] = None
    ) -> WorkspaceLocation:
        """
        Resolve a workspace location from either a name or path.

        Args:
            workspace_name: Name of workspace in manual mode
            workspace_path: Direct path to workspace in DSE mode

        Returns:
            WorkspaceLocation object with resolved path information

        Raises:
            ValueError: If neither workspace_name nor workspace_path is provided
        """
        if workspace_path is not None:
            # Direct path mode (DSE, custom locations)
            path = Path(workspace_path)
            # Use the last directory component as the display name
            name = path.name
            return WorkspaceLocation(path=path.resolve(), name=name, is_direct_path=True)
        elif workspace_name is not None:
            # Manual mode - look up in workspaces/manual/
            path = self.workspace_manager.get_workspace_path(workspace_name)
            return WorkspaceLocation(path=path.resolve(), name=workspace_name, is_direct_path=False)
        else:
            raise ValueError("Either workspace_name or workspace_path must be provided")

    def validate_workspace(self, location: WorkspaceLocation) -> None:
        """
        Validate that a workspace location exists and is accessible.

        Args:
            location: WorkspaceLocation to validate

        Raises:
            FileNotFoundError: If workspace doesn't exist
        """
        if not location.exists():
            if location.is_direct_path:
                raise FileNotFoundError(
                    f"Workspace path not found: {location.path}\n"
                    f"Please check that the path exists and is accessible."
                )
            else:
                raise FileNotFoundError(
                    f"Workspace '{location.name}' not found in manual workspaces.\n"
                    f"Expected location: {location.path}\n"
                    f"Use 'list' command to see available workspaces."
                )

    def validate_stage_outputs(self, location: WorkspaceLocation, stage_name: str) -> Path:
        """
        Validate that outputs from a specific stage exist.

        Args:
            location: WorkspaceLocation to check
            stage_name: Name of the stage to validate

        Returns:
            Path to the validated stage directory

        Raises:
            FileNotFoundError: If stage outputs don't exist
        """
        stage_dir = location.get_stage_dir(stage_name)

        if not stage_dir.exists():
            raise FileNotFoundError(
                f"Stage '{stage_name}' outputs not found for {location}.\n"
                f"Expected location: {stage_dir}\n"
                f"Please run the {stage_name} stage first."
            )

        return stage_dir
