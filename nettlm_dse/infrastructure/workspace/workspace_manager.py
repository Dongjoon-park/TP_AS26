"""
Workspace Manager

Manages workspace creation, directory structure, and state persistence
for manual mode operations.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import orjson

from nettlm_dse.common.exceptions import WorkspaceError

from .workspace_config import WorkspaceConfig


class WorkspaceManager:
    """Manages manual mode workspaces"""

    def __init__(self, workspaces_root: str = "workspaces/manual"):
        self.workspaces_root = Path(workspaces_root)
        self.logger = logging.getLogger(__name__)

        # Ensure workspaces root exists
        self.workspaces_root.mkdir(parents=True, exist_ok=True)

    def create_workspace(
        self, workspace_name: str, model: str, hardware: str, overwrite: bool = False
    ) -> WorkspaceConfig:
        """
        Create a new workspace

        Args:
            workspace_name: Name of the workspace
            model: Model identifier (e.g., 'bert-block')
            hardware: Hardware configuration (e.g., '16pe_4dram')
            overwrite: Whether to overwrite existing workspace

        Returns:
            WorkspaceConfig object
        """
        workspace_path = self.workspaces_root / workspace_name

        # Check if workspace already exists
        if workspace_path.exists():
            if not overwrite:
                raise WorkspaceError(
                    f"Workspace '{workspace_name}' already exists\n"
                    f"  Path: {workspace_path}\n"
                    f"  Solution: Use a different name or set overwrite=True\n"
                )
            # Overwriting is intentional when requested - no warning needed
            shutil.rmtree(workspace_path)

        # Create workspace directory structure
        self._create_directory_structure(workspace_path)

        # Load hardware preset and save as hardware.json
        hardware_details = self._load_hardware_preset(hardware)
        hardware_file = workspace_path / "hardware.json"
        with open(hardware_file, "wb") as f:
            f.write(orjson.dumps(hardware_details, option=orjson.OPT_INDENT_2))

        # Create workspace configuration (no hardware_details in config.json)
        config = WorkspaceConfig(workspace_name=workspace_name, model=model, hardware=hardware)
        config_file = workspace_path / "config.json"
        config.save(str(config_file))

        self.logger.info(f"Created workspace: {workspace_name} (hardware.json: {hardware})")
        return config

    def _load_hardware_preset(self, hardware: str) -> dict:
        """Load hardware preset from presets/hardware/"""
        from nettlm_dse.common.utils import ConfigManager

        hardware_file = f"presets/hardware/{hardware}.json"
        try:
            return ConfigManager.load_config(hardware_file)
        except Exception as e:
            self.logger.error(f"Failed to load hardware preset '{hardware}': {e}")
            raise WorkspaceError(f"Hardware preset '{hardware}' not found or invalid") from e

    def load_workspace(self, workspace_name: str) -> WorkspaceConfig:
        """
        Load an existing workspace

        Args:
            workspace_name: Name of the workspace

        Returns:
            WorkspaceConfig object
        """
        workspace_path = self.workspaces_root / workspace_name
        config_file = workspace_path / "config.json"

        if not config_file.exists():
            raise ValueError(f"Workspace '{workspace_name}' not found")

        return WorkspaceConfig.load(str(config_file))

    def load_workspace_from_path(self, workspace_path: Path) -> WorkspaceConfig:
        """
        Load workspace configuration from a direct path

        Args:
            workspace_path: Direct path to workspace directory

        Returns:
            WorkspaceConfig object
        """
        config_file = workspace_path / "config.json"

        if not config_file.exists():
            raise ValueError(f"No config.json found in workspace path '{workspace_path}'")

        return WorkspaceConfig.load(str(config_file))

    def list_workspaces(self) -> List[Dict[str, Any]]:
        """
        List all available workspaces

        Returns:
            List of workspace information dictionaries
        """
        workspaces = []

        for workspace_dir in self.workspaces_root.iterdir():
            if not workspace_dir.is_dir():
                continue

            config_file = workspace_dir / "config.json"
            if not config_file.exists():
                continue

            try:
                config = WorkspaceConfig.load(str(config_file))
                progress = config.get_progress_summary()
                workspaces.append(progress)
            except Exception:
                # Skip corrupted workspace silently - not critical
                continue

        return workspaces

    def delete_workspace(self, workspace_name: str, confirm: bool = False) -> bool:
        """
        Delete a workspace

        Args:
            workspace_name: Name of workspace to delete
            confirm: Whether deletion is confirmed

        Returns:
            True if deleted successfully
        """
        if not confirm:
            raise ValueError("Must set confirm=True to delete workspace")

        workspace_path = self.workspaces_root / workspace_name

        if not workspace_path.exists():
            raise WorkspaceError(
                f"Workspace '{workspace_name}' does not exist\n"
                f"  Expected path: {workspace_path}\n"
                f"  Solution: Create the workspace first or check the name\n"
            )

        try:
            shutil.rmtree(workspace_path)
            self.logger.info(f"Deleted workspace: {workspace_name}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete workspace {workspace_name}: {e}")
            return False

    def get_workspace_path(self, workspace_name: str) -> Path:
        """Get the full path to a workspace"""
        return self.workspaces_root / workspace_name

    def get_workspace_path_direct(self, workspace_path: Path) -> Path:
        """Get workspace path from direct path (validation only)"""
        if not workspace_path.exists():
            raise ValueError(f"Workspace path '{workspace_path}' does not exist")
        return workspace_path

    def get_stage_path(self, workspace_name: str, stage_name: str) -> Path:
        """Get the path to a specific stage directory"""
        stage_mapping = {
            "setup": "stage_1_setup",
            "filter_graph": "stage_2_filter_graph",
            "layer_grouping": "stage_3_layer_grouping",
            "simulation": "stage_4_simulation",
        }

        stage_dir = stage_mapping.get(stage_name)
        if not stage_dir:
            raise ValueError(f"Unknown stage: {stage_name}")

        return self.get_workspace_path(workspace_name) / stage_dir

    def save_stage_result(self, workspace_name: str, stage_name: str, filename: str, data: Any):
        """
        Save stage result to workspace

        Args:
            workspace_name: Name of workspace
            stage_name: Name of stage
            filename: Filename to save
            data: Data to save (will be JSON serialized)
        """
        stage_path = self.get_stage_path(workspace_name, stage_name)
        file_path = stage_path / filename

        try:
            if isinstance(data, (dict, list)):
                with open(file_path, "wb") as f:
                    f.write(orjson.dumps(data, option=orjson.OPT_INDENT_2))
            else:
                # Assume it's a string or has __str__ method
                with open(file_path, "w") as f:
                    f.write(str(data))

            self.logger.debug(f"Saved {filename} to {stage_path}")
        except Exception as e:
            self.logger.error(f"Failed to save {filename}: {e}")
            raise

    def load_stage_result(self, workspace_name: str, stage_name: str, filename: str) -> Any:
        """
        Load stage result from workspace

        Args:
            workspace_name: Name of workspace
            stage_name: Name of stage
            filename: Filename to load

        Returns:
            Loaded data
        """
        stage_path = self.get_stage_path(workspace_name, stage_name)
        file_path = stage_path / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            if filename.endswith(".json"):
                with open(file_path, "rb") as f:
                    return orjson.loads(f.read())
            else:
                with open(file_path, "rb") as f:
                    return f.read()
        except Exception as e:
            self.logger.error(f"Failed to load {filename}: {e}")
            raise

    def clean_workspace(self, workspace_name: str, from_stage: Optional[str] = None):
        """
        Clean workspace data from a specific stage onwards

        Args:
            workspace_name: Name of workspace
            from_stage: Stage to clean from (None = clean all stages)
        """
        workspace_path = self.get_workspace_path(workspace_name)
        config = self.load_workspace(workspace_name)

        if from_stage:
            # Reset config from this stage
            config.reset_from_stage(from_stage)
            config.save(str(workspace_path / "config.json"))

            # Clean directories from this stage onwards
            stage_order = ["setup", "filter_graph", "layer_grouping", "simulation"]
            start_index = stage_order.index(from_stage) if from_stage in stage_order else 0

            for i in range(start_index, len(stage_order)):
                stage_path = self.get_stage_path(workspace_name, stage_order[i])
                if stage_path.exists():
                    # Clear stage directory but keep the directory itself
                    for item in stage_path.iterdir():
                        if self._should_preserve_stage_file(stage_order[i], item):
                            continue
                        if item.is_file():
                            item.unlink()
                        elif item.is_dir():
                            shutil.rmtree(item)
        else:
            # Clean all stage directories and reset config
            config.reset_from_stage("setup")  # Reset all stages
            config.save(str(workspace_path / "config.json"))

            for stage_dir in workspace_path.iterdir():
                if stage_dir.is_dir() and stage_dir.name.startswith("stage_"):
                    stage_name = self._stage_name_from_dir(stage_dir.name)
                    for item in stage_dir.iterdir():
                        if self._should_preserve_stage_file(stage_name, item):
                            continue
                        if item.is_file():
                            item.unlink()
                        elif item.is_dir():
                            shutil.rmtree(item)

        self.logger.info(f"Cleaned workspace {workspace_name} from stage {from_stage or 'all'}")

    def _create_directory_structure(self, workspace_path: Path):
        """Create the standard workspace directory structure"""

        # Create main workspace directory
        workspace_path.mkdir(parents=True, exist_ok=True)

        # Create stage directories (top-level only)
        # Subdirectories will be created on-demand when each stage executes
        stage_dirs = [
            "stage_1_setup",
            "stage_2_filter_graph",
            "stage_3_layer_grouping",
            "stage_4_simulation",
        ]

        for stage_dir in stage_dirs:
            (workspace_path / stage_dir).mkdir(exist_ok=True)

    def _should_preserve_stage_file(self, stage_name: Optional[str], item: Path) -> bool:
        """Return True if the file should be preserved when cleaning stage output."""
        if not item.is_file():
            return False
        if item.name == "config.json":
            # Do not preserve stage-specific config.json for simulation stage
            return stage_name != "simulation"
        if stage_name == "simulation":
            if item.name == "vis_report_config.json":
                return True
            if item.name.startswith("vis_") and item.name.endswith("_config.json"):
                return True
        return False

    @staticmethod
    def _stage_name_from_dir(dir_name: str) -> Optional[str]:
        mapping = {
            "stage_1_setup": "setup",
            "stage_2_filter_graph": "filter_graph",
            "stage_3_layer_grouping": "layer_grouping",
            "stage_4_simulation": "simulation",
        }
        return mapping.get(dir_name)
