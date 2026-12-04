"""
Workspace Configuration Management

Handles configuration and metadata for manual mode workspaces.
Uses Pydantic for type-safe validation and orjson for 2-3x faster JSON I/O.
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import orjson
from pydantic import BaseModel, Field


class WorkspaceConfig(BaseModel):
    """Configuration and metadata for a workspace (Pydantic model)"""

    workspace_name: str
    model: str
    hardware: str
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    current_stage: int = 0
    mode: str = "manual"

    # Stage tracking (4-stage pipeline: setup → filter_graph → layer_grouping → simulation)
    stages: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "setup": {"completed": False, "timestamp": None},
            "filter_graph": {"completed": False, "timestamp": None},
            "layer_grouping": {"completed": False, "timestamp": None},
            "simulation": {"completed": False, "timestamp": None},
        }
    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkspaceConfig":
        """Create config from dictionary (Pydantic automatic validation)"""
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary with last_updated timestamp"""
        data = self.model_dump()
        data["last_updated"] = datetime.now().isoformat()
        return data

    def mark_stage_completed(self, stage_name: str):
        """Mark a stage as completed"""
        if stage_name in self.stages:
            self.stages[stage_name]["completed"] = True
            self.stages[stage_name]["timestamp"] = datetime.now().isoformat()

            # Update current stage
            stage_order = list(self.stages.keys())
            if stage_name in stage_order:
                self.current_stage = stage_order.index(stage_name) + 1

    def is_stage_completed(self, stage_name: str) -> bool:
        """Check if a stage is completed"""
        return self.stages.get(stage_name, {}).get("completed", False)

    def get_next_stage(self) -> Optional[str]:
        """Get the next stage to execute"""
        stage_order = list(self.stages.keys())
        for stage in stage_order:
            if not self.is_stage_completed(stage):
                return stage
        return None  # All stages completed

    def reset_from_stage(self, stage_name: str):
        """Reset progress from a specific stage onwards"""
        stage_order = list(self.stages.keys())
        if stage_name in stage_order:
            start_index = stage_order.index(stage_name)
            for i in range(start_index, len(stage_order)):
                stage = stage_order[i]
                self.stages[stage]["completed"] = False
                self.stages[stage]["timestamp"] = None
            self.current_stage = start_index

    def get_progress_summary(self) -> Dict[str, Any]:
        """Get a summary of progress"""
        completed_stages = [name for name, info in self.stages.items() if info["completed"]]

        return {
            "workspace": self.workspace_name,
            "model": self.model,
            "hardware": self.hardware,
            "total_stages": len(self.stages),
            "completed_stages": len(completed_stages),
            "progress_percentage": len(completed_stages) / len(self.stages) * 100,
            "current_stage": self.current_stage,
            "next_stage": self.get_next_stage(),
            "completed_stage_names": completed_stages,
        }

    def save(self, config_file: str):
        """Save configuration to file (using orjson for fast I/O)"""
        try:
            with open(config_file, "wb") as f:
                f.write(orjson.dumps(self.to_dict(), option=orjson.OPT_INDENT_2))
        except Exception as e:
            logging.error(f"Failed to save workspace config: {e}")
            raise

    @classmethod
    def load(cls, config_file: str) -> "WorkspaceConfig":
        """Load configuration from file (using orjson for fast I/O)"""
        try:
            with open(config_file, "rb") as f:
                data = orjson.loads(f.read())
            return cls.from_dict(data)
        except Exception as e:
            logging.error(f"Failed to load workspace config: {e}")
            raise
