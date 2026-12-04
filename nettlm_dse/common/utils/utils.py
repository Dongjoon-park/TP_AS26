"""
Common utilities consolidated from multiple small utility files.
Includes operation detection, configuration management, and other helpers.
"""

from pathlib import Path
from typing import Any, Dict, Set

import orjson


# ============================================================================
# Operation Utilities (from operation_utils.py)
# ============================================================================

# Weight operation types (case-insensitive)
WEIGHT_OPERATION_TYPES: Set[str] = {"weight_read", "getattr", "get_attr", "parameter"}


def is_weight_operation(operation_type: str) -> bool:
    """
    Check if operation type represents a weight/parameter operation.

    Args:
        operation_type: Operation type string (case-insensitive)

    Returns:
        True if operation is a weight operation
    """
    return operation_type.lower() in WEIGHT_OPERATION_TYPES


# ============================================================================
# Configuration Manager (from config_manager.py)
# ============================================================================


class ConfigManager:
    """Fast JSON config file manager using orjson"""

    @staticmethod
    def load_config(config_path: Path) -> Dict[str, Any]:
        """
        Load configuration from JSON file.

        Uses orjson for 2-3x faster deserialization.
        """
        with open(config_path, "rb") as f:
            return orjson.loads(f.read())

    @staticmethod
    def save_config(config_path: Path, config_data: Dict[str, Any]) -> None:
        """
        Save configuration to JSON file.

        Uses orjson for 2-3x faster serialization with 2-space indentation.
        """
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "wb") as f:
            f.write(orjson.dumps(config_data, option=orjson.OPT_INDENT_2))
