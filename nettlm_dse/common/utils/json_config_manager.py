"""
Configuration management utilities for DSE framework

Provides centralized configuration loading, saving, and merging functionality
to reduce code duplication across stages.
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

import orjson


logger = logging.getLogger(__name__)


class ConfigManager:
    """Centralized configuration management for all stages"""

    @staticmethod
    def load_config(
        path: Union[str, Path], default: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Load configuration from JSON file with error handling

        Args:
            path: Path to configuration file
            default: Default configuration to return if file doesn't exist or on error

        Returns:
            Loaded configuration dictionary or default
        """
        config_path = Path(path)

        if not config_path.exists():
            if default is not None:
                logger.debug(f"Config file not found at {config_path}, using default")
                return default
            logger.warning(f"Configuration file not found: {config_path}")
            return {}

        try:
            with open(config_path, "rb") as f:
                config = orjson.loads(f.read())
            logger.debug(f"Loaded configuration from {config_path}")
            return config
        except orjson.JSONDecodeError as e:
            logger.error(f"Invalid JSON in {config_path}: {e}")
            if default is not None:
                return default
            raise
        except Exception as e:
            logger.error(f"Error loading config from {config_path}: {e}")
            if default is not None:
                return default
            raise

    @staticmethod
    def save_config(path: Union[str, Path], config: Dict[str, Any], indent: int = 2) -> None:
        """
        Save configuration to JSON file with error handling

        Args:
            path: Path to save configuration file
            config: Configuration dictionary to save
            indent: JSON indentation level
        """
        config_path = Path(path)

        # Create parent directories if they don't exist
        config_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(config_path, "wb") as f:
                option = orjson.OPT_INDENT_2 if indent else 0
                f.write(orjson.dumps(config, option=option))
            logger.debug(f"Saved configuration to {config_path}")
        except Exception as e:
            logger.error(f"Error saving config to {config_path}: {e}")
            raise

    @staticmethod
    def _sanitize_floats(obj: Any) -> Any:
        """Recursively replace nan/inf float values with None (JSON null)."""
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: ConfigManager._sanitize_floats(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [ConfigManager._sanitize_floats(v) for v in obj]
        return obj

    @staticmethod
    def save_config_compact(path: Union[str, Path], config: Dict[str, Any]) -> None:
        """
        Save configuration to JSON with short integer arrays on single lines.

        e.g. [\\n  1,\\n  512\\n] → [1, 512]
        """
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)

        raw = json.dumps(ConfigManager._sanitize_floats(config), indent=2, ensure_ascii=False)

        def _collapse(m: re.Match) -> str:
            return "[" + ", ".join(re.findall(r"-?\d+", m.group(0))) + "]"

        compact = re.sub(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]", _collapse, raw)
        config_path.write_text(compact, encoding="utf-8")
        logger.debug(f"Saved compact configuration to {config_path}")

    @staticmethod
    def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two configurations with deep merging of nested dictionaries

        Args:
            base: Base configuration
            override: Configuration to override base values

        Returns:
            Merged configuration dictionary
        """
        result = base.copy()

        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                # Recursively merge nested dictionaries
                result[key] = ConfigManager.merge_configs(result[key], value)
            else:
                # Override value
                result[key] = value

        return result
