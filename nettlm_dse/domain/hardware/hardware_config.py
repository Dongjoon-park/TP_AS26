"""
Hardware configuration utilities for DSE framework

Provides centralized hardware configuration management including
Core/DRAM positioning, validation, and common hardware-related calculations.
"""

import logging
from typing import Any, ClassVar, Dict, List, Tuple

from pydantic import BaseModel, Field, model_validator


logger = logging.getLogger(__name__)


class HardwareConfig(BaseModel):
    """
    Unified hardware configuration with Core and DRAM management

    This class consolidates hardware configuration and defaults,
    eliminating the need for separate HardwareDefaults class.

    Attributes:
        num_cores: Number of processing elements (Cores)
        num_dram: Number of DRAM units
        grid_x: Grid width for NoC topology
        grid_y: Grid height for NoC topology

    Class Variables (Defaults):
        DEFAULT_NUM_CORES: Default number of Cores (16)
        DEFAULT_NUM_DRAM: Default number of DRAMs (4)
        DEFAULT_BALANCE_STRATEGY: Default balancing strategy
    """

    num_cores: int = Field(..., gt=0, description="Number of processing elements (Cores)")
    num_dram: int = Field(..., gt=0, description="Number of DRAM units")
    grid_x: int = Field(..., gt=0, description="Grid width for NoC topology")
    grid_y: int = Field(..., gt=0, description="Grid height for NoC topology")

    # Default values as class variables (replacing HardwareDefaults)
    DEFAULT_NUM_CORES: ClassVar[int] = 16
    DEFAULT_NUM_DRAM: ClassVar[int] = 4
    DEFAULT_BALANCE_STRATEGY: ClassVar[str] = "output_balanced"

    class Config:
        """Pydantic configuration for optimal performance"""

        validate_assignment = True  # Validate on field assignment
        extra = "forbid"  # Prevent unexpected fields
        frozen = False  # Allow modification after creation

    @model_validator(mode="after")
    def validate_grid_capacity(self):
        """Validate that grid can accommodate all units"""
        grid_capacity = self.grid_x * self.grid_y
        total_units = self.num_cores + self.num_dram
        if grid_capacity < total_units:
            raise ValueError(
                f"Grid {self.grid_x}x{self.grid_y} (capacity: {grid_capacity}) "
                f"cannot accommodate {total_units} units"
            )
        return self

    @property
    def dram_offset(self) -> int:
        """Get the offset for DRAM IDs (DRAMs start after Cores)"""
        return self.num_cores

    @property
    def total_units(self) -> int:
        """Get total number of hardware units (Cores + DRAMs)"""
        return self.num_cores + self.num_dram

    @classmethod
    def get_defaults(cls) -> "HardwareConfig":
        """Create a HardwareConfig instance with default values

        Returns:
            HardwareConfig with default 16 Cores and 4 DRAMs in a 5x4 grid
        """
        # Calculate grid dimensions for default configuration (16 Cores + 4 DRAMs = 20 units)
        grid_x = 5  # Good for 20 units (16+4)
        grid_y = 4

        return cls(
            num_cores=cls.DEFAULT_NUM_CORES,
            num_dram=cls.DEFAULT_NUM_DRAM,
            grid_x=grid_x,
            grid_y=grid_y,
        )

    def generate_core_positions(self) -> List[int]:
        """
        Generate list of Core position IDs with constraint-aware placement
        Cores are placed in the middle columns of the grid

        Returns:
            List of Core positions in grid
        """
        positions = []

        # Cores are placed in middle columns (columns 1 to grid_x-2)
        # Iterate row by row, column by column (excluding first and last columns)
        for row in range(self.grid_y):
            for col in range(1, self.grid_x - 1):  # Skip first and last columns (for DRAMs)
                position = row * self.grid_x + col
                positions.append(position)
                if len(positions) >= self.num_cores:
                    return positions[: self.num_cores]

        return positions[: self.num_cores]

    def generate_dram_positions(self) -> List[int]:
        """
        Generate list of DRAM position IDs with left-right placement constraint
        DRAMs are placed in the leftmost and rightmost columns

        Returns:
            List of DRAM positions in grid
        """
        positions = []
        drams_per_side = self.num_dram // 2

        # Place DRAMs on the left column (column 0)
        for row in range(min(drams_per_side, self.grid_y)):
            position = row * self.grid_x + 0  # Column 0
            positions.append(position)

        # Place DRAMs on the right column (column grid_x-1)
        for row in range(min(drams_per_side, self.grid_y)):
            position = row * self.grid_x + (self.grid_x - 1)  # Last column
            positions.append(position)

        return positions[: self.num_dram]

    def get_dram_ids(self) -> List[int]:
        """
        Get list of DRAM IDs (same as positions for compatibility)

        Returns:
            List of DRAM IDs
        """
        return self.generate_dram_positions()

    def get_core_id_range(self) -> Tuple[int, int]:
        """
        Get the valid range for Core IDs

        Returns:
            Tuple of (min_core_id, max_core_id)
        """
        return (0, self.num_cores - 1)

    def get_dram_id_range(self) -> Tuple[int, int]:
        """
        Get the valid range for DRAM IDs

        Returns:
            Tuple of (min_dram_id, max_dram_id)
        """
        return (self.num_cores, self.num_cores + self.num_dram - 1)

    def is_valid_core_id(self, core_id: int) -> bool:
        """Check if a Core ID is valid"""
        return 0 <= core_id < self.num_cores

    def is_valid_dram_id(self, dram_id: int) -> bool:
        """Check if a DRAM ID is valid"""
        min_id, max_id = self.get_dram_id_range()
        return min_id <= dram_id <= max_id

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary representation

        Returns:
            Dictionary with hardware configuration
        """
        # Use Pydantic's model_dump and add computed properties
        data = self.model_dump()
        data["total_positions"] = self.total_units
        data["dram_offset"] = self.dram_offset
        return data

    @classmethod
    def from_preset(cls, preset: Dict[str, Any]) -> "HardwareConfig":
        """
        Create HardwareConfig from hardware preset format

        Args:
            preset: Hardware preset dictionary

        Returns:
            HardwareConfig instance
        """
        # Handle different preset formats
        if "components" in preset and "grid_config" in preset:
            # New format from hardware presets
            return cls(
                num_cores=preset["components"].get("num_cores", 0),
                num_dram=preset["components"].get("num_drams", 0),
                grid_x=preset["grid_config"].get("grid_x", 0),
                grid_y=preset["grid_config"].get("grid_y", 0),
            )
        else:
            # Direct format or legacy format
            return cls.model_validate(preset)

    def get_core_mapping(self) -> Dict[int, Dict[str, Any]]:
        """
        Get Core mapping configuration

        Returns:
            Dictionary mapping Core IDs to their configuration
        """
        return {core_id: {"type": "core", "position": core_id} for core_id in range(self.num_cores)}

    def get_dram_mapping(self) -> Dict[int, Dict[str, Any]]:
        """
        Get DRAM mapping configuration

        Returns:
            Dictionary mapping DRAM IDs to their configuration
        """
        return {
            dram_id: {"type": "DRAM", "position": self.num_cores + i}
            for i, dram_id in enumerate(range(self.num_dram))
        }

    def get_full_mapping(self) -> Dict[str, Any]:
        """
        Get complete hardware mapping configuration

        Returns:
            Dictionary with complete hardware mapping
        """
        return {
            "hardware": self.to_dict(),
            "core_mapping": self.get_core_mapping(),
            "dram_mapping": self.get_dram_mapping(),
        }

    def __str__(self) -> str:
        """String representation"""
        return (
            f"HardwareConfig(cores={self.num_cores}, dram={self.num_dram}, "
            f"grid={self.grid_x}x{self.grid_y})"
        )

    def __repr__(self) -> str:
        """Detailed string representation"""
        return (
            f"HardwareConfig(num_cores={self.num_cores}, num_dram={self.num_dram}, "
            f"grid_x={self.grid_x}, grid_y={self.grid_y})"
        )
