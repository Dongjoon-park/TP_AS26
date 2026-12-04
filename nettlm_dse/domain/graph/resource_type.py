"""
Resource type definitions for hardware allocation.
"""

from enum import Enum


class ResourceType(str, Enum):
    """Hardware resource types for operation execution."""

    CORE = "core"  # Processing Element - for compute operations
    DRAM = "dram"  # DRAM bank - for memory operations (READ/WRITE)
