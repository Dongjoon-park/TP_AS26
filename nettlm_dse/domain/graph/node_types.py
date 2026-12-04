"""
Node type definitions for the computation graph.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .operation_types import OperationType
from .resource_type import ResourceType


class PartitionInfo(BaseModel):
    """Partition information for a node (added in Stage 4)."""

    # Will be populated during partitioning stage
    partition_data: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        """Pydantic configuration."""

        validate_assignment = True
        extra = "forbid"


class OperationNode(BaseModel):
    """
    Unified operation node for all operations.

    Represents both compute operations (Core) and memory operations (DRAM).
    """

    node_id: str = Field(..., description="Unique node identifier")
    operation_type: OperationType = Field(..., description="Type of operation")
    resource_type: ResourceType = Field(..., description="Hardware resource type (Core or DRAM)")

    # Resource allocation (assigned in Stage 3)
    # logical_id: Optional[int] = Field(
    #     default=None, description="Logical resource ID (0-based for each resource type)"
    # )

    # ==========================================
    # Graph connectivity (all nodes)
    # ==========================================

    # Input edges in operand order (matches einsum_equation operands)
    input_edges: List[str] = Field(
        default_factory=list,
        description="Incoming edge IDs in order (matches einsum operand order for compute nodes)",
    )

    # Output edges
    output_edges: List[str] = Field(default_factory=list, description="Outgoing edge IDs")

    # ==========================================
    # Compute operation fields (resource_type = PE)
    # ==========================================

    # Einsum information - REQUIRED for compute operations
    # operand_dims, output_dims, dim_mapping can be derived from einsum_equation using einsum_parser
    einsum_equation: Optional[str] = Field(
        default=None, description="Einsum equation (e.g., 'abi,io->abo')"
    )

    # ==========================================
    # Computation metrics (added in Stage 1)
    # ==========================================

    ops: Optional[int] = Field(
        default=None, description="Number of operations (FLOPs for compute nodes)"
    )

    # Partitioning constraints for dimensions
    # Maps dimension labels (from einsum) to constraint types
    # Example: {"c": "no_split"} means dimension 'c' cannot be partitioned
    # Constraint types:
    #   - "no_split": dimension requires all data (e.g., normalization axis)
    #   - "reduction": dimension is reduced (e.g., matmul inner dimension)
    partition_constraints: Optional[Dict[str, str]] = Field(
        default=None,
        description="Partitioning constraints for each dimension (e.g., {'c': 'no_split'})",
    )

    # ==========================================
    # Common fields
    # ==========================================

    # Partition information (added in Stage 4)
    # partition_info: Optional[PartitionInfo] = Field(
    #     default=None, description="Partitioning information"
    # )

    # General metadata
    # metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    class Config:
        """Pydantic configuration."""

        use_enum_values = True
        validate_assignment = True
        extra = "forbid"
