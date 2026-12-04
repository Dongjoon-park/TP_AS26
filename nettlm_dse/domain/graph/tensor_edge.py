"""
Tensor edge definitions for data flow in the computation graph.
"""

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class TensorEdge(BaseModel):
    """
    Tensor edge representing data flow between operations.

    Uses tensor_ref to reference TensorRegistry instead of duplicating
    tensor information across edges.
    """

    edge_id: str = Field(..., description="Unique edge identifier")
    source_node: str = Field(..., description="Source node ID (producer)")
    target_node: str = Field(..., description="Target node ID (consumer)")

    # ==========================================
    # TensorRegistry reference
    # ==========================================

    tensor_ref: str = Field(..., description="Reference to tensor in TensorRegistry (tensor_name)")

    # ==========================================
    # Transform chain (tensor transformations along this edge)
    # ==========================================

    transform_chain: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Transform operations applied to tensor along this edge",
    )
    # Structure:
    # {
    #   "ops": [
    #     {"op": "reshape", "args": [2, 4, 8]},
    #     {"op": "transpose", "dims": [0, 2, 1]},
    #     ...
    #   ],
    #   "shapes": [
    #     [8, 4],        # shape before first transform
    #     [2, 4, 8],     # shape after reshape
    #     [2, 8, 4],     # shape after transpose
    #     ...
    #   ],
    #   "constraints": {  # partitioning constraints
    #     "dim_constraints": {...},
    #     "hierarchical": [...]
    #   }
    # }

    # ==========================================
    # Partition information (added in Stage 4)
    # ==========================================

    # partition_info: Optional[Dict[str, Any]] = Field(
    #     default=None, description="Partition information for this edge"
    # )

    class Config:
        """Pydantic configuration."""

        validate_assignment = True
        extra = "forbid"
