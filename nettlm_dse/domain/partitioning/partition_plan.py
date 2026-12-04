"""
Partition Plan Data Structures

Represents partitioning configurations for tensors with validation metadata.
"""

from dataclasses import field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class PartitionPlan(BaseModel):
    """
    Represents a valid partitioning plan for a tensor.

    Used in Stage 3 to generate Stage 4 configurations.
    """

    tensor_name: str
    dim_sizes: List[int]
    core_allocation: Dict[int, List[int]]  # dimension → partition sizes per core
    dram_allocation: Optional[Dict[int, List[int]]] = None
    is_valid: bool = True
    constraint_reasons: List[str] = field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True

    @property
    def num_cores(self) -> int:
        """Calculate total number of cores from allocation"""
        if not self.core_allocation:
            return 1
        # Take max partition count across all dimensions
        return max(len(partitions) for partitions in self.core_allocation.values())

    @property
    def num_drams(self) -> int:
        """Calculate total number of DRAMs from allocation"""
        if not self.dram_allocation:
            return 1
        return max(len(partitions) for partitions in self.dram_allocation.values())

    def to_stage4_config(self) -> Dict[str, Any]:
        """
        Convert to Stage 4 configuration format.

        Returns:
            Dict with core_allocation and dram_allocation for mapping stage
        """
        config = {
            "tensor_name": self.tensor_name,
            "dim_sizes": self.dim_sizes,
            "core_allocation": {
                str(dim): partitions for dim, partitions in self.core_allocation.items()
            },
            "is_valid": self.is_valid,
            "constraint_reasons": self.constraint_reasons,
        }

        if self.dram_allocation:
            config["dram_allocation"] = {
                str(dim): partitions for dim, partitions in self.dram_allocation.items()
            }

        return config

    def validate_allocation(self) -> bool:
        """
        Validate that partition sizes sum to dimension sizes.

        Returns:
            True if all allocations are valid
        """
        # Validate core allocation
        for dim, partitions in self.core_allocation.items():
            if dim >= len(self.dim_sizes):
                return False
            if sum(partitions) != self.dim_sizes[dim]:
                return False

        # Validate DRAM allocation if present
        if self.dram_allocation:
            for dim, partitions in self.dram_allocation.items():
                if dim >= len(self.dim_sizes):
                    return False
                if sum(partitions) != self.dim_sizes[dim]:
                    return False

        return True

    def get_partition_count(self, dimension: int) -> int:
        """Get number of partitions for a specific dimension"""
        if dimension in self.core_allocation:
            return len(self.core_allocation[dimension])
        return 1

    def __repr__(self) -> str:
        return f"PartitionPlan(tensor={self.tensor_name}, cores={self.num_cores}, valid={self.is_valid})"
