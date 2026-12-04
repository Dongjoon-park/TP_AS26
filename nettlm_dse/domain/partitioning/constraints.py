"""
Partition Constraint Data Models

Defines atomic and hierarchical constraints for tensor partitioning.
Used by TensorPartitioner to generate valid partition plans.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class AtomicConstraint:
    """Individual dimension atomic unit constraint"""

    dimension: int
    size: int  # Dimension size
    atomic_unit: int  # Minimum partition unit
    max_partitions: int  # Maximum number of partitions
    reasoning: str  # Why this constraint exists

    def can_partition(self, num_partitions: int) -> bool:
        """
        Check if this dimension can be partitioned into num_partitions.

        For aligned constraints (atomic_unit < size):
        - Each partition must be a multiple of atomic_unit
        - Total must equal size
        - Example: size=512, atomic_unit=64, num_partitions=6
          → Valid: [128,128,64,64,64,64] (all multiples of 64, sum=512)

        For no_split constraints (atomic_unit = size):
        - Only 1 partition allowed
        """
        if num_partitions > self.max_partitions:
            return False

        if num_partitions <= 0:
            return False

        # Check if we can distribute size into num_partitions units of atomic_unit
        # size must be divisible by atomic_unit
        if self.size % self.atomic_unit != 0:
            return False

        # Calculate how many atomic units we have
        num_atomic_units = self.size // self.atomic_unit

        # We need at least num_partitions atomic units (one per partition)
        return num_atomic_units >= num_partitions

    def get_valid_partitions(self) -> List[int]:
        """Get all valid partition counts for this dimension"""
        valid = []
        for p in range(1, self.max_partitions + 1):
            if self.can_partition(p):
                valid.append(p)
        return valid


@dataclass
class HierarchicalConstraint:
    """Cross-dimension relationship constraint"""

    parent_dimension: Optional[int]
    child_dimensions: List[int]
    rule_type: str  # "complete", "proportional", "independent", "conditional_atomic"
    relationship: str  # "split_from", "merge_to", "permute_with"
    reasoning: str  # Why this constraint exists
    metadata: Optional[Dict[str, Any]] = None  # Additional context

    def validate_partition_combination(self, partition_plan: Dict[int, int]) -> bool:
        """Validate if partition plan satisfies this hierarchical constraint"""
        if self.rule_type == "complete":
            return self._validate_complete_rule(partition_plan)
        elif self.rule_type == "proportional":
            return self._validate_proportional_rule(partition_plan)
        elif self.rule_type == "conditional_atomic":
            return self._validate_conditional_atomic_rule(partition_plan)
        return True

    def _validate_complete_rule(self, partition_plan: Dict[int, int]) -> bool:
        """Complete rule: to partition children, parent must be atomic"""
        if self.parent_dimension is None:
            return True

        parent_partitions = partition_plan.get(self.parent_dimension, 1)
        child_partitions = [partition_plan.get(dim, 1) for dim in self.child_dimensions]

        # If any child is partitioned, parent must not be partitioned
        if any(cp > 1 for cp in child_partitions):
            return parent_partitions == 1
        return True

    def _validate_proportional_rule(self, partition_plan: Dict[int, int]) -> bool:
        """Proportional rule: maintain factor relationships"""
        if not self.metadata or "factors" not in self.metadata:
            return True

        factors = self.metadata["factors"]
        child_partitions = [partition_plan.get(dim, 1) for dim in self.child_dimensions]

        # Check if partition ratios match factor ratios
        if len(child_partitions) != len(factors):
            return True

        # For merge operations, ensure partitions respect factor structure
        for partition, factor in zip(child_partitions, factors):
            if partition > 1 and factor % partition != 0:
                return False

        return True

    def _validate_conditional_atomic_rule(self, partition_plan: Dict[int, int]) -> bool:
        """
        Conditional atomic rule for complex dimension relationships.

        This rule is currently unused as Stage 2 constraints handle
        all necessary validation through atomic constraints.
        """
        if self.parent_dimension is None or not self.metadata:
            return True

        parent_size = self.metadata.get("parent_size")
        parent_partition = partition_plan.get(self.parent_dimension, 1)

        # Determine which rule to apply based on metadata
        rule_direction = self.metadata.get("rule_direction", "parent_to_child")

        if rule_direction == "parent_to_child":
            # If parent not atomic (partial partition), child cannot partition
            is_atomic = parent_partition == 1 or parent_partition == parent_size
            if not is_atomic:
                for child_dim in self.child_dimensions:
                    if child_dim == self.parent_dimension:
                        continue
                    child_partition = partition_plan.get(child_dim, 1)
                    if child_partition > 1:
                        return False

        elif rule_direction == "child_to_parent":
            # If parent (trigger) is partitioned, child must be atomic
            if parent_partition > 1:
                for child_dim in self.child_dimensions:
                    child_partition = partition_plan.get(child_dim, 1)
                    child_size = self.metadata.get("child_size", parent_size)
                    is_atomic = child_partition == 1 or child_partition == child_size
                    if not is_atomic:
                        return False

        return True


@dataclass
class TensorPartitioningConstraint:
    """Complete constraint information for a tensor with valid partition combinations"""

    tensor_name: str
    tensor_shape: List[int]
    atomic_constraints: List[AtomicConstraint]
    hierarchical_constraints: List[HierarchicalConstraint]
    producer_operation: str
    consumer_operations: List[str]
