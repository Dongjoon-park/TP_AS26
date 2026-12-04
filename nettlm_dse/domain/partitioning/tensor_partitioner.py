"""
Tensor Partitioner

Generates all valid partitioning combinations for tensors based on constraints.
Integrates with pattern-based constraint analyzer and supports non-divisor partitioning.
"""

import logging
from itertools import product
from typing import Any, Dict, List, Optional

from nettlm_dse.domain.partitioning.constraints import (
    AtomicConstraint,
    TensorPartitioningConstraint,
)
from nettlm_dse.domain.partitioning.core_factorization import CoreFactorizer
from nettlm_dse.domain.partitioning.partition_generator import (
    PartitionGenerator,
    get_valid_partition_counts,
)
from nettlm_dse.domain.partitioning.partition_plan import PartitionPlan
from nettlm_dse.domain.partitioning.partition_utils import simple_partition


class TensorPartitioner:
    """
    Generate valid partitioning combinations for tensors.

    Usage in Stage 3:
        partitioner = TensorPartitioner()
        plans = partitioner.generate_valid_partitions(
            tensor_name="matmul_1_output",
            dim_sizes=[64, 8, 512, 64],
            num_partitions=6,
            storage_type="core"  # or "dram"
        )
        selected_plan = select_best_plan(plans)  # DSE algorithm chooses
        stage4_config = selected_plan.to_stage4_config()
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.partition_generator = PartitionGenerator()
        self.core_factorizer = CoreFactorizer()

    def generate_valid_partitions(
        self,
        tensor_name: str,
        dim_sizes: List[int],
        num_partitions: int,
        storage_type: str = "core",
        producer_operation: str = "",
        consumer_operations: Optional[List[str]] = None,
        transform_chain: Optional[List[Dict[str, Any]]] = None,
        max_plans: Optional[int] = 1000,
        partition_constraints: Optional[Dict[str, str]] = None,
        einsum_labels: Optional[str] = None,
    ) -> List[PartitionPlan]:
        """
        Generate all valid partitioning combinations for a tensor.

        Args:
            tensor_name: Name of tensor (e.g., "matmul_1_output")
            dim_sizes: Dimension sizes (e.g., [64, 8, 512, 64])
            num_partitions: Number of storage units (cores or DRAMs)
            storage_type: "core" or "dram" (default: "core")
            producer_operation: Operation that produces this tensor
            consumer_operations: Operations that consume this tensor
            transform_chain: Transform operations applied to tensor
            max_plans: Maximum number of plans to generate (None for unlimited)
            partition_constraints: Optional constraints dict from Stage 2 (e.g., {'b': 'no_split', 'o': 'aligned:64'})
            einsum_labels: Optional einsum labels for constraint mapping (e.g., 'bso')

        Returns:
            List of valid PartitionPlan objects
        """
        if consumer_operations is None:
            consumer_operations = []
        if transform_chain is None:
            transform_chain = []

        self.logger.info(
            f"Generating partitions for {tensor_name} with {num_partitions} {storage_type}s"
        )

        # Get constraints from Stage 2
        if partition_constraints is not None and einsum_labels is not None:
            # Use constraints from Stage 2
            self.logger.info(f"Using partition_constraints from Stage 2: {partition_constraints}")
            constraint = self.parse_partition_constraints(
                partition_constraints, dim_sizes, einsum_labels
            )
        else:
            # No constraints - all dimensions are free to partition
            self.logger.info("No partition constraints - all dimensions freely partitionable")
            constraint = TensorPartitioningConstraint(
                tensor_name=tensor_name,
                tensor_shape=dim_sizes,
                atomic_constraints=[],  # No constraints
                hierarchical_constraints=[],
                producer_operation=producer_operation,
                consumer_operations=consumer_operations,
            )

        # Generate all possible partition count combinations using factorization
        partition_combinations = self._generate_partition_combinations_fast(
            dim_sizes, num_partitions, constraint
        )

        self.logger.info(
            f"Generated {len(partition_combinations)} partition count combinations (factorization method)"
        )

        # For each combination, generate actual partition size distributions
        valid_plans = []
        for partition_counts in partition_combinations:
            # Generate all size distributions for this partition count combination
            size_distributions = self._generate_size_distributions(
                dim_sizes, partition_counts, constraint
            )

            for core_allocation in size_distributions:
                # For DRAM storage, use same allocation as core
                # For core storage, DRAM allocation is None (handled by Stage4LPSMGenerator)
                allocation_to_use = core_allocation if storage_type == "dram" else None
                
                # Create partition plan
                plan = PartitionPlan(
                    tensor_name=tensor_name,
                    dim_sizes=dim_sizes,
                    core_allocation=core_allocation,
                    # DRAM allocation for DSE: same dimensions as core allocation
                    # Manual Pipeline: Stage4LPSMGenerator handles DRAM round-robin assignment
                    dram_allocation=allocation_to_use if storage_type == "dram" else None,
                    is_valid=True,
                    constraint_reasons=[],
                )

                # Validate against constraints
                if self._validate_plan(plan, constraint):
                    valid_plans.append(plan)

                    # Check max_plans limit
                    if max_plans and len(valid_plans) >= max_plans:
                        self.logger.debug(f"Reached max_plans limit of {max_plans}")
                        return valid_plans

        self.logger.info(f"Generated {len(valid_plans)} valid partition plans")
        return valid_plans

    def _generate_partition_combinations_fast(
        self, dim_sizes: List[int], num_partitions: int, constraint: TensorPartitioningConstraint
    ) -> List[Dict[int, int]]:
        """
        Generate partition combinations using core factorization (FAST).

        Instead of Cartesian product (N^D combinations),
        generates only factorizations of num_partitions (much fewer).

        Example:
            6 cores, 4 dims → 9 combinations (instead of 6^4 = 1296)
        """
        # Use core factorization to get valid partition count combinations
        # Dim0 (batch) is always 1
        raw_factorizations = self.core_factorizer.factorize_with_constraints(
            num_partitions, dim_sizes, fixed_dims={0: 1}
        )

        # Filter by atomic constraints (max_partitions and can_partition) and hierarchical constraints
        valid_combinations = []
        for partition_counts in raw_factorizations:
            # Check atomic constraints
            valid_atomic = True
            for ac in constraint.atomic_constraints:
                num_partitions = partition_counts.get(ac.dimension, 1)
                # Check both max_partitions and can_partition (divisibility + atomic_unit)
                if num_partitions > ac.max_partitions or not ac.can_partition(num_partitions):
                    valid_atomic = False
                    break

            if not valid_atomic:
                continue

            # Check hierarchical constraints
            if self._validate_partition_counts(partition_counts, constraint):
                valid_combinations.append(partition_counts)

        return valid_combinations

    def _generate_partition_combinations(
        self, dim_sizes: List[int], num_partitions: int, constraint: TensorPartitioningConstraint
    ) -> List[Dict[int, int]]:
        """
        Generate all valid combinations of partition counts for dimensions.

        Args:
            dim_sizes: Dimension sizes
            num_partitions: Number of storage units (cores or DRAMs)
            constraint: Tensor constraints

        Returns:
            List of partition count combinations
            Example: [{0: 1, 1: 2, 2: 4, 3: 1}, {0: 1, 1: 4, 2: 2, 3: 1}, ...]
        """
        # For each dimension, get valid partition counts
        dim_partition_options = {}
        for dim_idx, dim_size in enumerate(dim_sizes):
            # IMPORTANT: Batch dimension (Dim0) is always fixed to 1 partition
            if dim_idx == 0:
                dim_partition_options[dim_idx] = [1]
                continue

            # Get atomic constraint for this dimension
            atomic_constraint = None
            for ac in constraint.atomic_constraints:
                if ac.dimension == dim_idx:
                    atomic_constraint = ac
                    break

            if atomic_constraint:
                # Use constraint's max_partitions
                valid_counts = get_valid_partition_counts(dim_size, num_partitions)
                # Filter by atomic constraint
                valid_counts = [c for c in valid_counts if c <= atomic_constraint.max_partitions]
            else:
                # No constraint, all counts up to min(dim_size, num_partitions) are valid
                valid_counts = get_valid_partition_counts(dim_size, num_partitions)

            dim_partition_options[dim_idx] = valid_counts

        # Generate all combinations
        dimension_indices = sorted(dim_partition_options.keys())
        option_lists = [dim_partition_options[dim] for dim in dimension_indices]

        combinations = []
        for combo in product(*option_lists):
            partition_counts = dict(zip(dimension_indices, combo))

            # Validate against hierarchical constraints
            if self._validate_partition_counts(partition_counts, constraint):
                combinations.append(partition_counts)

        return combinations

    def _validate_partition_counts(
        self, partition_counts: Dict[int, int], constraint: TensorPartitioningConstraint
    ) -> bool:
        """
        Validate partition counts against hierarchical constraints.

        Args:
            partition_counts: {dimension: partition_count}
            constraint: Tensor constraints

        Returns:
            True if valid
        """
        for hier_constraint in constraint.hierarchical_constraints:
            if not hier_constraint.validate_partition_combination(partition_counts):
                return False
        return True

    def _generate_size_distributions(
        self,
        dim_sizes: List[int],
        partition_counts: Dict[int, int],
        constraint: TensorPartitioningConstraint,
    ) -> List[Dict[int, List[int]]]:
        """
        Generate size distribution respecting atomic_unit constraints.

        Args:
            dim_sizes: Dimension sizes [64, 8, 512, 64]
            partition_counts: {0: 1, 1: 6, 2: 1, 3: 1}
            constraint: Tensor partitioning constraints

        Returns:
            Single allocation (just one way to partition)
            Example: [{0: [64], 1: [2,2,1,1,1,1], 2: [512], 3: [64]}]

        For aligned constraints (e.g., aligned:64):
            - Partitions must be multiples of atomic_unit
            - Example: 512 into 6 parts with atomic_unit=64
              → [128, 128, 64, 64, 64, 64] (not [86, 86, 85, 85, 85, 85])
        """
        # Build constraint lookup for fast access
        atomic_constraints_map = {ac.dimension: ac for ac in constraint.atomic_constraints}

        # Use simple partition for each dimension
        allocation = {}
        for dim_idx, dim_size in enumerate(dim_sizes):
            num_parts = partition_counts.get(dim_idx, 1)

            # Check if this dimension has an atomic constraint
            if dim_idx in atomic_constraints_map:
                ac = atomic_constraints_map[dim_idx]
                # Partition respecting atomic_unit
                partition = self._partition_with_atomic_unit(dim_size, num_parts, ac.atomic_unit)
            else:
                # Simple partition: quotient + remainder distribution
                partition = simple_partition(dim_size, num_parts)

            if not partition:
                # Can't partition
                return []

            allocation[dim_idx] = partition

        # Return single allocation (no more Cartesian product!)
        return [allocation]

    def _partition_with_atomic_unit(
        self, total: int, num_parts: int, atomic_unit: int
    ) -> List[int]:
        """
        Partition total into num_parts where each part is a multiple of atomic_unit.

        Args:
            total: Total size (e.g., 512)
            num_parts: Number of partitions (e.g., 6)
            atomic_unit: Minimum unit size (e.g., 64)

        Returns:
            List of partition sizes (e.g., [128, 128, 64, 64, 64, 64])

        Algorithm:
            1. Convert to atomic units: 512 / 64 = 8 units
            2. Distribute 8 units into 6 parts: [2, 2, 1, 1, 1, 1]
            3. Convert back: [128, 128, 64, 64, 64, 64]
        """
        if total % atomic_unit != 0:
            # Total not divisible by atomic_unit
            return []

        # Convert to atomic units
        num_atomic_units = total // atomic_unit

        if num_atomic_units < num_parts:
            # Not enough units for each partition
            return []

        # Distribute atomic units using simple partition
        unit_distribution = simple_partition(num_atomic_units, num_parts)

        if not unit_distribution:
            return []

        # Convert back to actual sizes
        partition_sizes = [units * atomic_unit for units in unit_distribution]

        return partition_sizes

    def _validate_plan(self, plan: PartitionPlan, constraint: TensorPartitioningConstraint) -> bool:
        """
        Validate a complete partition plan.

        Args:
            plan: PartitionPlan to validate
            constraint: Tensor constraints

        Returns:
            True if plan is valid
        """
        # Basic validation
        if not plan.validate_allocation():
            plan.is_valid = False
            plan.constraint_reasons.append("Partition sizes don't sum to dimension sizes")
            return False

        # Extract partition counts from allocation
        partition_counts = {
            dim: len(partitions) for dim, partitions in plan.core_allocation.items()
        }

        # Validate hierarchical constraints
        for hier_constraint in constraint.hierarchical_constraints:
            if not hier_constraint.validate_partition_combination(partition_counts):
                plan.is_valid = False
                plan.constraint_reasons.append(f"Violated constraint: {hier_constraint.reasoning}")
                return False

        return True

    def parse_partition_constraints(
        self,
        partition_constraints: Dict[str, str],
        dim_sizes: List[int],
        einsum_labels: str,
    ) -> TensorPartitioningConstraint:
        """
        Parse partition constraints from Stage 2 format into TensorPartitioningConstraint.

        Converts constraint dict format to AtomicConstraint objects.

        Args:
            partition_constraints: Constraint dict from Stage 2 (e.g., {'b': 'no_split', 'o': 'aligned:64'})
            dim_sizes: Dimension sizes (e.g., [1, 512, 512])
            einsum_labels: Einsum labels (e.g., 'bso')

        Returns:
            TensorPartitioningConstraint with AtomicConstraints

        Examples:
            Input: {'b': 'no_split', 'o': 'aligned:64'}, [1, 512, 512], 'bso'
            Output: TensorPartitioningConstraint with:
                - dim 0 ('b'): AtomicConstraint(0, 1, atomic_unit=1, max_partitions=1)
                - dim 2 ('o'): AtomicConstraint(2, 512, atomic_unit=64, max_partitions=8)
        """
        # Build label-to-dimension mapping
        label_to_dim = {label: idx for idx, label in enumerate(einsum_labels)}

        atomic_constraints = []

        for label, constraint_str in partition_constraints.items():
            if label not in label_to_dim:
                self.logger.debug(
                    f"Label '{label}' in constraints not found in einsum '{einsum_labels}'"
                )
                continue

            dim_idx = label_to_dim[label]
            dim_size = dim_sizes[dim_idx]

            if constraint_str == "no_split":
                # No split: atomic_unit = dim_size, max_partitions = 1
                atomic_constraint = AtomicConstraint(
                    dimension=dim_idx,
                    size=dim_size,
                    atomic_unit=dim_size,
                    max_partitions=1,
                    reasoning=f"Stage 2 constraint: {label}={constraint_str}",
                )
                self.logger.debug(
                    f"Dim {dim_idx} ('{label}'): no_split → atomic_unit={dim_size}, max_partitions=1"
                )
                

            elif constraint_str.startswith("aligned:"):
                # Aligned constraint: aligned:N means atomic_unit = N
                atomic_unit = int(constraint_str.split(":")[1])
                max_partitions = dim_size // atomic_unit

                atomic_constraint = AtomicConstraint(
                    dimension=dim_idx,
                    size=dim_size,
                    atomic_unit=atomic_unit,
                    max_partitions=max_partitions,
                    reasoning=f"Stage 2 constraint: {label}={constraint_str}",
                )
                self.logger.debug(
                    f"Dim {dim_idx} ('{label}'): aligned:{atomic_unit} → "
                    f"atomic_unit={atomic_unit}, max_partitions={max_partitions}"
                )

            else:
                self.logger.warning(
                    f"Unknown constraint format: '{constraint_str}' for label '{label}'"
                )
                continue

            atomic_constraints.append(atomic_constraint)

        # Create TensorPartitioningConstraint
        # No hierarchical constraints from Stage 2 format (they are implicit in atomic constraints)
        return TensorPartitioningConstraint(
            tensor_name="",  # Not needed for DSE
            tensor_shape=dim_sizes,
            atomic_constraints=atomic_constraints,
            hierarchical_constraints=[],
            producer_operation="",  # Not needed for DSE
            consumer_operations=[],  # Not needed for DSE
        )
