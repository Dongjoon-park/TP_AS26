"""
Integer Partition Generator

Generates all possible ways to partition an integer into a fixed number of parts.
Supports non-divisor partitioning (e.g., 8 into 6 parts: [2,2,1,1,1,1]).
"""

from functools import lru_cache
from typing import List, Optional, Tuple


# Global cache for partition generation
@lru_cache(maxsize=2048)
def _cached_generate(total: int, num_parts: int) -> Tuple[Tuple[int, ...], ...]:
    """Cached partition generation (global function for caching)"""
    gen = PartitionGenerator()
    results: List[List[int]] = []
    gen._generate_partitions(total, num_parts, min_value=total, current=[], results=results)
    return tuple(tuple(r) for r in results)


class PartitionGenerator:
    """
    Generate integer partitions with fixed number of parts.

    Example:
        >>> gen = PartitionGenerator()
        >>> gen.generate(8, 6)
        [[2, 2, 1, 1, 1, 1], [2, 1, 1, 1, 1, 2], ...]
    """

    def __init__(self, include_trivial: bool = True):
        """
        Args:
            include_trivial: Whether to include trivial partitions like [8] or [1,1,1,1,1,1,1,1]
        """
        self.include_trivial = include_trivial

    def generate(self, total: int, num_parts: int) -> List[List[int]]:
        """
        Generate all unique partitions of 'total' into 'num_parts' parts.

        Args:
            total: The integer to partition (e.g., 8 for 8 heads)
            num_parts: Number of partitions (e.g., 6 for 6 cores)

        Returns:
            List of partitions, each partition is a sorted list
            Example: generate(8, 6) → [[2,2,1,1,1,1], [3,1,1,1,1,1]]
        """
        if num_parts <= 0 or total <= 0:
            return []

        if num_parts > total:
            # Can't partition 8 into 10 parts with each part ≥ 1
            return []

        if num_parts == 1:
            return [[total]]

        # Generate partitions recursively
        partitions: list[list[int]] = []
        self._generate_partitions(total, num_parts, 1, [], partitions)

        # Sort each partition in descending order for uniqueness
        unique_partitions = list({tuple(sorted(p, reverse=True)) for p in partitions})
        return [list(p) for p in unique_partitions]

    def _generate_partitions(
        self,
        remaining: int,
        parts_left: int,
        min_value: int,
        current: List[int],
        results: List[List[int]],
    ):
        """
        Recursive helper to generate partitions.

        Args:
            remaining: Remaining sum to distribute
            parts_left: Number of parts still needed
            min_value: Minimum value for next part (ensures non-increasing order)
            current: Current partition being built
            results: Accumulator for all valid partitions
        """
        if parts_left == 0:
            if remaining == 0:
                results.append(current[:])
            return

        if parts_left == 1:
            if remaining >= min_value:
                results.append(current + [remaining])
            return

        # Try all possible values for the next part
        # Maximum value: remaining - (parts_left - 1) to ensure all parts ≥ 1
        max_value = remaining - (parts_left - 1)

        for value in range(min_value, max_value + 1):
            current.append(value)
            self._generate_partitions(
                remaining - value,
                parts_left - 1,
                min_value,  # Allow same value (for cases like [2,2,2,2])
                current,
                results,
            )
            current.pop()

    def can_partition(self, total: int, num_parts: int) -> bool:
        """
        Check if it's possible to partition 'total' into 'num_parts' parts.

        Args:
            total: The integer to partition
            num_parts: Number of partitions

        Returns:
            True if possible (num_parts <= total and num_parts > 0)
        """
        return 0 < num_parts <= total


def generate_partition_sizes(dim_size: int, num_partitions: int) -> List[List[int]]:
    """
    Convenience function to generate partition sizes.

    Args:
        dim_size: Size of dimension to partition (e.g., 8 heads)
        num_partitions: Number of partitions (e.g., 6 cores)

    Returns:
        List of valid partition size distributions

    Example:
        >>> generate_partition_sizes(8, 6)
        [[2, 2, 1, 1, 1, 1], [3, 1, 1, 1, 1, 1]]
    """
    generator = PartitionGenerator()
    return generator.generate(dim_size, num_partitions)


def get_valid_partition_counts(dim_size: int, max_partitions: Optional[int] = None) -> List[int]:
    """
    Get all valid partition counts for a dimension.

    Args:
        dim_size: Size of dimension (e.g., 512)
        max_partitions: Maximum number of partitions (default: dim_size)

    Returns:
        List of valid partition counts (1 to max_partitions)

    Example:
        >>> get_valid_partition_counts(8, 10)
        [1, 2, 3, 4, 5, 6, 7, 8]  # 9 and 10 not included (> dim_size)
    """
    if max_partitions is None:
        max_partitions = dim_size

    # Valid partition counts: 1 to min(dim_size, max_partitions)
    return list(range(1, min(dim_size, max_partitions) + 1))
