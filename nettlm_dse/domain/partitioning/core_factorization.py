"""
Core Factorization Algorithm

Generates all ways to distribute N cores across D dimensions.
Much more efficient than Cartesian product approach.
"""

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from nettlm_dse.common.utils.console import console


class CoreFactorizer:
    """
    Generate all ways to factorize num_cores across dimensions.

    Example:
        6 cores, 4 dimensions:
        → [1×6×1×1, 1×3×2×1, 1×2×3×1, 1×1×6×1, ...]
    """

    def __init__(self):
        pass

    @lru_cache(maxsize=1024)  # noqa: B019 - Performance cache for expensive factorization
    def factorize(
        self, num_cores: int, num_dims: int, fixed_dims: Tuple[Tuple[int, int], ...] = ()
    ) -> List[Tuple[int, ...]]:
        """
        Generate all ways to factorize num_cores into num_dims factors.

        Args:
            num_cores: Number of cores to distribute (e.g., 6)
            num_dims: Number of dimensions (e.g., 4)
            fixed_dims: Tuple of (dim_index, value) for fixed dimensions
                       e.g., ((0, 1),) means Dim0 is always 1

        Returns:
            List of tuples, each representing partition counts per dimension
            Example: [(1,6,1,1), (1,3,2,1), (1,2,3,1), ...]
        """
        # Convert fixed_dims to dict for easier access
        fixed = dict(fixed_dims)

        # Calculate remaining cores after fixed dimensions
        remaining_cores = num_cores
        for _dim_idx, value in fixed.items():
            remaining_cores //= value

        # Generate factorizations for non-fixed dimensions
        free_dims = [i for i in range(num_dims) if i not in fixed]

        if not free_dims:
            # All dimensions fixed
            result = [1] * num_dims
            for dim_idx, value in fixed.items():
                result[dim_idx] = value
            return [tuple(result)]

        # Recursive factorization
        results: list[tuple[int, ...]] = []
        self._factorize_recursive(
            remaining_cores, num_dims, free_dims, fixed, [1] * num_dims, 0, results
        )

        return results

    def _factorize_recursive(
        self,
        remaining_product: int,
        num_dims: int,
        free_dims: List[int],
        fixed: Dict[int, int],
        current: List[int],
        free_idx: int,
        results: List[Tuple[int, ...]],
    ):
        """
        Recursive helper to generate factorizations.

        Args:
            remaining_product: Product remaining to be distributed
            num_dims: Total number of dimensions
            free_dims: Indices of non-fixed dimensions
            fixed: Fixed dimension values
            current: Current factorization being built
            free_idx: Index in free_dims we're currently assigning
            results: Accumulator for results
        """
        # Apply fixed dimensions
        for dim_idx, value in fixed.items():
            current[dim_idx] = value

        # Base case: all free dimensions assigned
        if free_idx >= len(free_dims):
            if remaining_product == 1:
                results.append(tuple(current))
            return

        dim_idx = free_dims[free_idx]

        # Try all divisors of remaining_product
        divisors = self._get_divisors(remaining_product)

        for divisor in divisors:
            current[dim_idx] = divisor
            self._factorize_recursive(
                remaining_product // divisor,
                num_dims,
                free_dims,
                fixed,
                current[:],  # Copy
                free_idx + 1,
                results,
            )

    @staticmethod
    @lru_cache(maxsize=512)
    def _get_divisors(n: int) -> List[int]:
        """Get all divisors of n in ascending order"""
        divisors = []
        for i in range(1, int(n**0.5) + 1):
            if n % i == 0:
                divisors.append(i)
                if i != n // i:
                    divisors.append(n // i)
        return sorted(divisors)

    def factorize_with_constraints(
        self, num_cores: int, dim_sizes: List[int], fixed_dims: Optional[Dict[int, int]] = None
    ) -> List[Dict[int, int]]:
        """
        Generate factorizations respecting dimension size limits.

        Args:
            num_cores: Number of cores
            dim_sizes: Maximum partition count per dimension
            fixed_dims: Fixed dimensions (e.g., {0: 1} for batch)

        Returns:
            List of partition count dictionaries
            Example: [{0:1, 1:6, 2:1, 3:1}, {0:1, 1:3, 2:2, 3:1}, ...]
        """
        if fixed_dims is None:
            fixed_dims = {0: 1}  # Default: fix batch dimension

        # Convert to tuple for caching
        fixed_tuple = tuple(sorted(fixed_dims.items()))

        # Generate raw factorizations
        raw_factorizations = self.factorize(num_cores, len(dim_sizes), fixed_tuple)

        # Filter by dimension size limits
        valid_factorizations = []
        for factorization in raw_factorizations:
            # Check if each factor <= corresponding dimension size
            valid = True
            for dim_idx, factor in enumerate(factorization):
                if factor > dim_sizes[dim_idx]:
                    valid = False
                    break

            if valid:
                # Convert to dict format
                partition_counts = dict(enumerate(factorization))
                valid_factorizations.append(partition_counts)

        return valid_factorizations


def test_factorizer():
    """Test the core factorizer"""
    console.header("Testing CoreFactorizer")

    factorizer = CoreFactorizer()

    # Test 1: 6 cores, 4 dimensions, Dim0 fixed to 1
    console.section("Test 1: 6 cores, 4 dims, Dim0=1")
    results = factorizer.factorize(6, 4, ((0, 1),))
    console.result("Found factorizations", str(len(results)))
    for r in results:
        console.info(f"{r} → product = {r[0] * r[1] * r[2] * r[3]}", indent=2)

    # Test 2: With dimension size constraints
    console.section("Test 2: 6 cores, [64, 8, 512, 64], Dim0=1")
    dim_sizes = [64, 8, 512, 64]
    results_dict = factorizer.factorize_with_constraints(6, dim_sizes, {0: 1})
    console.result("Found valid factorizations", str(len(results_dict)))
    for rd in results_dict[:10]:
        console.info(str(rd), indent=2)

    # Test 3: 16 cores
    console.section("Test 3: 16 cores, 4 dims, Dim0=1")
    results = factorizer.factorize(16, 4, ((0, 1),))
    console.result("Found factorizations", str(len(results)))
    console.result("First 5", str(results[:5]))

    console.newline()
    console.success("Tests completed")


if __name__ == "__main__":
    test_factorizer()
