"""
N-dimensional region manager with incremental decomposition.
Efficiently handles overlapping regions for multicast optimization.
"""

import itertools
from typing import List, Optional, Set, Tuple

from pydantic import BaseModel, Field


class Region(BaseModel):
    """
    N-dimensional region with associated destinations.
    """

    dims: List[Tuple[int, int]] = Field(..., description="[(start, end) for each dimension]")
    destinations: Set[int] = Field(..., description="Set of destination cores")

    class Config:
        """Pydantic configuration"""

        frozen = True  # Make the model hashable

    def __hash__(self):
        return hash((tuple(self.dims), tuple(sorted(self.destinations))))

    def __eq__(self, other):
        if not isinstance(other, Region):
            return False
        return self.dims == other.dims and self.destinations == other.destinations

    def overlaps(self, other: "Region") -> bool:
        """Check if two regions overlap."""
        if len(self.dims) != len(other.dims):
            return False

        for (s1_start, s1_end), (s2_start, s2_end) in zip(self.dims, other.dims):
            if s1_end <= s2_start or s2_end <= s1_start:
                return False
        return True

    def contains(self, other: "Region") -> bool:
        """Check if this region fully contains another."""
        if len(self.dims) != len(other.dims):
            return False

        for (s1_start, s1_end), (s2_start, s2_end) in zip(self.dims, other.dims):
            if s2_start < s1_start or s2_end > s1_end:
                return False
        return True

    def intersection(self, other: "Region") -> Optional["Region"]:
        """Get intersection of two regions."""
        if not self.overlaps(other):
            return None

        intersect_dims = []
        for (s1_start, s1_end), (s2_start, s2_end) in zip(self.dims, other.dims):
            intersect_dims.append((max(s1_start, s2_start), min(s1_end, s2_end)))

        # Intersection gets union of destinations
        return Region(dims=intersect_dims, destinations=self.destinations | other.destinations)

    def size(self) -> int:
        """Calculate total number of elements."""
        size = 1
        for start, end in self.dims:
            size *= end - start
        return size


class IncrementalRegionDecomposer:
    """
    Incrementally decomposes N-dimensional regions as new requirements arrive.
    Maintains optimal multicast groups by splitting regions dynamically.
    """

    def __init__(self, debug=False):
        self.regions = []  # List of current regions
        self.debug = debug

    def _decompose_regions(self, existing: Region, new: Region) -> List[Region]:
        """
        Decompose existing region based on overlap with new region.
        Uses N-dimensional generalized decomposition.
        """
        if not existing.overlaps(new):
            return [existing]

        # Get the intersection
        intersection = existing.intersection(new)
        if not intersection:
            return [existing]

        # N-dimensional decomposition
        decomposed = []
        ndims = len(existing.dims)

        # For each dimension, we have 3 possibilities: before, overlap, after
        dim_intervals = []
        for dim_idx in range(ndims):
            e_start, e_end = existing.dims[dim_idx]
            n_start, n_end = new.dims[dim_idx]

            intervals = []

            # Before interval
            if e_start < n_start:
                intervals.append(("before", (e_start, min(n_start, e_end))))

            # Overlap interval
            overlap_start = max(e_start, n_start)
            overlap_end = min(e_end, n_end)
            if overlap_start < overlap_end:
                intervals.append(("overlap", (overlap_start, overlap_end)))

            # After interval
            if n_end < e_end:
                intervals.append(("after", (max(n_end, e_start), e_end)))

            dim_intervals.append(intervals)

        # Generate all combinations
        for combination in itertools.product(*dim_intervals):
            # Skip the all-overlap case (will be handled specially)
            if all(label == "overlap" for label, _ in combination):
                # This is the intersection - it gets both destination sets
                decomposed.append(intersection)
            else:
                # This is a non-overlapping part - keeps original destinations
                new_dims = [interval for _, interval in combination]
                decomposed.append(Region(dims=new_dims, destinations=existing.destinations))

        return decomposed

    def _find_uncovered_parts(
        self, new_region: Region, existing_regions: List[Region]
    ) -> List[Region]:
        """
        Find parts of new_region that are not covered by existing_regions.
        Uses N-dimensional subtraction to find exact uncovered regions.
        """
        # Check if new_region's destinations are already fully served
        # by the union of existing regions
        covered_regions = []
        for existing in existing_regions:
            # Check if this existing region serves any of new_region's destinations
            if new_region.destinations & existing.destinations:
                intersection = self._compute_intersection_dims(new_region.dims, existing.dims)
                if intersection:
                    covered_regions.append(intersection)

        # If new_region is fully covered by union of covered_regions, return empty
        if self._is_covered_by_union(new_region.dims, covered_regions):
            return []

        # Find exact uncovered parts using N-dimensional subtraction
        uncovered_parts = self._subtract_from_region(new_region.dims, covered_regions)

        # Create Region objects for uncovered parts
        uncovered = []
        for dims in uncovered_parts:
            uncovered.append(Region(dims=dims, destinations=new_region.destinations))

        return uncovered

    def _compute_intersection_dims(
        self, dims1: List[Tuple[int, int]], dims2: List[Tuple[int, int]]
    ) -> Optional[List[Tuple[int, int]]]:
        """Compute intersection of two dimension lists."""
        if len(dims1) != len(dims2):
            return None

        intersection = []
        for (s1_start, s1_end), (s2_start, s2_end) in zip(dims1, dims2):
            inter_start = max(s1_start, s2_start)
            inter_end = min(s1_end, s2_end)
            if inter_start >= inter_end:
                return None  # No intersection
            intersection.append((inter_start, inter_end))

        return intersection

    def _is_covered_by_union(
        self, target_dims: List[Tuple[int, int]], covering_dims_list: List[List[Tuple[int, int]]]
    ) -> bool:
        """
        Check if target_dims is fully covered by union of covering_dims_list.
        """
        if not covering_dims_list:
            return False

        # For 1D case, use interval union logic
        if len(target_dims) == 1:
            target_start, target_end = target_dims[0]

            # Collect and merge all covering intervals
            intervals = []
            for covering_dims in covering_dims_list:
                if covering_dims:  # Make sure it's not None
                    intervals.append(covering_dims[0])

            if not intervals:
                return False

            # Sort intervals
            intervals.sort()

            # Merge overlapping intervals
            merged: list[tuple[int, int]] = []
            for start, end in intervals:
                if merged and merged[-1][1] >= start:
                    # Merge with previous
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))

            # Check if target is covered
            return any(m_start <= target_start and m_end >= target_end for m_start, m_end in merged)

        # For higher dimensions, check if any single covering region contains target
        for covering_dims in covering_dims_list:
            if covering_dims and self._dims_contain(covering_dims, target_dims):
                return True

        # Conservative approach: Return False for complex N-D union cases
        # Future optimization: Implement proper N-dimensional union coverage check
        return False

    def _dims_contain(self, outer: List[Tuple[int, int]], inner: List[Tuple[int, int]]) -> bool:
        """Check if outer dimensions contain inner dimensions."""
        if len(outer) != len(inner):
            return False

        for (o_start, o_end), (i_start, i_end) in zip(outer, inner):
            if i_start < o_start or i_end > o_end:
                return False
        return True

    def _subtract_from_region(
        self, target_dims: List[Tuple[int, int]], subtract_dims_list: List[List[Tuple[int, int]]]
    ) -> List[List[Tuple[int, int]]]:
        """
        Subtract multiple regions from target region.
        Returns list of uncovered dimension lists.
        """
        # If nothing to subtract, return target
        if not subtract_dims_list:
            return [target_dims]

        # Start with target as the only uncovered region
        uncovered = [target_dims]

        # Subtract each region one by one
        for subtract_dims in subtract_dims_list:
            if not subtract_dims:  # Skip None entries
                continue

            new_uncovered = []
            for current_dims in uncovered:
                # Subtract subtract_dims from current_dims
                remaining = self._subtract_single(current_dims, subtract_dims)
                new_uncovered.extend(remaining)

            uncovered = new_uncovered

            # If nothing left, we're done
            if not uncovered:
                break

        return uncovered

    def _subtract_single(
        self, target_dims: List[Tuple[int, int]], subtract_dims: List[Tuple[int, int]]
    ) -> List[List[Tuple[int, int]]]:
        """
        Subtract one region from another.
        Returns list of remaining regions after subtraction.
        """
        # Check if there's an intersection
        intersection = self._compute_intersection_dims(target_dims, subtract_dims)
        if not intersection:
            # No intersection, return target as is
            return [target_dims]

        # Generate decomposed regions (all except the intersection)
        ndims = len(target_dims)
        result_regions = []

        # For each dimension, split into before/overlap/after
        dim_splits = []
        for dim_idx in range(ndims):
            t_start, t_end = target_dims[dim_idx]
            s_start, s_end = subtract_dims[dim_idx]

            splits = []
            if t_start < s_start:
                splits.append(("before", (t_start, min(s_start, t_end))))

            overlap_start = max(t_start, s_start)
            overlap_end = min(t_end, s_end)
            if overlap_start < overlap_end:
                splits.append(("overlap", (overlap_start, overlap_end)))

            if s_end < t_end:
                splits.append(("after", (max(s_end, t_start), t_end)))

            dim_splits.append(splits)

        # Generate all combinations except all-overlap
        import itertools

        for combination in itertools.product(*dim_splits):
            # Skip the all-overlap case (this is what we're subtracting)
            if all(label == "overlap" for label, _ in combination):
                continue

            # This is a remaining region
            new_dims = [interval for _, interval in combination]
            result_regions.append(new_dims)

        return result_regions

    def _is_fully_covered(self, region: Region, covering_regions: List[Region]) -> bool:
        """
        Check if a region is fully covered by a list of covering regions.
        Simplified check - can be made more sophisticated.
        """
        # Conservative approach: Return False if no single region covers target
        # Future optimization: Check if union of covering_regions contains region
        # (requires complex N-dimensional geometric computation)
        return any(covering.contains(region) for covering in covering_regions)

    def _merge_identical_regions(self, regions: List[Region]) -> List[Region]:
        """
        Merge regions with identical dimensions and combine their destinations.
        """
        merged: dict[tuple[tuple[int, int], ...], Region] = {}

        for region in regions:
            dims_key = tuple(region.dims)
            if dims_key in merged:
                # Merge destinations
                merged[dims_key].destinations.update(region.destinations)
            else:
                merged[dims_key] = Region(
                    dims=list(dims_key), destinations=region.destinations.copy()
                )

        return list(merged.values())

    def _are_adjacent(self, region1: Region, region2: Region) -> bool:
        """
        Check if two regions are adjacent (can be merged into one).
        """
        if len(region1.dims) != len(region2.dims):
            return False

        # Count dimensions where regions differ
        differ_dims = 0

        for (s1_start, s1_end), (s2_start, s2_end) in zip(region1.dims, region2.dims):
            if (s1_start, s1_end) != (s2_start, s2_end):
                differ_dims += 1

                # Check if adjacent in this dimension
                if not (s1_end == s2_start or s2_end == s1_start):
                    return False

        # Adjacent if they differ in exactly one dimension and are touching
        return differ_dims == 1

    def _merge_adjacent(self, region1: Region, region2: Region) -> Optional[Region]:
        """
        Merge two adjacent regions into one.
        """
        if not self._are_adjacent(region1, region2):
            return None

        merged_dims = []
        for (s1_start, s1_end), (s2_start, s2_end) in zip(region1.dims, region2.dims):
            if (s1_start, s1_end) == (s2_start, s2_end):
                # Same in this dimension
                merged_dims.append((s1_start, s1_end))
            else:
                # Adjacent in this dimension - merge
                merged_dims.append((min(s1_start, s2_start), max(s1_end, s2_end)))

        return Region(dims=merged_dims, destinations=region1.destinations.copy())
