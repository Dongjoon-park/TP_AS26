"""
Tile computation utilities for Stage 5 schedule generation.

Provides helper functions for:
- Computing tile slices from partition information
- Tile overlap detection and computation
- Tile region arithmetic (union, subtract, etc.)
- Coverage validation
"""

import logging
from typing import Any, Dict, List, Tuple


logger = logging.getLogger(__name__)


class TileRegion:
    """Represents a multi-dimensional tile region."""

    def __init__(self, dims: List[Dict[str, int]]):
        """
        Initialize tile region.

        Args:
            dims: List of {"dim": int, "start": int, "end": int}
        """
        self.dims = sorted(dims, key=lambda x: x["dim"])

    def to_dict(self) -> List[Dict[str, int]]:
        """Convert to dictionary format."""
        return self.dims

    def volume(self) -> int:
        """Compute volume (number of elements) in this region."""
        vol = 1
        for dim_info in self.dims:
            vol *= dim_info["end"] - dim_info["start"]
        return vol

    def overlaps(self, other: "TileRegion") -> bool:
        """Check if this region overlaps with another."""
        if len(self.dims) != len(other.dims):
            return False

        for d1, d2 in zip(self.dims, other.dims):
            if d1["dim"] != d2["dim"]:
                return False

            # Check if ranges overlap
            if d1["end"] <= d2["start"] or d2["end"] <= d1["start"]:
                return False

        return True

    def compute_overlap(self, other: "TileRegion") -> "TileRegion":
        """Compute intersection of two regions."""
        if not self.overlaps(other):
            return TileRegion([])

        overlap_dims = []
        for d1, d2 in zip(self.dims, other.dims):
            overlap_dims.append(
                {
                    "dim": d1["dim"],
                    "start": max(d1["start"], d2["start"]),
                    "end": min(d1["end"], d2["end"]),
                }
            )

        return TileRegion(overlap_dims)

    def is_empty(self) -> bool:
        """Check if this is an empty region."""
        return len(self.dims) == 0 or self.volume() == 0

    def is_subset_of(self, other: "TileRegion") -> bool:
        """Check if this region is a subset of another."""
        if len(self.dims) != len(other.dims):
            return False

        for d1, d2 in zip(self.dims, other.dims):
            if d1["dim"] != d2["dim"]:
                return False
            if d1["start"] < d2["start"] or d1["end"] > d2["end"]:
                return False

        return True

    def equals(self, other: "TileRegion") -> bool:
        """Check if two regions are equal."""
        if len(self.dims) != len(other.dims):
            return False

        return all(d1 == d2 for d1, d2 in zip(self.dims, other.dims))

    def __repr__(self) -> str:
        """String representation."""
        dims_str = ", ".join([f"[{d['start']}:{d['end']}]" for d in self.dims])
        return f"TileRegion({dims_str})"


def compute_tile_for_partition(
    partition_index: int, partition_dims: List[int], tensor_shape: List[int]
) -> List[Dict[str, int]]:
    """
    Compute tile slice for a given partition index.

    Args:
        partition_index: Index in the flattened partition array (0-indexed)
        partition_dims: Number of partitions per dimension
        tensor_shape: Original tensor shape

    Returns:
        List of {"dim": int, "start": int, "end": int}

    Example:
        partition_index=5, partition_dims=[1, 3, 2], tensor_shape=[64, 512, 512]
        → Multi-dim index: [0, 2, 1] (5 = 0*6 + 2*2 + 1)
        → Tile: [
            {"dim": 0, "start": 0, "end": 64},
            {"dim": 1, "start": 341, "end": 512},
            {"dim": 2, "start": 256, "end": 512}
          ]
    """
    if len(partition_dims) != len(tensor_shape):
        raise ValueError(f"Partition dims {partition_dims} don't match tensor shape {tensor_shape}")

    # Convert flat index to multi-dimensional indices
    indices: list[int] = []
    remaining = partition_index
    for num_parts in reversed(partition_dims):
        indices.insert(0, remaining % num_parts)
        remaining //= num_parts

    # Compute slice for each dimension
    tile = []
    for dim_idx, (shape, num_parts, part_idx) in enumerate(
        zip(tensor_shape, partition_dims, indices)
    ):
        # Distribute remainder to early partitions (front-loading)
        # Example: shape=8, num_parts=6 → [2,2,1,1,1,1]
        base_size = shape // num_parts  # floor division
        remainder = shape % num_parts  # remainder elements

        # First 'remainder' partitions get (base_size + 1)
        # Remaining partitions get base_size
        if part_idx < remainder:
            # Early partition: gets extra element
            slice_size = base_size + 1
            start = part_idx * slice_size
        else:
            # Later partition: gets base size only
            slice_size = base_size
            start = remainder * (base_size + 1) + (part_idx - remainder) * base_size

        end = start + slice_size

        tile.append({"dim": dim_idx, "start": start, "end": end})

    return tile


def compute_tile_bytes(
    tile: List[Dict[str, int]],
    tensor_ref: str,
    group_graph: Dict[str, Any],
    bytes_per_element: int = 2,
) -> int:
    """
    Compute bytes for a tile region.

    Args:
        tile: Tile region
        tensor_ref: Tensor reference ID
        group_graph: Group graph (for tensor info)
        bytes_per_element: Bytes per tensor element (default: 2 for fp16)

    Returns:
        Number of bytes
    """
    # Get tensor dtype if available
    tensor_info = group_graph["tensor_registry"]["tensors"].get(tensor_ref, {})
    dtype = tensor_info.get("dtype", "float16")

    # Dtype to bytes mapping
    dtype_bytes = {"float16": 2, "float32": 4, "int32": 4, "int64": 8}
    bytes_per_elem = dtype_bytes.get(dtype, bytes_per_element)

    # Compute volume
    volume = 1
    for dim_info in tile:
        volume *= dim_info["end"] - dim_info["start"]

    return volume * bytes_per_elem


def decompose_into_non_overlapping_subregions(
    regions: List[List[Dict[str, int]]],
) -> List[List[Dict[str, int]]]:
    """
    Decompose overlapping regions into non-overlapping subregions.

    Algorithm:
    1. Collect all split points per dimension
    2. Create grid from split points
    3. Generate all subregions from grid

    Example:
        Input:
            Region A: [{"dim": 0, "start": 0, "end": 64}, {"dim": 1, "start": 0, "end": 512}]
            Region B: [{"dim": 0, "start": 0, "end": 64}, {"dim": 1, "start": 256, "end": 512}]

        Output:
            Subregion 1: [{"dim": 0, "start": 0, "end": 64}, {"dim": 1, "start": 0, "end": 256}]
            Subregion 2: [{"dim": 0, "start": 0, "end": 64}, {"dim": 1, "start": 256, "end": 512}]

    Args:
        regions: List of tile regions

    Returns:
        List of non-overlapping subregions
    """
    if not regions:
        return []

    # Collect split points per dimension
    split_points_per_dim: Dict[int, set] = {}

    for region in regions:
        for dim_info in region:
            dim = dim_info["dim"]
            if dim not in split_points_per_dim:
                split_points_per_dim[dim] = set()

            split_points_per_dim[dim].add(dim_info["start"])
            split_points_per_dim[dim].add(dim_info["end"])

    # Create ranges per dimension
    dim_ranges: Dict[int, List[Tuple[int, int]]] = {}
    for dim, points in split_points_per_dim.items():
        sorted_points = sorted(points)
        dim_ranges[dim] = [
            (sorted_points[i], sorted_points[i + 1]) for i in range(len(sorted_points) - 1)
        ]

    # Generate all subregions (Cartesian product)
    subregions = _generate_subregions_from_ranges(dim_ranges)

    return subregions


def _generate_subregions_from_ranges(
    dim_ranges: Dict[int, List[Tuple[int, int]]],
) -> List[List[Dict[str, int]]]:
    """Generate all subregions from dimension ranges (Cartesian product)."""
    if not dim_ranges:
        return []

    # Sort dimensions
    dims = sorted(dim_ranges.keys())

    # Generate Cartesian product recursively
    def _cartesian_product(dim_idx: int) -> List[List[Dict[str, int]]]:
        if dim_idx >= len(dims):
            return [[]]

        dim = dims[dim_idx]
        ranges = dim_ranges[dim]

        # Get subregions for remaining dimensions
        sub_results = _cartesian_product(dim_idx + 1)

        # Combine with current dimension ranges
        results = []
        for start, end in ranges:
            dim_info = {"dim": dim, "start": start, "end": end}
            for sub_result in sub_results:
                results.append([dim_info] + sub_result)

        return results

    return _cartesian_product(0)


def validate_coverage(
    owned_tile: List[Dict[str, int]], traffic_tiles: List[List[Dict[str, int]]], src_node_id: str
) -> None:
    """
    Validate that traffic tiles cover owned_tile exactly once.

    Checks:
    1. No duplicate transmissions (overlapping tiles)
    2. Complete coverage (all of owned_tile is transmitted)
    3. No out-of-bounds (all tiles within owned_tile)

    Args:
        owned_tile: The tile region owned by this source
        traffic_tiles: List of tile regions being transmitted
        src_node_id: Source node ID (for error messages)

    Raises:
        ValueError: If validation fails
    """
    owned_region = TileRegion(owned_tile)

    # 1. Check for duplicates (overlapping tiles)
    for i, tile1 in enumerate(traffic_tiles):
        region1 = TileRegion(tile1)

        for j, tile2 in enumerate(traffic_tiles):
            if i >= j:
                continue

            region2 = TileRegion(tile2)
            overlap = region1.compute_overlap(region2)

            if not overlap.is_empty():
                raise ValueError(
                    f"❌ {src_node_id}: Duplicate transmission detected\n"
                    f"   Traffic {i}: {region1}\n"
                    f"   Traffic {j}: {region2}\n"
                    f"   Overlap: {overlap}"
                )

    # 2. Check for out-of-bounds
    for i, tile in enumerate(traffic_tiles):
        region = TileRegion(tile)
        if not region.is_subset_of(owned_region):
            raise ValueError(
                f"❌ {src_node_id}: Traffic {i} exceeds owned tile\n"
                f"   Owned: {owned_region}\n"
                f"   Transmitted: {region}"
            )

    # 3. Check for complete coverage
    # Compute union of all transmitted tiles
    total_volume = sum(TileRegion(tile).volume() for tile in traffic_tiles)
    expected_volume = owned_region.volume()

    if total_volume != expected_volume:
        raise ValueError(
            f"❌ {src_node_id}: Coverage mismatch - transmitted volume doesn't match owned tile\n"
            f"   Expected volume: {expected_volume}\n"
            f"   Transmitted volume: {total_volume}\n"
            f"   Difference: {expected_volume - total_volume}\n"
            f"   Owned tile: {owned_region}\n"
            f"   This indicates a bug in partition or traffic generation logic."
        )


def compute_required_region(
    consumer_node_id: str,
    consumer_logical_id: int,
    consumer_partition_info: Dict[str, Any],
    tensor_ref: str,
    group_graph: Dict[str, Any],
) -> List[Dict[str, int]]:
    """
    Compute the tile region required by a consumer.

    Args:
        consumer_node_id: Consumer node ID
        consumer_logical_id: Consumer's logical ID
        consumer_partition_info: Consumer's partition info from Stage 4
        tensor_ref: Tensor reference being consumed
        group_graph: Group graph

    Returns:
        Tile region required by this consumer
    """
    # Validate consumer's logical ID exists in partition
    logical_ids = consumer_partition_info["logical_ids"]
    if consumer_logical_id not in logical_ids:
        raise ValueError(
            f"Logical ID {consumer_logical_id} not found in {consumer_node_id}'s logical_ids"
        )

    # Get tensor shape
    tensor_info = group_graph["tensor_registry"]["tensors"][tensor_ref]
    tensor_shape = tensor_info["shape"]

    # WORKAROUND: For now, assume all-to-all communication
    # Each consumer needs the ENTIRE input tensor (no partitioning on input)
    # This is a simplification that works for many cases but is not optimal
    #
    # TODO: Implement proper einsum-based input region calculation
    # by mapping consumer's output partition to required input partition
    #
    # For now, return the full tensor as the required region
    tile = [{"dim": i, "start": 0, "end": dim_size} for i, dim_size in enumerate(tensor_shape)]

    return tile
