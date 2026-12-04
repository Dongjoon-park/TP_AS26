"""
Transform chain for tracking tensor transformations (reshape, transpose, view).
Maps regions through transformation sequences.
"""

import math
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union

from nettlm_dse.common.utils.console import console

from .region_manager import Region


class Transform(ABC):
    """Abstract base class for tensor transformations."""

    @abstractmethod
    def forward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply transformation forward (input -> output)."""
        pass

    @abstractmethod
    def backward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply transformation backward (output -> input)."""
        pass

    @abstractmethod
    def __repr__(self) -> str:
        pass


class ReshapeTransform(Transform):
    """
    Reshape transformation.
    Maps between different tensor shapes with same total elements.
    """

    def __init__(self, input_shape: List[int], output_shape: List[int]):
        self.input_shape = input_shape
        self.output_shape = output_shape

        # Verify same total elements
        input_size = math.prod(input_shape)
        output_size = math.prod(output_shape)
        if input_size != output_size:
            raise ValueError(f"Reshape size mismatch: {input_size} != {output_size}")

    def _flatten_index(self, multi_idx: List[int], shape: List[int]) -> int:
        """Convert multi-dimensional index to flat index."""
        flat_idx = 0
        stride = 1
        for i in reversed(range(len(shape))):
            flat_idx += multi_idx[i] * stride
            stride *= shape[i]
        return flat_idx

    def _unflatten_index(self, flat_idx: int, shape: List[int]) -> List[int]:
        """Convert flat index to multi-dimensional index."""
        multi_idx = []
        for dim_size in reversed(shape):
            multi_idx.append(flat_idx % dim_size)
            flat_idx //= dim_size
        return list(reversed(multi_idx))

    def forward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """
        Map region from input shape to output shape.
        This is a simplified implementation that works for common cases.
        """
        if len(region.dims) != len(self.input_shape):
            raise ValueError(
                f"Region dims {len(region.dims)} doesn't match input shape {len(self.input_shape)}"
            )

        # For reshape, we need to track which elements are included
        # This is complex in general case, so we implement special cases

        # Special case 1: Flattening (e.g., [B,S,D] -> [B,S*D])
        if len(self.output_shape) < len(self.input_shape):
            # Try to detect flatten pattern
            if len(self.output_shape) == 2 and len(self.input_shape) == 3:
                # Common case: [B,S,D] -> [B,S*D]
                b_start, b_end = region.dims[0]
                s_start, s_end = region.dims[1]
                d_start, d_end = region.dims[2]

                # Map to flattened dimensions
                new_start = s_start * self.input_shape[2] + d_start
                new_end = (s_end - 1) * self.input_shape[2] + d_end

                new_region = Region(
                    dims=[(b_start, b_end), (new_start, new_end)], destinations=region.destinations
                )
                return new_region, self.output_shape

        # Special case 2: Unflattening (e.g., [B,S*D] -> [B,S,D])
        elif (
            len(self.output_shape) > len(self.input_shape)
            and len(self.input_shape) == 2
            and len(self.output_shape) == 3
        ):
            # Common case: [B,S*D] -> [B,S,D]
            b_start, b_end = region.dims[0]
            flat_start, flat_end = region.dims[1]

            # Unflatten to get S and D ranges
            d_size = self.output_shape[2]

            s_start = flat_start // d_size
            d_start = flat_start % d_size
            s_end = (flat_end - 1) // d_size + 1
            d_end = ((flat_end - 1) % d_size) + 1

            new_region = Region(
                dims=[(b_start, b_end), (s_start, s_end), (d_start, d_end)],
                destinations=region.destinations,
            )
            return new_region, self.output_shape

        # Default: return unchanged for same dimensionality
        if len(self.input_shape) == len(self.output_shape):
            return region, self.output_shape

        # For other cases, we'd need more sophisticated mapping
        raise NotImplementedError(
            f"Reshape from {self.input_shape} to {self.output_shape} not yet supported"
        )

    def backward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Map region from output shape back to input shape."""
        if len(region.dims) != len(self.output_shape):
            raise ValueError(
                f"Region dims {len(region.dims)} doesn't match output shape {len(self.output_shape)}"
            )

        # Special case 1: Unflattening (e.g., [B,S,H,D] -> [B,S,H*D])
        if len(self.output_shape) > len(self.input_shape):
            if len(self.output_shape) == 4 and len(self.input_shape) == 3:
                # Common case: [B,S,H,D] -> [B,S,H*D]
                b_start, b_end = region.dims[0]
                s_start, s_end = region.dims[1]
                h_start, h_end = region.dims[2]
                d_start, d_end = region.dims[3]

                d_size = self.output_shape[3]

                # Map to flattened dimension
                hd_start = h_start * d_size + d_start
                hd_end = (h_end - 1) * d_size + d_end

                new_region = Region(
                    dims=[(b_start, b_end), (s_start, s_end), (hd_start, hd_end)],
                    destinations=region.destinations,
                )
                return new_region, self.input_shape

        # Special case 2: Flattening (e.g., [B,S*D] -> [B,S,D])
        elif (
            len(self.output_shape) < len(self.input_shape)
            and len(self.output_shape) == 2
            and len(self.input_shape) == 3
        ):
            # Common case: [B,S*D] -> [B,S,D]
            b_start, b_end = region.dims[0]
            flat_start, flat_end = region.dims[1]

            d_size = self.input_shape[2]

            # Unflatten to get S and D ranges
            s_start = flat_start // d_size
            d_start = flat_start % d_size
            s_end = (flat_end - 1) // d_size + 1
            d_end = min(d_size, ((flat_end - 1) % d_size) + 1)

            new_region = Region(
                dims=[(b_start, b_end), (s_start, s_end), (d_start, d_end)],
                destinations=region.destinations,
            )
            return new_region, self.input_shape

        # Try general reverse
        try:
            reverse = ReshapeTransform(self.output_shape, self.input_shape)
            return reverse.forward(region, shape)
        except Exception:
            # For other cases, return the region unchanged as approximation
            if len(self.input_shape) == len(self.output_shape):
                return region, self.input_shape
            raise NotImplementedError(
                f"Reshape backward from {self.output_shape} to {self.input_shape} not yet supported"
            ) from None

    def __repr__(self) -> str:
        return f"Reshape({self.input_shape} -> {self.output_shape})"


class TransposeTransform(Transform):
    """
    Transpose/permute transformation.
    Reorders tensor dimensions according to permutation.
    """

    def __init__(self, permutation: List[int]):
        """
        Args:
            permutation: New order of dimensions. E.g., [0,2,1] swaps dims 1 and 2
        """
        self.permutation = permutation
        # Create inverse permutation
        self.inverse_perm = [0] * len(permutation)
        for i, p in enumerate(permutation):
            self.inverse_perm[p] = i

    def forward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply transpose forward."""
        if len(region.dims) != len(self.permutation):
            raise ValueError(
                f"Region dims {len(region.dims)} doesn't match permutation {len(self.permutation)}"
            )

        # Reorder dimensions according to permutation
        new_dims = [region.dims[i] for i in self.permutation]
        new_shape = [shape[i] for i in self.permutation]

        new_region = Region(dims=new_dims, destinations=region.destinations)
        return new_region, new_shape

    def backward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply transpose backward."""
        # Use inverse permutation
        new_dims = [region.dims[i] for i in self.inverse_perm]
        new_shape = [shape[i] for i in self.inverse_perm]

        new_region = Region(dims=new_dims, destinations=region.destinations)
        return new_region, new_shape

    def __repr__(self) -> str:
        return f"Transpose({self.permutation})"


class ViewTransform(Transform):
    """
    View/slice transformation.
    Represents taking a slice of a tensor.
    """

    def __init__(self, slices: List[Union[slice, int]]):
        """
        Args:
            slices: List of slice objects or integers for each dimension
        """
        self.slices = slices

    def forward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply view forward - map to sliced coordinates."""
        new_dims = []
        new_shape = []

        for i, (dim_range, slice_spec) in enumerate(zip(region.dims, self.slices)):
            start, end = dim_range

            if isinstance(slice_spec, int):
                # Single index - dimension is removed
                if start <= slice_spec < end:
                    # This region includes the sliced index
                    continue  # Skip this dimension
                else:
                    # This region doesn't include the sliced index
                    return None, None  # Empty region

            elif isinstance(slice_spec, slice):
                # Slice range
                slice_start = slice_spec.start or 0
                slice_end = slice_spec.stop or shape[i]
                slice_step = slice_spec.step or 1

                # Intersect region with slice
                new_start = max(start, slice_start)
                new_end = min(end, slice_end)

                if new_start >= new_end:
                    return None, None  # Empty intersection

                # Adjust for slice offset
                adjusted_start = (new_start - slice_start) // slice_step
                adjusted_end = ((new_end - 1 - slice_start) // slice_step) + 1

                new_dims.append((adjusted_start, adjusted_end))
                new_shape.append((slice_end - slice_start) // slice_step)

        if not new_dims:
            return None, None

        return Region(dims=new_dims, destinations=region.destinations), new_shape

    def backward(
        self, region: Region, shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply view backward - map from sliced to original coordinates."""
        original_dims = []
        dim_idx = 0

        for slice_spec in self.slices:
            if isinstance(slice_spec, int):
                # This dimension was removed by slicing
                original_dims.append((slice_spec, slice_spec + 1))

            elif isinstance(slice_spec, slice):
                if dim_idx >= len(region.dims):
                    break

                start, end = region.dims[dim_idx]
                slice_start = slice_spec.start or 0
                slice_step = slice_spec.step or 1

                # Map back to original coordinates
                orig_start = start * slice_step + slice_start
                orig_end = end * slice_step + slice_start

                original_dims.append((orig_start, orig_end))
                dim_idx += 1

        # The original shape needs to be provided or stored
        # For now, we'll return the transformed region
        return Region(dims=original_dims, destinations=region.destinations), shape

    def __repr__(self) -> str:
        return f"View({self.slices})"


class TransformChain:
    """
    Chain of transformations to be applied in sequence.
    """

    def __init__(self):
        self.transforms: List[Transform] = []

    def add_reshape(self, input_shape: List[int], output_shape: List[int]) -> None:
        """Add a reshape transformation."""
        self.transforms.append(ReshapeTransform(input_shape, output_shape))

    def add_transpose(self, permutation: List[int]) -> None:
        """Add a transpose transformation."""
        self.transforms.append(TransposeTransform(permutation))

    def apply_forward(
        self, region: Region, initial_shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply all transformations forward (input -> output)."""
        current_region = region
        current_shape = initial_shape

        for transform in self.transforms:
            result = transform.forward(current_region, current_shape)
            if result[0] is None or result[1] is None:
                return None, None  # Empty region
            # Type narrowing: result is Tuple[Region, List[int]] here
            current_region, current_shape = result[0], result[1]

        return current_region, current_shape

    def apply_backward(
        self, region: Region, final_shape: List[int]
    ) -> Tuple[Optional[Region], Optional[List[int]]]:
        """Apply all transformations backward (output -> input)."""
        current_region = region
        current_shape = final_shape

        for transform in reversed(self.transforms):
            result = transform.backward(current_region, current_shape)
            if result[0] is None or result[1] is None:
                return None, None  # Empty region
            # Type narrowing: result is Tuple[Region, List[int]] here
            current_region, current_shape = result[0], result[1]

        return current_region, current_shape

    def __repr__(self) -> str:
        return f"TransformChain({' -> '.join(str(t) for t in self.transforms)})"


def demonstrate_transform_chain() -> None:
    """Demonstrate TransformChain functionality."""
    console.header("Transform Chain Demonstration")

    # Example 1: Reshape
    console.section("1. Reshape Transform: [4,128,768] -> [4,128*768]")
    chain1 = TransformChain()
    chain1.add_reshape([4, 128, 768], [4, 128 * 768])

    input_region = Region(dims=[(0, 2), (0, 64), (0, 768)], destinations={0})
    console.info(f"Input region: {input_region.dims}", indent=3)

    output_region, output_shape = chain1.apply_forward(input_region, [4, 128, 768])
    console.info(f"Output region: {output_region.dims if output_region else 'None'}", indent=3)

    # Example 2: Transpose
    console.section("2. Transpose Transform: [B,S,H] -> [B,H,S]")
    chain2 = TransformChain()
    chain2.add_transpose([0, 2, 1])  # Swap S and H

    input_region = Region(dims=[(0, 2), (0, 64), (0, 12)], destinations={1})
    console.info(f"Input region: {input_region.dims}", indent=3)

    output_region, output_shape = chain2.apply_forward(input_region, [4, 128, 12])
    console.info(f"Output region: {output_region.dims if output_region else 'None'}", indent=3)

    # Example 3: Combined transformations
    console.section("3. Combined: Reshape then Transpose")
    chain3 = TransformChain()
    chain3.add_reshape([4, 128, 12], [4, 1536])  # Flatten S,H
    chain3.add_reshape([4, 1536], [4, 32, 48])  # Reshape to new dims
    chain3.add_transpose([0, 2, 1])  # Transpose

    input_region = Region(dims=[(0, 2), (0, 64), (0, 12)], destinations={2})
    console.info(f"Input region: {input_region.dims}", indent=3)
    console.info(f"Transform chain: {chain3}", indent=3)

    # Forward
    result = chain3.apply_forward(input_region, [4, 128, 12])
    if result[0]:
        console.info(f"After forward: {result[0].dims}", indent=3)

    # Backward
    if result[0] and result[1]:
        back_result = chain3.apply_backward(result[0], result[1])
        if back_result[0]:
            console.info(f"After backward: {back_result[0].dims}", indent=3)

    console.newline()
    console.separator()


if __name__ == "__main__":
    demonstrate_transform_chain()
