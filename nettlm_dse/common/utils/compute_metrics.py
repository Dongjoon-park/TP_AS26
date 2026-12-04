"""Computation metrics calculation utilities."""

from typing import List, Optional


# Data type sizes in bytes
DTYPE_SIZES = {
    "float32": 4,
    "float16": 2,
    "float64": 8,
    "int32": 4,
    "int16": 2,
    "int64": 8,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


def calculate_tensor_bytes(shape: List[int], dtype: str) -> int:
    """
    Calculate tensor size in bytes.

    Args:
        shape: Tensor dimensions
        dtype: Data type string

    Returns:
        Size in bytes
    """
    num_elements = 1
    for dim in shape:
        num_elements *= dim

    bytes_per_element = DTYPE_SIZES.get(dtype, 4)  # Default to float32
    return num_elements * bytes_per_element


def calculate_ops_from_einsum(
    einsum_equation: str, operand_shapes: List[List[int]]
) -> Optional[int]:
    """
    Calculate number of operations from einsum equation.

    Args:
        einsum_equation: Einsum notation (e.g., "abi,io->abo")
        operand_shapes: Shapes of input operands

    Returns:
        Number of FLOPs, or None if cannot calculate
    """
    if not einsum_equation or "->" not in einsum_equation:
        return None

    try:
        # Parse einsum equation
        inputs, output = einsum_equation.split("->")
        input_specs = inputs.split(",")

        # Build dimension size mapping
        dim_sizes: dict[str, int] = {}
        for spec, shape in zip(input_specs, operand_shapes):
            for dim_char, size in zip(spec, shape):
                if dim_char in dim_sizes:
                    if dim_sizes[dim_char] != size:
                        # Dimension mismatch
                        return None
                else:
                    dim_sizes[dim_char] = size

        # Calculate total operations
        # For einsum: ops = product of all unique dimensions involved
        unique_dims: set[str] = set()
        for spec in input_specs:
            unique_dims.update(spec)
        unique_dims.update(output)

        ops = 1
        for dim in unique_dims:
            if dim in dim_sizes:
                ops *= dim_sizes[dim]

        # For contractions (matmul-like), count multiply-add as 2 ops
        # Check if there are reduction dimensions (in inputs but not output)
        reduction_dims = set()
        for spec in input_specs:
            for dim in spec:
                if dim not in output:
                    reduction_dims.add(dim)

        if reduction_dims:
            # This is a contraction (e.g., matmul)
            # Each output element requires sum over reduction dims
            # MAC (Multiply-Accumulate) operation counted as 1 FLOP
            output_size = 1
            for dim in output:
                if dim in dim_sizes:
                    output_size *= dim_sizes[dim]

            reduction_size = 1
            for dim in reduction_dims:
                if dim in dim_sizes:
                    reduction_size *= dim_sizes[dim]

            # MAC (Multiply-Accumulate): 1 op per element
            ops = output_size * reduction_size

        return int(ops)

    except Exception:
        return None


def infer_ops_from_operation_type(
    operation_type: str, input_shapes: List[List[int]], output_shape: Optional[List[int]] = None
) -> Optional[int]:
    """
    Infer operation count from operation type when einsum not available.

    Args:
        operation_type: Type of operation
        input_shapes: Input tensor shapes
        output_shape: Output tensor shape

    Returns:
        Estimated FLOPs, or None if cannot estimate
    """
    op_lower = operation_type.lower()

    # Element-wise operations
    if op_lower in ["add", "mul", "sub", "div", "relu", "gelu", "tanh", "sigmoid"]:
        if output_shape:
            ops = 1
            for dim in output_shape:
                ops *= dim
            return ops
        elif input_shapes:
            ops = 1
            for dim in input_shapes[0]:
                ops *= dim
            return ops

    # Normalization operations (mean, var, normalize)
    elif op_lower in ["layernorm", "batchnorm", "groupnorm"]:
        if output_shape:
            # Rough estimate: 5 ops per element (mean, var, subtract, divide, scale)
            ops = 1
            for dim in output_shape:
                ops *= dim
            return ops * 5

    # Softmax (exp + sum + div)
    elif op_lower == "softmax":
        if output_shape:
            ops = 1
            for dim in output_shape:
                ops *= dim
            # 3 ops per element: exp, sum contribution, divide
            return ops * 3

    # Read/write operations (no compute)
    elif "read" in op_lower or "write" in op_lower:
        return 0

    return None
