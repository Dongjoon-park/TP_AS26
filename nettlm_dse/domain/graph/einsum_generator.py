"""
Einsum equation generation for compute operations.
Supports three patterns: matmul, linear, elementwise.
"""

from typing import Any, Dict, List

from nettlm_dse.domain.graph.operation_types import OperationType


def generate_einsum_info(
    operation_type: OperationType, input_shapes: List[List[int]], output_shape: List[int]
) -> Dict[str, Any]:
    """
    Generate einsum equation and partition constraints for compute operations.

    Three patterns:
    1. matmul: "...ik,...kj->...ij" (contraction)
    2. linear: "...i,io->...o" (matrix multiply, bias ignored)
    3. elementwise: "...,...->..." (element-wise operations)

    Additionally includes partition_constraints for dimensions with partitioning restrictions.

    Args:
        operation_type: Type of operation
        input_shapes: List of input tensor shapes [[4,128,512], [512,256]]
        output_shape: Output tensor shape [4,128,256]

    Returns:
        {
            "einsum_equation": "bsi,io->bso",
            "partition_constraints": {"i": "reduction"},  # Optional, for restricted dimensions
        }
    """
    # Generate base einsum based on operation category
    if operation_type == OperationType.MATMUL:
        einsum_info = _generate_matmul_einsum(input_shapes, output_shape)
    elif operation_type == OperationType.LINEAR:
        einsum_info = _generate_linear_einsum(input_shapes, output_shape)
    else:
        # All other operations: ADD, RELU, SOFTMAX, LAYERNORM, etc.
        einsum_info = _generate_elementwise_einsum(input_shapes, output_shape)

    # Add partition constraints for operations with restricted dimensions
    if operation_type == OperationType.SOFTMAX:
        # Softmax: need all data along last dimension (cannot split)
        einsum_eq = einsum_info.get("einsum_equation", "")
        if einsum_eq and "->" in einsum_eq:
            output_dims = einsum_eq.split("->")[1]
            if output_dims:
                last_dim = output_dims[-1]  # Last dimension label
                einsum_info["partition_constraints"] = {last_dim: "no_split"}

    elif operation_type == OperationType.LAYERNORM:
        # LayerNorm: normalize over last dimension (cannot split)
        einsum_eq = einsum_info.get("einsum_equation", "")
        if einsum_eq and "->" in einsum_eq:
            output_dims = einsum_eq.split("->")[1]
            if output_dims:
                last_dim = output_dims[-1]  # Last dimension label
                einsum_info["partition_constraints"] = {last_dim: "no_split"}

    # Note: MatMul and Linear already handle reduction dims implicitly
    # (k dimension in "...ik,...kj->...ij" is not in output, indicating reduction)

    return einsum_info


def _generate_matmul_einsum(
    input_shapes: List[List[int]], output_shape: List[int]
) -> Dict[str, Any]:
    """
    Generate einsum for matrix multiplication: A @ B.

    Uses meaningful dimension labels:
    - b: batch dimension
    - h: num_heads (for attention)
    - s: sequence length
    - d: head dimension / feature dimension
    - i, k, j: generic matrix dimensions (fallback)
    """
    if len(input_shapes) < 2:
        return _generate_empty_einsum()

    shape_a, shape_b = input_shapes[0], input_shapes[1]

    # Handle batched matmul: [..., i, k] @ [..., k, j] -> [..., i, j]
    batch_dims_a = len(shape_a) - 2
    batch_dims_b = len(shape_b) - 2
    num_batch_dims = max(batch_dims_a, batch_dims_b)

    # Use meaningful labels based on number of dimensions
    # Common patterns:
    # 3D: [batch, seq_i, dim_k] @ [batch, dim_k, seq_j] -> [batch, seq_i, seq_j]
    # 4D: [batch, heads, seq_i, dim_k] @ [batch, heads, dim_k, seq_j] -> [batch, heads, seq_i, seq_j]

    if num_batch_dims == 1:
        batch_labels = ["b"]  # batch only
    elif num_batch_dims == 2:
        batch_labels = ["b", "h"]  # batch + heads (attention pattern)
    else:
        # Fallback: use generic labels
        batch_labels = [chr(ord("b") + i) for i in range(num_batch_dims)]

    # Matrix dimensions: use s (sequence), d (dimension) for transformer patterns
    # For attention score: [b,h,s,d] @ [b,h,d,s] -> [b,h,s,s]
    # For general matmul: use i, k, j
    i_label, k_label, j_label = "s", "d", "e"  # s=seq_src, d=inner, e=seq_tgt

    # Build einsum equation
    operand_a = "".join(batch_labels) + i_label + k_label
    operand_b = "".join(batch_labels) + k_label + j_label
    result = "".join(batch_labels) + i_label + j_label

    einsum_equation = f"{operand_a},{operand_b}->{result}"

    return {
        "einsum_equation": einsum_equation,
    }


def _generate_linear_einsum(
    input_shapes: List[List[int]], output_shape: List[int]
) -> Dict[str, Any]:
    """
    Generate einsum for linear layer: input @ weight (bias ignored).

    Uses meaningful dimension labels:
    - b: batch dimension
    - s: sequence length (for transformers)
    - i: input features
    - o: output features
    """
    if len(input_shapes) < 2:
        return _generate_empty_einsum()

    input_shape = input_shapes[0]

    # Linear: [..., in_features] @ [in_features, out_features] -> [..., out_features]
    batch_dims = len(input_shape) - 1

    # Use meaningful labels for batch dimensions
    # Common pattern: [batch, seq, in_features] @ [in_features, out_features] -> [batch, seq, out_features]
    if batch_dims == 1:
        batch_labels = ["b"]  # batch only
    elif batch_dims == 2:
        batch_labels = ["b", "s"]  # batch + sequence (transformer pattern)
    else:
        # Fallback: use generic labels starting from 'b'
        batch_labels = [chr(ord("b") + i) for i in range(batch_dims)]

    # Feature dimensions: i (input), o (output)
    in_label, out_label = "i", "o"

    # Build einsum equation
    operand_input = "".join(batch_labels) + in_label
    operand_weight = in_label + out_label
    result = "".join(batch_labels) + out_label

    einsum_equation = f"{operand_input},{operand_weight}->{result}"

    return {
        "einsum_equation": einsum_equation,
    }


def _generate_elementwise_einsum(
    input_shapes: List[List[int]], output_shape: List[int]
) -> Dict[str, Any]:
    """
    Generate einsum for element-wise operations: same shape inputs/outputs.

    Uses meaningful dimension labels:
    - b: batch dimension (1st)
    - s: sequence length (2nd, for transformers)
    - e: embedding/feature dimension (3rd)
    - d: additional dimension (4th+)
    """
    if not input_shapes:
        return _generate_empty_einsum()

    # Use first input shape as reference
    ref_shape = input_shapes[0]
    num_dims = len(ref_shape)

    # Generate meaningful dimension labels based on common patterns
    if num_dims == 1:
        dim_labels = ["e"]  # embedding/feature only
    elif num_dims == 2:
        dim_labels = ["b", "e"]  # batch + embedding
    elif num_dims == 3:
        dim_labels = ["b", "s", "e"]  # batch + sequence + embedding (transformer)
    elif num_dims == 4:
        dim_labels = ["b", "h", "s", "d"]  # batch + heads + sequence + dimension
    else:
        # Fallback: use generic labels starting from 'b'
        dim_labels = [chr(ord("b") + i) for i in range(num_dims)]

    operand_pattern = "".join(dim_labels)

    # All operands have same pattern
    operands = [operand_pattern] * len(input_shapes)
    einsum_equation = ",".join(operands) + "->" + operand_pattern

    return {
        "einsum_equation": einsum_equation,
    }


def _generate_empty_einsum() -> Dict[str, Any]:
    """Generate empty einsum info for fallback."""
    return {"einsum_equation": None}
