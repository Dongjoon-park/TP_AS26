"""
Einsum equation parser for extracting dimension information.

Parses einsum equations to extract operand dimensions, output dimensions,
and dimension mappings without storing redundant information.
"""

from typing import Any, Dict, List


def parse_einsum(equation: str) -> Dict[str, Any]:
    """
    Parse einsum equation to extract structure information.

    Args:
        equation: Einsum equation (e.g., "abi,io->abo")

    Returns:
        {
            "operands": ["abi", "io"],
            "output": "abo",
            "contracting_dims": ["i"],  # Dimensions that are summed over
            "batch_dims": ["a", "b"],   # Batch dimensions
            "all_dims": ["a", "b", "i", "o"]
        }

    Examples:
        >>> parse_einsum("abi,io->abo")
        {
            "operands": ["abi", "io"],
            "output": "abo",
            "contracting_dims": ["i"],
            "batch_dims": ["a", "b"],
            "all_dims": ["a", "b", "i", "o"]
        }

        >>> parse_einsum("abik,abkj->abij")
        {
            "operands": ["abik", "abkj"],
            "output": "abij",
            "contracting_dims": ["k"],
            "batch_dims": ["a", "b"],
            "all_dims": ["a", "b", "i", "k", "j"]
        }
    """
    if not equation or "->" not in equation:
        return {}

    # Split into input and output parts
    inputs_part, output_part = equation.split("->")
    operands = [op.strip() for op in inputs_part.split(",")]
    output = output_part.strip()

    # Collect all unique dimensions
    all_input_dims: set[str] = set()
    for operand in operands:
        all_input_dims.update(operand)

    output_dims = set(output)

    # Contracting dims: appear in input but not in output
    contracting_dims = sorted(all_input_dims - output_dims)

    # Batch dims: dimensions that appear in output and are preserved (not contracted)
    # Special case for LINEAR pattern (abi,io->abo): a,b are batch dims even though not in second operand
    batch_dims_set = set()

    if len(operands) == 2 and len(operands[1]) == 2:
        # LINEAR pattern: abi,io->abo or similar
        # Batch dims are dimensions in first operand and output, but not contracting
        first_op_dims = set(operands[0])
        batch_dims_set = (first_op_dims & output_dims) - set(contracting_dims)
    elif len(operands) > 1:
        # MATMUL or other patterns: batch dims appear in all operands and output
        batch_dims_set = set(operands[0])
        for operand in operands[1:]:
            batch_dims_set &= set(operand)
        batch_dims_set &= output_dims

    batch_dims = sorted(batch_dims_set)

    # All dimensions (preserve order)
    all_dims = []
    seen = set()
    for operand in operands:
        for dim in operand:
            if dim not in seen:
                all_dims.append(dim)
                seen.add(dim)
    for dim in output:
        if dim not in seen:
            all_dims.append(dim)
            seen.add(dim)

    return {
        "operands": operands,
        "output": output,
        "contracting_dims": contracting_dims,
        "batch_dims": batch_dims,
        "all_dims": all_dims,
    }


def get_dim_mapping(equation: str, semantic_names: bool = True) -> Dict[str, str]:
    """
    Generate dimension name mapping from einsum equation.

    Args:
        equation: Einsum equation (e.g., "abi,io->abo")
        semantic_names: If True, use semantic names (batch0, in_features, etc.)
                       If False, use generic names (dim_a, dim_b, etc.)

    Returns:
        Dict mapping dimension letters to semantic names

    Examples:
        >>> get_dim_mapping("abi,io->abo")
        {
            "a": "batch0",
            "b": "batch1",
            "i": "in_features",
            "o": "out_features"
        }

        >>> get_dim_mapping("abik,abkj->abij")
        {
            "a": "batch0",
            "b": "batch1",
            "i": "rows",
            "k": "inner",
            "j": "cols"
        }
    """
    parsed = parse_einsum(equation)
    if not parsed:
        return {}

    operands = parsed["operands"]
    contracting_dims = set(parsed["contracting_dims"])
    batch_dims = set(parsed["batch_dims"])

    mapping = {}

    if not semantic_names:
        # Generic naming: dim_a, dim_b, etc.
        for dim in parsed["all_dims"]:
            mapping[dim] = f"dim_{dim}"
        return mapping

    # Detect pattern: LINEAR (abi,io->abo) vs MATMUL (abik,abkj->abij)
    is_linear = len(operands) == 2 and len(operands[1]) == 2
    is_matmul = len(operands) == 2 and len(operands[0]) > 2 and len(operands[1]) > 2

    # First pass: identify all dimension roles
    batch_counter = 0

    # Process dimensions in order they appear
    for dim in parsed["all_dims"]:
        if dim in batch_dims:
            # Batch dimension
            mapping[dim] = f"batch{batch_counter}"
            batch_counter += 1
        elif dim in contracting_dims:
            # Contracting dimension
            if is_linear:
                mapping[dim] = "in_features"
            elif is_matmul:
                mapping[dim] = "inner"
            else:
                mapping[dim] = f"contract_{dim}"
        else:
            # Non-batch, non-contracting dimensions
            if is_linear:
                # For LINEAR: must be output dimension
                mapping[dim] = "out_features"
            elif is_matmul:
                # For MATMUL: rows or cols
                if dim in operands[0] and dim not in operands[1]:
                    mapping[dim] = "rows"
                elif dim in operands[1] and dim not in operands[0]:
                    mapping[dim] = "cols"
                else:
                    mapping[dim] = f"dim_{dim}"
            else:
                # Generic output dimension
                mapping[dim] = f"out_{dim}"

    return mapping


def get_operand_dims(equation: str, semantic_names: bool = True) -> List[List[str]]:
    """
    Get operand dimension names from einsum equation.

    Args:
        equation: Einsum equation (e.g., "abi,io->abo")
        semantic_names: If True, use semantic names

    Returns:
        List of dimension name lists for each operand

    Examples:
        >>> get_operand_dims("abi,io->abo")
        [
            ["batch0", "batch1", "in_features"],
            ["in_features", "out_features"]
        ]
    """
    parsed = parse_einsum(equation)
    if not parsed:
        return []

    dim_mapping = get_dim_mapping(equation, semantic_names)

    operand_dims = []
    for operand in parsed["operands"]:
        dims = [dim_mapping.get(dim, dim) for dim in operand]
        operand_dims.append(dims)

    return operand_dims


def get_output_dims(equation: str, semantic_names: bool = True) -> List[str]:
    """
    Get output dimension names from einsum equation.

    Args:
        equation: Einsum equation (e.g., "abi,io->abo")
        semantic_names: If True, use semantic names

    Returns:
        List of output dimension names

    Examples:
        >>> get_output_dims("abi,io->abo")
        ["batch0", "batch1", "out_features"]
    """
    parsed = parse_einsum(equation)
    if not parsed:
        return []

    dim_mapping = get_dim_mapping(equation, semantic_names)

    return [dim_mapping.get(dim, dim) for dim in parsed["output"]]


def parse_einsum_full(equation: str) -> Dict[str, Any]:
    """
    Parse einsum equation and return all information (for backward compatibility).

    This is equivalent to the old generate_einsum_info return value
    (minus compute_dependencies).

    Args:
        equation: Einsum equation (e.g., "abi,io->abo")

    Returns:
        {
            "einsum_equation": "abi,io->abo",
            "operand_dims": [["batch0", "batch1", "in_features"], ...],
            "output_dims": ["batch0", "batch1", "out_features"],
            "dim_mapping": {"a": "batch0", ...}
        }
    """
    return {
        "einsum_equation": equation,
        "operand_dims": get_operand_dims(equation),
        "output_dims": get_output_dims(equation),
        "dim_mapping": get_dim_mapping(equation),
    }
