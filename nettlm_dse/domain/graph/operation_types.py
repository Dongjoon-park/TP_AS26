"""
Operation type definitions for neural network operations.
"""

from enum import Enum
from typing import Set


class OperationType(str, Enum):
    """Types of operations in the computation graph."""

    # ==========================================
    # Compute operations (resource_type = Core)
    # ==========================================
    LINEAR = "linear"
    MATMUL = "matmul"
    CONV2D = "conv2d"
    LAYERNORM = "layernorm"
    SOFTMAX = "softmax"
    GELU = "gelu"
    RELU = "relu"
    ADD = "add"
    MUL = "mul"
    DIV = "div"
    EMBEDDING = "embedding"
    ATTENTION = "attention"

    # ==========================================
    # Transform operations (resource_type = Core)
    # These will be removed in Stage 2 and converted to edge transform_chains
    # ==========================================
    RESHAPE = "reshape"
    TRANSPOSE = "transpose"
    VIEW = "view"  # Similar to reshape
    PERMUTE = "permute"  # Similar to transpose
    SQUEEZE = "squeeze"  # Remove dimensions of size 1
    UNSQUEEZE = "unsqueeze"  # Add dimensions of size 1
    CONTIGUOUS = "contiguous"  # Memory layout operation

    # ==========================================
    # Unknown/Unsupported operations
    # ==========================================
    UNKNOWN = "unknown"  # Fallback for unmapped operations

    # ==========================================
    # Memory operations (resource_type = DRAM)
    # ==========================================
    # Weight operations - static, read-only, reused across batches
    WEIGHT_READ = "weight_read"  # Load weight tensor from DRAM to Core

    # Activation operations - dynamic, intermediate results
    ACTIVATION_READ = "activation_read"  # Load activation from DRAM (e.g., input tensor)
    ACTIVATION_WRITE = "activation_write"  # Store activation to DRAM (e.g., output tensor)


# Operation classifications for DSE
COMPUTE_OPERATIONS: Set[OperationType] = {
    OperationType.LINEAR,
    OperationType.MATMUL,
    OperationType.CONV2D,
    OperationType.LAYERNORM,
    OperationType.SOFTMAX,
    OperationType.GELU,
    OperationType.RELU,
    OperationType.ADD,
    OperationType.MUL,
    OperationType.DIV,
    OperationType.EMBEDDING,
    OperationType.ATTENTION,
}

MEMORY_OPERATIONS: Set[OperationType] = {
    OperationType.WEIGHT_READ,
    OperationType.ACTIVATION_READ,
    OperationType.ACTIVATION_WRITE,
}

WEIGHT_OPERATIONS: Set[OperationType] = {
    OperationType.WEIGHT_READ,
}

ACTIVATION_OPERATIONS: Set[OperationType] = {
    OperationType.ACTIVATION_READ,
    OperationType.ACTIVATION_WRITE,
}

TRANSFORM_OPERATIONS: Set[OperationType] = {
    OperationType.RESHAPE,
    OperationType.TRANSPOSE,
    OperationType.VIEW,
    OperationType.PERMUTE,
    OperationType.SQUEEZE,
    OperationType.UNSQUEEZE,
    OperationType.CONTIGUOUS,
}


def is_compute_operation(op_type: OperationType) -> bool:
    """Check if operation is a compute operation (Core resource)."""
    return op_type in COMPUTE_OPERATIONS


def is_memory_operation(op_type: OperationType) -> bool:
    """Check if operation is a memory operation (DRAM resource)."""
    return op_type in MEMORY_OPERATIONS


def is_transform_operation(op_type: OperationType) -> bool:
    """Check if operation is a transform operation (will be converted to edge transform_chain in Stage 2)."""
    return op_type in TRANSFORM_OPERATIONS


def is_weight_operation(op_type: OperationType) -> bool:
    """Check if operation is a weight operation (static, read-only)."""
    return op_type in WEIGHT_OPERATIONS


def is_activation_operation(op_type: OperationType) -> bool:
    """Check if operation is an activation operation (dynamic, intermediate results)."""
    return op_type in ACTIVATION_OPERATIONS
