"""
FX-based automatic naming strategy for graph nodes and tensors.

Extracts names directly from torch.fx traced graph, making it model-agnostic.
"""

import re
from collections import defaultdict
from typing import Dict, Optional


class FXNamingStrategy:
    """
    Automatic naming strategy based on torch.fx node names.

    Universal approach that works with any PyTorch model (Transformer, CNN, RNN, etc.)
    """

    def __init__(self):
        # Counter for each operation type to ensure unique names
        self.op_counters: Dict[str, int] = defaultdict(int)

        # Mapping from FX node names to our node IDs
        self.fx_to_node_id: Dict[str, str] = {}

        # Mapping from node IDs to tensor names
        self.node_to_tensor: Dict[str, str] = {}

    def normalize_name(self, fx_name: str) -> str:
        """
        Normalize FX node name to our naming convention.

        Examples:
            "self_attn.q_proj" → "self_attn_q_proj"
            "mlp.fc1" → "mlp_fc1"
            "add_1" → "add_1"
        """
        # Replace dots and special chars with underscores
        normalized = re.sub(r"[^\w]", "_", fx_name)

        # Remove consecutive underscores
        normalized = re.sub(r"_+", "_", normalized)

        # Remove leading/trailing underscores
        normalized = normalized.strip("_")

        return normalized.lower()

    def get_operation_type(self, fx_node) -> str:
        """
        Extract operation type from FX node.

        Args:
            fx_node: torch.fx.Node

        Returns:
            Operation type string (e.g., "linear", "matmul", "conv2d", "relu")
        """
        target = fx_node.target

        # Call module: e.g., self.linear, self.conv2d
        if fx_node.op == "call_module":
            # Extract module type name
            if hasattr(target, "__class__"):
                return target.__class__.__name__.lower()
            return str(target).split(".")[-1].lower()

        # Call function: e.g., F.relu, torch.matmul
        elif fx_node.op == "call_function":
            if hasattr(target, "__name__"):
                func_name = target.__name__.lower()

                # Special handling for builtin functions
                if func_name == "getitem":
                    return "getitem"  # Indexing operation
                elif func_name == "getattr":
                    return "getattr"  # Attribute access

                return func_name
            return str(target).split(".")[-1].lower()

        # Call method: e.g., x.view(), x.transpose()
        elif fx_node.op == "call_method":
            method_name = str(target).lower()

            # Distinguish different method types
            if method_name in ["view", "reshape"]:
                return "reshape"
            elif method_name in ["transpose", "permute"]:
                return "transpose"
            elif method_name == "contiguous":
                return "contiguous"  # Memory layout operation
            elif method_name in ["size", "dim"]:
                return "size"  # Shape query

            return method_name

        # Get attribute: weight/bias access
        elif fx_node.op == "get_attr":
            return "get_attr"

        # Placeholder: input
        elif fx_node.op == "placeholder":
            return "input"

        # Output
        elif fx_node.op == "output":
            return "output"

        return "unknown"

    def generate_node_id(self, fx_node, op_type: Optional[str] = None) -> str:
        """
        Generate unique node ID from FX node.

        Strategy:
            1. Try to use FX node name directly (already unique in FX graph)
            2. Normalize the name to our convention
            3. Add counter suffix if needed for disambiguation

        Args:
            fx_node: torch.fx.Node
            op_type: Optional operation type override

        Returns:
            Unique node ID string
        """
        if op_type is None:
            op_type = self.get_operation_type(fx_node)

        # Use FX node name as base (already unique in FX graph)
        base_name = self.normalize_name(fx_node.name)

        # If the base name already exists, add counter
        if base_name in self.fx_to_node_id.values():
            counter = self.op_counters[op_type]
            self.op_counters[op_type] += 1
            node_id = f"{op_type}_{counter}"
        else:
            node_id = base_name

        # Store mapping
        self.fx_to_node_id[fx_node.name] = node_id

        return node_id

    def generate_tensor_name(self, producer_node_id: str, suffix: str = "output") -> str:
        """
        Generate tensor name from producer node ID.

        Pattern: {producer_node_id}_{suffix}

        Args:
            producer_node_id: Node ID that produces this tensor
            suffix: Tensor type suffix (default: "output")

        Returns:
            Tensor name string
        """
        tensor_name = f"{producer_node_id}_{suffix}"
        self.node_to_tensor[producer_node_id] = tensor_name
        return tensor_name

    def is_weight_tensor(self, fx_node) -> bool:
        """
        Check if FX node represents a weight/parameter tensor.

        Args:
            fx_node: torch.fx.Node

        Returns:
            True if this is a weight/parameter tensor
        """
        return (
            fx_node.op == "get_attr"
            or "weight" in fx_node.name.lower()
            or "bias" in fx_node.name.lower()
        )

    def infer_resource_type(self, fx_node) -> str:
        """
        Infer resource type (Core or DRAM) from FX node.

        Args:
            fx_node: torch.fx.Node

        Returns:
            "core" or "dram"
        """
        op_type = self.get_operation_type(fx_node)

        # Memory operations
        memory_ops = {"input", "output", "get_attr", "weight", "param"}
        if op_type in memory_ops or self.is_weight_tensor(fx_node):
            return "dram"

        # All compute operations use Core
        return "core"

    def reset(self) -> None:
        """Reset all internal state for new graph."""
        self.op_counters.clear()
        self.fx_to_node_id.clear()
        self.node_to_tensor.clear()


# Singleton instance for global use
fx_naming = FXNamingStrategy()
