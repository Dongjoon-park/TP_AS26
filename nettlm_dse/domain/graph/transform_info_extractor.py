"""
Transform information extractor for FX nodes.

Extracts RESHAPE and TRANSPOSE metadata from torch.fx nodes.
"""

from typing import Dict, List, Optional

import torch.fx as fx


class TransformInfoExtractor:
    """Extract transformation information from FX nodes."""

    def __init__(self, shape_inference_func):
        """
        Initialize extractor.

        Args:
            shape_inference_func: Function to infer shape from FX node
        """
        self._infer_shape = shape_inference_func

    def extract(self, fx_node: fx.Node, operation_type) -> Dict:
        """
        Extract transform metadata from FX node.

        Args:
            fx_node: FX node to extract from
            operation_type: OperationType enum

        Returns:
            Transform info dict with 'op' and operation-specific fields
        """
        from nettlm_dse.domain.graph.node_types import OperationType

        # Get input shape for dimension inference
        input_shape = self._get_input_shape(fx_node)
        if not input_shape:
            return {}

        # Dispatch to operation-specific extractors
        if operation_type == OperationType.TRANSPOSE:
            return self._extract_transpose_info(fx_node, input_shape)
        elif operation_type == OperationType.RESHAPE:
            return self._extract_reshape_info(fx_node, input_shape)

        return {}

    def _get_input_shape(self, fx_node: fx.Node) -> List[int]:
        """Get input shape from FX node."""
        if not fx_node.all_input_nodes:
            return []
        return self._infer_shape(fx_node.all_input_nodes[0])

    def _extract_transpose_info(self, fx_node: fx.Node, input_shape: List[int]) -> Dict:
        """
        Extract TRANSPOSE metadata.

        Format: {"op": "transpose", "permutation": [0, 2, 1, 3]}

        Both ``Tensor.transpose(dim0, dim1)`` (a two-dimension swap) and
        ``Tensor.permute(*dims)`` / ``Tensor.permute(dims)`` (a full reordering)
        map to OperationType.TRANSPOSE, so dispatch on the method name: reading
        permute's arguments as a swap pair would silently drop every dimension
        past the second and emit a wrong permutation.
        """
        if fx_node.op != "call_method":
            return {}

        rank = len(input_shape)
        method_name = str(fx_node.target).lower()

        if method_name == "permute":
            # args = (input_tensor, d0, d1, ...) or (input_tensor, (d0, d1, ...))
            dims = fx_node.args[1:]
            if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
                dims = tuple(dims[0])
            perm = [self._normalize_dim_index(d, rank) for d in dims]
            if len(perm) != rank or any(d is None for d in perm):
                return {}
            if sorted(perm) != list(range(rank)):
                return {}
            return {"op": "transpose", "permutation": perm}

        # TRANSPOSE: args = (input_tensor, dim0, dim1)
        if len(fx_node.args) < 3:
            return {}

        dim0, dim1 = fx_node.args[1], fx_node.args[2]

        # Normalize negative indices
        dim0 = self._normalize_dim_index(dim0, rank)
        dim1 = self._normalize_dim_index(dim1, rank)

        # Create permutation list
        if dim0 is not None and dim1 is not None:
            perm = list(range(rank))
            perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
            return {"op": "transpose", "permutation": perm}

        return {}

    def _extract_reshape_info(self, fx_node: fx.Node, input_shape: List[int]) -> Dict:
        """
        Extract RESHAPE metadata.

        Format: {"op": "reshape", "target_shape": [64, 768, 8, 64]}
        """
        # RESHAPE/VIEW: args = (input_tensor, *target_shape)
        if fx_node.op != "call_method" or len(fx_node.args) <= 1:
            return {}

        # Extract target shape from args (skip first arg which is input tensor)
        target_shape = []
        for arg in fx_node.args[1:]:
            dim_value = self._parse_shape_arg(arg, input_shape)
            target_shape.append(dim_value)

        if target_shape:
            return {"op": "reshape", "target_shape": target_shape}

        return {}

    def _normalize_dim_index(self, dim, ndim: int) -> Optional[int]:
        """Convert negative dimension index to positive."""
        if not isinstance(dim, int):
            return None

        if dim < 0:
            return ndim + dim
        return dim

    def _parse_shape_arg(self, arg, input_shape: List[int]) -> int:
        """
        Parse single shape argument.

        Returns:
            Dimension size (int) or -1 for unknown dynamic dimensions
        """
        # Handle numeric shape values
        if isinstance(arg, int):
            return arg

        # Handle dynamic shape references (getitem nodes)
        if hasattr(arg, "op") and hasattr(arg, "name"):
            if "getitem" in arg.name:
                return self._extract_getitem_value(arg, input_shape)
            # Other node references
            return -1

        # Unknown type
        return -1

    def _extract_getitem_value(self, getitem_node, input_shape: List[int]) -> int:
        """
        Extract value from getitem node.

        getitem args: (source, index)

        The node is ``getitem(getattr(T, 'shape'), i)``, so the value is
        ``shape_of(T)[i]`` — the shape of the tensor the dimension was read
        from, which is not necessarily the tensor being reshaped.  Indexing
        ``input_shape`` instead only agrees when those two tensors happen to
        match at position ``i`` (true for ``x.view(B, S, -1)`` right after an
        attention transpose, false in general), and silently yields a wrong
        dimension otherwise.
        """
        if not hasattr(getitem_node, "args") or len(getitem_node.args) < 2:
            return -1

        dim_index = getitem_node.args[1]
        if not isinstance(dim_index, int):
            return -1

        shape_node = getitem_node.args[0]
        source_nodes = getattr(shape_node, "all_input_nodes", None)
        if source_nodes:
            source_shape = self._infer_shape(source_nodes[0])
            if source_shape and dim_index < len(source_shape):
                return source_shape[dim_index]

        # Fall back to the reshape input when the source cannot be resolved
        if dim_index < len(input_shape):
            return input_shape[dim_index]

        return -1
