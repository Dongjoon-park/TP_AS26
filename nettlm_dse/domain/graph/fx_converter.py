"""
FX Graph to NeuralNetworkGraph converter.

Universal converter that works with any PyTorch model.
"""

import logging
import warnings
from typing import Any, Dict, List

import torch.fx as fx

from nettlm_dse.common.utils.compute_metrics import (
    calculate_ops_from_einsum,
    calculate_tensor_bytes,
    infer_ops_from_operation_type,
)
from nettlm_dse.domain.graph.node_types import OperationType

from . import einsum_generator
from .fx_naming_strategy import FXNamingStrategy
from .nn_graph import NeuralNetworkGraph
from .transform_info_extractor import TransformInfoExtractor


# Suppress harmless PyTorch einsum optimizer warnings
warnings.filterwarnings("ignore", message=".*not found in einsum.*")


logger = logging.getLogger(__name__)


class FXGraphConverter:
    """
    Convert torch.fx traced graph to NeuralNetworkGraph.

    Model-agnostic converter that handles any PyTorch architecture.
    """

    def __init__(self):
        self.naming = FXNamingStrategy()
        self.transform_extractor = TransformInfoExtractor(self._infer_shape)

        # Map FX operations to our OperationType
        # Only use operations that exist in OperationType
        self.op_type_mapping = {
            # Linear layers
            "linear": OperationType.LINEAR,
            "matmul": OperationType.MATMUL,
            "bmm": OperationType.MATMUL,  # Batch matrix multiply
            # Convolutions (only CONV2D exists)
            "conv1d": OperationType.CONV2D,  # Map to CONV2D for now
            "conv2d": OperationType.CONV2D,
            # Activations
            "relu": OperationType.RELU,
            "gelu": OperationType.RELU,  # Map GELU to RELU for now
            "silu": OperationType.RELU,  # SwiGLU gate activation (Qwen/LLaMA)
            "softmax": OperationType.SOFTMAX,
            # Normalization
            "layernorm": OperationType.LAYERNORM,
            "batchnorm1d": OperationType.LAYERNORM,  # Map to LAYERNORM
            "batchnorm2d": OperationType.LAYERNORM,
            # Pooling (map to elementwise for now)
            "maxpool2d": OperationType.RELU,
            "avgpool2d": OperationType.RELU,
            # Transforms (these will be removed in Stage 2)
            "reshape": OperationType.RESHAPE,  # view/reshape method
            "transpose": OperationType.TRANSPOSE,  # transpose/permute method
            # Element-wise operations
            "add": OperationType.ADD,
            "mul": OperationType.MUL,
            "div": OperationType.DIV,
            "truediv": OperationType.DIV,  # Python / operator
            # Memory operations
            "input": OperationType.ACTIVATION_READ,  # Input activation
            "placeholder": OperationType.ACTIVATION_READ,  # Input placeholder
            "output": OperationType.ACTIVATION_WRITE,  # Output activation
            "get_attr": OperationType.WEIGHT_READ,  # Weight/parameter access
            # Memory layout operations (treat as reshape for now)
            "contiguous": OperationType.RESHAPE,  # Memory layout change
            # Meta operations - will be skipped in _convert_node
            # "getitem": skip,  # Indexing - not a real operation
            # "getattr": skip,  # Attribute access - not a real operation
            # "size": skip,     # Shape query - not a real operation
        }

    def _get_fx_operation_type(self, fx_node: fx.Node, traced_graph: fx.GraphModule) -> str:
        """
        Extract operation type from FX node with proper module resolution.

        Args:
            fx_node: FX node
            traced_graph: Traced graph module for resolving modules

        Returns:
            Operation type string (e.g., "linear", "relu", "matmul")
        """
        target = fx_node.target

        # Call module: need to resolve actual module
        if fx_node.op == "call_module":
            try:
                module = traced_graph.get_submodule(str(target))
                return module.__class__.__name__.lower()
            except Exception as e:
                # Fallback to string parsing when submodule resolution fails
                fallback_name = str(target).split(".")[-1].lower()
                logger.warning(
                    f"Failed to resolve submodule '{target}' in FX graph, "
                    f"using fallback name '{fallback_name}': {e}"
                )
                return fallback_name

        # Call function
        elif fx_node.op == "call_function":
            if hasattr(target, "__name__"):
                func_name = target.__name__.lower()

                # Special handling for builtin functions
                if func_name == "getitem":
                    return "getitem"
                elif func_name == "getattr":
                    return "getattr"

                return func_name
            return str(target).split(".")[-1].lower()

        # Call method
        elif fx_node.op == "call_method":
            method_name = str(target).lower()

            if method_name in ["view", "reshape"]:
                return "reshape"
            elif method_name in ["transpose", "permute"]:
                return "transpose"
            elif method_name == "contiguous":
                return "contiguous"
            elif method_name in ["size", "dim"]:
                return "size"

            return method_name

        # Get attribute
        elif fx_node.op == "get_attr":
            return "get_attr"

        # Placeholder
        elif fx_node.op == "placeholder":
            return "input"

        # Output
        elif fx_node.op == "output":
            return "output"

        return "unknown"

    def convert(self, traced_graph: fx.GraphModule, graph_id: str = "model") -> NeuralNetworkGraph:
        """
        Convert FX traced graph to NeuralNetworkGraph.

        Args:
            traced_graph: torch.fx.GraphModule from symbolic_trace()
            graph_id: Identifier for the graph

        Returns:
            NeuralNetworkGraph instance
        """
        # Lazy imports
        from nettlm_dse.domain.graph import NeuralNetworkGraph

        logger.info(f"Converting FX graph with {len(list(traced_graph.graph.nodes))} nodes")

        # Reset naming strategy
        self.naming.reset()

        # Create empty graph
        nn_graph = NeuralNetworkGraph(graph_id=graph_id)

        # Track node outputs for edge creation
        node_outputs: Dict[str, str] = {}  # fx_node_name -> tensor_name

        # First pass: Create all nodes and tensors (skip transform operations)
        transform_chain: Dict[
            str, List
        ] = {}  # Track transforms: fx_node_name -> list of transforms
        for fx_node in traced_graph.graph.nodes:
            self._convert_node(nn_graph, fx_node, node_outputs, traced_graph, transform_chain)

        # Second pass: Create edges with transform_info
        for fx_node in traced_graph.graph.nodes:
            self._create_edges(nn_graph, fx_node, node_outputs, transform_chain)

        # Third pass: Add DRAM_WRITE for output nodes
        self._add_output_nodes(nn_graph, traced_graph, node_outputs)

        logger.info(
            f"Converted graph: {len(nn_graph.nodes)} nodes, "
            f"{len(nn_graph.edges)} edges, "
            f"{len(nn_graph.tensor_registry.tensors)} tensors"
        )

        return nn_graph

    def _should_skip_node(self, fx_node: fx.Node, fx_op_type: str) -> bool:
        """
        Check if node should be skipped (output or meta operations).

        Returns:
            True if node should be skipped, False otherwise
        """
        # Skip output nodes
        if fx_node.op == "output":
            return True

        # Skip meta operations
        meta_operations = {"getitem", "getattr", "size", "dim"}
        if fx_op_type in meta_operations:
            logger.debug(f"Skipping meta operation: {fx_node.name} ({fx_op_type})")
            return True

        return False

    def _handle_transform_node(
        self,
        fx_node: fx.Node,
        fx_op_type: str,
        node_outputs: Dict[str, str],
        transform_chain: Dict[str, List],
    ) -> bool:
        """
        Handle transform operations (reshape, transpose, contiguous).

        Returns:
            True if node is a transform (and was handled), False otherwise
        """
        transform_operations = {"reshape", "transpose", "contiguous"}
        if fx_op_type not in transform_operations:
            return False

        logger.debug(f"Skipping transform operation: {fx_node.name} ({fx_op_type})")

        # Mark as transform
        if fx_node.name not in transform_chain:
            transform_chain[fx_node.name] = []

        # Map to operation type
        operation_type = self.op_type_mapping.get(fx_op_type)
        if operation_type:
            from nettlm_dse.domain.graph.operation_types import is_transform_operation

            if is_transform_operation(operation_type):
                transform_info = self._extract_transform_info(fx_node, operation_type)
                if transform_info:
                    transform_chain[fx_node.name].append(transform_info)

        # Pass through output
        if fx_node.all_input_nodes:
            input_node = fx_node.all_input_nodes[0]
            if input_node.name in node_outputs:
                node_outputs[fx_node.name] = node_outputs[input_node.name]
                logger.debug(
                    f"Transform passthrough: {fx_node.name} -> {node_outputs[input_node.name]}"
                )

        return True

    def _create_weight_nodes(
        self,
        nn_graph,
        operation_type,
        fx_node: fx.Node,
        traced_graph: fx.GraphModule,
        node_id: str,
        node_outputs: Dict[str, str],
    ) -> List[str]:
        """
        Create weight nodes for LINEAR/CONV operations.

        Returns:
            List of created weight node IDs
        """
        from nettlm_dse.domain.graph import OperationNode
        from nettlm_dse.domain.graph.node_types import OperationType, ResourceType
        from nettlm_dse.domain.graph.tensor_registry import TensorInfo

        weight_nodes_created: list[str] = []

        if operation_type not in [OperationType.LINEAR, OperationType.CONV2D]:
            return weight_nodes_created

        if fx_node.op != "call_module":
            return weight_nodes_created

        try:
            module = traced_graph.get_submodule(str(fx_node.target))

            if hasattr(module, "weight"):
                weight_node_id = f"{node_id}_weight"

                # Get weight shape (transposed for LINEAR)
                weight_shape = list(module.weight.shape)
                if operation_type == OperationType.LINEAR:
                    weight_shape = weight_shape[::-1]

                # Create weight node
                weight_node = OperationNode(
                    node_id=weight_node_id,
                    operation_type=OperationType.WEIGHT_READ,
                    resource_type=ResourceType.DRAM,
                )

                # Add pseudo einsum
                pseudo_einsum = self._generate_identity_einsum(weight_shape)
                weight_node.einsum_equation = pseudo_einsum

                nn_graph.add_node(weight_node)
                weight_nodes_created.append(weight_node_id)

                # Register weight tensor with inferred dtype and num_bytes
                weight_dtype = str(module.weight.dtype).replace("torch.", "")
                weight_dtype = "int8"  # Force dtype to int8

                # Calculate num_bytes for weight
                weight_num_bytes = None
                try:
                    weight_num_bytes = calculate_tensor_bytes(weight_shape, weight_dtype)
                except Exception as e:
                    logger.warning(
                        f"Failed to calculate num_bytes for weight {weight_node_id}: {e}"
                    )

                weight_tensor = TensorInfo(
                    tensor_name=weight_node_id,
                    producer_node=weight_node_id,
                    shape=weight_shape,
                    dtype=weight_dtype,
                    is_weight=True,
                    num_bytes=weight_num_bytes,
                )
                nn_graph.tensor_registry.register(weight_tensor)

                # Track for edge creation
                node_outputs[f"{fx_node.name}_weight"] = weight_node_id

        except Exception as e:
            logger.warning(
                f"Failed to create weight node for {node_id} (operation: {operation_type}). "
                f"This may result in incomplete graph structure. Error: {e}"
            )

        return weight_nodes_created

    def _generate_compute_einsum(
        self, operation_type, fx_node: fx.Node, traced_graph: fx.GraphModule, node_id: str
    ) -> tuple:
        """
        Generate einsum equation and partition constraints for compute operations.

        Returns:
            Tuple of (einsum_equation, partition_constraints)
        """
        from nettlm_dse.domain.graph.operation_types import OperationType, is_compute_operation

        if not is_compute_operation(operation_type):
            return None, None

        output_shape = self._infer_shape(fx_node)
        input_shapes = [self._infer_shape(input_node) for input_node in fx_node.all_input_nodes]

        # Special handling for LINEAR: get weight shape
        if operation_type == OperationType.LINEAR and fx_node.op == "call_module":
            try:
                module = traced_graph.get_submodule(str(fx_node.target))
                if hasattr(module, "weight"):
                    weight_shape = list(module.weight.shape)
                    weight_shape = weight_shape[::-1]
                    input_shapes.append(weight_shape)
            except Exception as e:
                logger.warning(
                    f"Failed to extract weight shape for LINEAR operation {node_id}. "
                    f"Einsum equation may be incomplete without weight dimensions. Error: {e}"
                )

        # Debug logging
        if not output_shape:
            logger.debug(f"Node {node_id}: no output shape")
        elif not input_shapes or not all(input_shapes):
            logger.debug(f"Node {node_id}: missing input shapes")

        # Generate einsum if we have shape information
        if output_shape and input_shapes and all(input_shapes):
            einsum_info = einsum_generator.generate_einsum_info(
                operation_type, input_shapes, output_shape
            )
            return einsum_info.get("einsum_equation"), einsum_info.get("partition_constraints")

        return None, None

    def _infer_dtype(self, fx_node: fx.Node, traced_graph) -> str:
        """
        Infer dtype from PyTorch model parameters.

        Supports mixed precision, quantization, and custom dtypes.

        Args:
            fx_node: FX graph node
            traced_graph: Traced PyTorch model

        Returns:
            Data type string (e.g., 'float32', 'float16', 'int8')
        """
        try:
            # For module operations, extract dtype from module parameters
            if fx_node.op == "call_module":
                module = traced_graph.get_submodule(str(fx_node.target))

                # Check weight parameter dtype
                if hasattr(module, "weight"):
                    dtype_str = str(module.weight.dtype).replace("torch.", "")
                    dtype_str = "int8"  # Force dtype to int8
                    return dtype_str

                # Check bias parameter dtype
                if hasattr(module, "bias") and module.bias is not None:
                    dtype_str = str(module.bias.dtype).replace("torch.", "")
                    dtype_str = "int8"  # Force dtype to int8
                    return dtype_str

            # For other operations, use int8 as safe default
            return "int8"

        except Exception:
            # Fallback to int8 for any errors
            return "int8"

    def _register_output_tensor(
        self,
        nn_graph,
        fx_node: fx.Node,
        node_id: str,
        node_outputs: Dict[str, str],
        traced_graph=None,
    ):
        """Register output tensor for this node."""
        from nettlm_dse.domain.graph.tensor_registry import TensorInfo

        # Infer dtype from model if available, otherwise use int8
        #dtype = self._infer_dtype(fx_node, traced_graph) if traced_graph else "int8"
        dtype = "int8"  # Force dtype to int8
        shape = self._infer_shape(fx_node)

        # Calculate num_bytes for tensor
        num_bytes = None
        if shape and dtype:
            try:
                num_bytes = calculate_tensor_bytes(shape, dtype)
            except Exception as e:
                logger.warning(f"Failed to calculate num_bytes for {node_id}: {e}")

        tensor_name = self.naming.generate_tensor_name(node_id)
        tensor_info = TensorInfo(
            tensor_name=tensor_name,
            producer_node=node_id,
            shape=shape,
            dtype=dtype,
            is_weight=self.naming.is_weight_tensor(fx_node),
            num_bytes=num_bytes,
        )
        nn_graph.tensor_registry.register(tensor_info)

        # Track output for edge creation
        node_outputs[fx_node.name] = tensor_name

    def _convert_node(
        self,
        nn_graph,
        fx_node: fx.Node,
        node_outputs: Dict[str, str],
        traced_graph: fx.GraphModule,
        transform_chain: Dict[str, List],
    ):
        """
        Convert single FX node to OperationNode and register tensors.

        Refactored version with Extract Method pattern for better readability.
        """
        # Lazy imports
        from nettlm_dse.domain.graph import OperationNode
        from nettlm_dse.domain.graph.node_types import OperationType, ResourceType
        from nettlm_dse.domain.graph.operation_types import is_compute_operation

        # Get operation type
        fx_op_type = self.naming.get_operation_type(fx_node)

        # Check if node should be skipped
        if self._should_skip_node(fx_node, fx_op_type):
            return

        # Get actual operation type for mapping
        fx_op_type = self._get_fx_operation_type(fx_node, traced_graph)

        # Handle transform operations (reshape, transpose, etc.)
        if self._handle_transform_node(fx_node, fx_op_type, node_outputs, transform_chain):
            return

        # Generate unique node ID
        node_id = self.naming.generate_node_id(fx_node, fx_op_type)

        # Map to our operation type (fail-fast)
        operation_type = self.op_type_mapping.get(fx_op_type)
        if operation_type is None:
            raise ValueError(
                f"Unknown operation type '{fx_op_type}' for node {fx_node.name} (op={fx_node.op}). "
                f"Add mapping in fx_converter.py or fix operation type extraction."
            )

        # Infer resource type
        resource_type_str = self.naming.infer_resource_type(fx_node)
        resource_type = ResourceType.DRAM if resource_type_str == "dram" else ResourceType.CORE

        # Create operation node
        op_node = OperationNode(
            node_id=node_id,
            operation_type=operation_type,
            resource_type=resource_type,
        )

        # Generate pseudo einsum for memory operations
        if operation_type in [
            OperationType.WEIGHT_READ,
            OperationType.ACTIVATION_READ,
            OperationType.ACTIVATION_WRITE,
        ]:
            output_shape = self._infer_shape(fx_node)
            if output_shape:
                pseudo_einsum = self._generate_identity_einsum(output_shape)
                op_node.einsum_equation = pseudo_einsum
                logger.debug(f"Memory op {node_id}: pseudo einsum {pseudo_einsum}")

        # Create weight nodes for LINEAR/CONV operations
        self._create_weight_nodes(
            nn_graph, operation_type, fx_node, traced_graph, node_id, node_outputs
        )

        # Generate einsum equation and calculate ops
        self._process_node_operations(
            op_node, operation_type, fx_node, traced_graph, node_id, is_compute_operation
        )

        # Add node to graph
        nn_graph.add_node(op_node)

        # Register output tensor with dtype inference
        self._register_output_tensor(nn_graph, fx_node, node_id, node_outputs, traced_graph)

        logger.debug(f"Created node: {node_id} ({operation_type}, {resource_type})")

    def _process_node_operations(
        self,
        op_node,
        operation_type,
        fx_node: fx.Node,
        traced_graph: fx.GraphModule,
        node_id: str,
        is_compute_operation_func,
    ):
        """
        Process node operations: einsum generation and ops calculation.

        Args:
            op_node: OperationNode to update
            operation_type: OperationType enum
            fx_node: FX node
            traced_graph: Traced graph module
            node_id: Node identifier
            is_compute_operation_func: Function to check if operation is compute
        """
        if is_compute_operation_func(operation_type):
            self._process_compute_operation(op_node, operation_type, fx_node, traced_graph, node_id)
        else:
            self._process_non_compute_operation(op_node, operation_type, fx_node, node_id)

    def _process_compute_operation(
        self, op_node, operation_type, fx_node: fx.Node, traced_graph: fx.GraphModule, node_id: str
    ):
        """Process compute operations with einsum generation."""
        einsum_eq, constraints = self._generate_compute_einsum(
            operation_type, fx_node, traced_graph, node_id
        )
        if not einsum_eq:
            return

        op_node.einsum_equation = einsum_eq
        op_node.partition_constraints = constraints
        logger.debug(f"Node {node_id}: generated einsum {einsum_eq}")
        if constraints:
            logger.debug(f"Node {node_id}: partition constraints {constraints}")

        # Calculate ops from einsum equation
        self._calculate_ops_from_einsum(
            op_node, operation_type, fx_node, traced_graph, node_id, einsum_eq
        )

    def _calculate_ops_from_einsum(
        self,
        op_node,
        operation_type,
        fx_node: fx.Node,
        traced_graph: fx.GraphModule,
        node_id: str,
        einsum_eq: str,
    ):
        """Calculate operation count from einsum equation."""
        from nettlm_dse.domain.graph.node_types import OperationType

        try:
            input_shapes = [self._infer_shape(input_node) for input_node in fx_node.all_input_nodes]

            # Add weight shape for LINEAR operations
            if operation_type == OperationType.LINEAR and fx_node.op == "call_module":
                weight_shape = self._get_weight_shape(traced_graph, fx_node)
                if weight_shape:
                    input_shapes.append(weight_shape)

            # Calculate ops from einsum equation
            if all(input_shapes):
                ops = calculate_ops_from_einsum(einsum_eq, input_shapes)
                if ops is not None:
                    op_node.ops = ops
                    logger.debug(f"Node {node_id}: calculated ops = {ops}")
        except Exception as e:
            logger.warning(f"Failed to calculate ops for {node_id}: {e}")

    def _get_weight_shape(self, traced_graph: fx.GraphModule, fx_node: fx.Node):
        """Get weight shape from module."""
        try:
            module = traced_graph.get_submodule(str(fx_node.target))
            if hasattr(module, "weight"):
                weight_shape = list(module.weight.shape)
                return weight_shape[::-1]  # Reverse for einsum
        except Exception:
            pass
        return None

    def _process_non_compute_operation(
        self, op_node, operation_type, fx_node: fx.Node, node_id: str
    ):
        """Process non-compute operations with ops inference."""
        try:
            input_shapes = [self._infer_shape(input_node) for input_node in fx_node.all_input_nodes]
            output_shape = self._infer_shape(fx_node)

            ops = infer_ops_from_operation_type(
                operation_type.value if hasattr(operation_type, "value") else str(operation_type),
                input_shapes,
                output_shape,
            )
            if ops is not None:
                op_node.ops = ops
                logger.debug(f"Node {node_id}: inferred ops = {ops}")
        except Exception as e:
            logger.debug(f"Could not infer ops for {node_id}: {e}")

    def _create_edges(
        self,
        nn_graph,
        fx_node: fx.Node,
        node_outputs: Dict[str, str],
        transform_chain: Dict[str, List],
    ):
        """
        Create edges based on FX node inputs and weights.

        This method creates edges for both data inputs and weight parameters,
        tracking transform chains along the edges.
        """
        # Skip placeholders and outputs
        if fx_node.op in ("placeholder", "output"):
            return

        # Get target node ID
        target_node_id = self.naming.fx_to_node_id.get(fx_node.name)
        if not target_node_id:
            return

        # Get target node
        target_node = nn_graph.get_node(target_node_id)
        if not target_node:
            return

        # Create input data edges
        self._create_input_edges(
            nn_graph, fx_node, target_node_id, target_node, node_outputs, transform_chain
        )

        # Create weight edges
        self._create_weight_edge(nn_graph, fx_node, target_node_id, target_node, node_outputs)

    def _trace_transform_chain(
        self, input_node: fx.Node, transform_chain: Dict[str, List]
    ) -> tuple[fx.Node, List[Any]]:
        """
        Trace backwards through transform operations to find the actual source node.

        Walks backwards through the transform chain, collecting transform operations
        in the correct order.

        Args:
            input_node: Starting FX node (might be a transform)
            transform_chain: Dict mapping node names to their transform operations

        Returns:
            Tuple of (actual_source_node, transform_info_list)
        """
        actual_source_node = input_node
        transform_info_list: list[Any] = []

        # Walk backwards through transform chain
        while actual_source_node.name in transform_chain:
            # This is a transform node, collect its transforms
            node_transforms = transform_chain[actual_source_node.name]
            # Insert at beginning to maintain order (we're walking backwards)
            transform_info_list = node_transforms + transform_info_list

            # Get the input to this transform (first input is always the tensor)
            # Additional inputs might be shape arguments (getitem nodes) which were skipped
            if actual_source_node.all_input_nodes:
                # Find the first input that's not a skipped meta operation
                next_node = None
                for inp in actual_source_node.all_input_nodes:
                    # Check if this input exists in our graph or is a transform
                    if self.naming.fx_to_node_id.get(inp.name) or inp.name in transform_chain:
                        next_node = inp
                        break

                if next_node:
                    actual_source_node = next_node
                else:
                    # No valid input found, stop here
                    break
            else:
                break

        return actual_source_node, transform_info_list

    def _create_input_edges(
        self,
        nn_graph,
        fx_node: fx.Node,
        target_node_id: str,
        target_node,
        node_outputs: Dict[str, str],
        transform_chain: Dict[str, List],
    ):
        """
        Create edges from input data nodes to target node.

        Traces through transform chains to find actual source nodes and
        attaches transform information to the edges.

        Note: For linear operations, reorders inputs to match einsum equation:
        PyTorch FX provides [weight, activation] but einsum "bsi,io->bso" expects [activation, weight]
        """
        # Lazy import
        from nettlm_dse.domain.graph import TensorEdge

        # Collect all input information first
        input_info_list = []
        for i, input_node in enumerate(fx_node.all_input_nodes):
            # Get tensor produced by input (might be passthrough from transform)
            tensor_name = node_outputs.get(input_node.name)
            if not tensor_name:
                continue

            # Find actual source node by tracing through transforms
            actual_source_node, transform_info_list = self._trace_transform_chain(
                input_node, transform_chain
            )

            # Now actual_source_node is the real source (not a transform)
            source_node_id = self.naming.fx_to_node_id.get(actual_source_node.name)
            if not source_node_id:
                continue

            # Check if this is a weight input (get_attr op in FX graph)
            is_weight = actual_source_node.op == "get_attr"

            input_info_list.append(
                {
                    "original_index": i,
                    "source_node_id": source_node_id,
                    "tensor_name": tensor_name,
                    "transform_info_list": transform_info_list,
                    "is_weight": is_weight,
                }
            )

        # Reorder inputs to match einsum equation if needed
        input_info_list = self._reorder_inputs_for_einsum(nn_graph, target_node, input_info_list)

        # Create edges in the reordered sequence
        for i, input_info in enumerate(input_info_list):
            source_node_id = input_info["source_node_id"]
            tensor_name = input_info["tensor_name"]
            transform_info_list = input_info["transform_info_list"]

            # Create edge with reordered index
            edge_id = f"{source_node_id}_to_{target_node_id}_{i}"
            edge = TensorEdge(
                edge_id=edge_id,
                source_node=source_node_id,
                target_node=target_node_id,
                tensor_ref=tensor_name,
            )

            # Add transform_chain to edge if transforms exist
            if transform_info_list:
                self._attach_transform_chain(nn_graph, edge, tensor_name, transform_info_list)

            nn_graph.add_edge(edge)

            # Update node connectivity
            source_node = nn_graph.get_node(source_node_id)
            if source_node:
                source_node.output_edges.append(edge_id)
            target_node.input_edges.append(edge_id)

            logger.debug(f"Created edge: {source_node_id} -> {target_node_id} ({tensor_name})")

    def _reorder_inputs_for_einsum(
        self,
        nn_graph,
        target_node,
        input_info_list: List[Dict],
    ) -> List[Dict]:
        """
        Reorder input edges to match einsum equation operand order.

        For linear operations:
        - PyTorch FX order: [weight, activation] (weight comes from get_attr)
        - Einsum "bsi,io->bso": [activation, weight]
        - Solution: Move weight to the end

        For matmul operations:
        - Keep original order (already correct)

        Args:
            nn_graph: Neural network graph
            target_node: Target operation node
            input_info_list: List of input information dictionaries
                             Each dict has 'is_weight' boolean flag

        Returns:
            Reordered list of input information
        """
        operation_type = target_node.operation_type

        # Linear: swap weight to the end
        if operation_type == "linear":
            # Find weight input (marked with is_weight=True)
            weight_idx = None
            for i, input_info in enumerate(input_info_list):
                if input_info.get("is_weight", False):
                    weight_idx = i
                    break

            if weight_idx is not None and weight_idx != len(input_info_list) - 1:
                # Move weight to the end: [weight, activation, ...] → [activation, ..., weight]
                weight_input = input_info_list.pop(weight_idx)
                input_info_list.append(weight_input)
                logger.debug(
                    f"Reordered linear inputs: moved weight from index {weight_idx} to end "
                    f"(einsum 'bsi,io->bso' order)"
                )

        # For other operations (matmul, add, etc.), keep original order
        return input_info_list

    def _attach_transform_chain(
        self, nn_graph, edge, tensor_name: str, transform_info_list: List[Any]
    ):
        """
        Attach transform chain information to an edge.

        Calculates intermediate shapes through the transform chain and
        adds the complete transform information to the edge.
        """
        # Get input shape from TensorRegistry
        input_tensor = nn_graph.tensor_registry.get(tensor_name)
        input_shape = input_tensor.shape if input_tensor else []

        # Calculate shapes through transform chain
        shapes = self._calculate_transform_shapes(input_shape, transform_info_list)

        edge.transform_chain = {
            "ops": transform_info_list,
            "shapes": shapes,  # [input_shape, intermediate_shapes..., output_shape]
        }
        logger.debug(f"Added {len(transform_info_list)} transforms to edge {edge.edge_id}")

    def _create_weight_edge(
        self, nn_graph, fx_node: fx.Node, target_node_id: str, target_node, node_outputs: Dict
    ):
        """
        Create edge from weight node to target node if weight exists.

        Weight edges are simple connections without transform chains.
        """
        # Lazy import
        from nettlm_dse.domain.graph import TensorEdge

        # Create edges from weight nodes (if they exist)
        weight_key = f"{fx_node.name}_weight"
        if weight_key in node_outputs:
            weight_node_id = node_outputs[weight_key]
            edge_id = f"{weight_node_id}_to_{target_node_id}"
            edge = TensorEdge(
                edge_id=edge_id,
                source_node=weight_node_id,
                target_node=target_node_id,
                tensor_ref=weight_node_id,
            )
            nn_graph.add_edge(edge)

            # Update node connectivity
            weight_node = nn_graph.get_node(weight_node_id)
            if weight_node:
                weight_node.output_edges.append(edge_id)
            target_node.input_edges.append(edge_id)

            logger.debug(f"Created weight edge: {weight_node_id} -> {target_node_id}")

        # Bias edges are skipped - no separate bias nodes

    def _generate_identity_einsum(self, shape: List[int]) -> str:
        """
        Generate identity einsum equation for memory operations.

        Memory operations (READ/WRITE) preserve tensor shape with 0 FLOPs.
        Uses meaningful dimension labels for clarity.

        Args:
            shape: Tensor shape

        Returns:
            Identity einsum equation with meaningful labels

        Examples:
            [64, 768, 512] → "bse->bse"  # batch, seq, embed
            [512, 512]     → "io->io"    # input, output (weight matrix)
            [2048]         → "o->o"      # output features (bias)
        """
        if not shape:
            return ""

        ndim = len(shape)

        # Use meaningful labels based on number of dimensions
        if ndim == 1:
            dims = "o"  # output features (bias vector)
        elif ndim == 2:
            dims = "io"  # input x output (weight matrix)
        elif ndim == 3:
            dims = "bse"  # batch, sequence, embedding (activation tensor)
        elif ndim == 4:
            dims = "bhsd"  # batch, heads, sequence, dimension
        else:
            # Fallback: use generic labels starting from 'b'
            dims = "".join(chr(ord("b") + i) for i in range(min(ndim, 26)))

        # Identity: input dims = output dims
        return f"{dims}->{dims}"

    def _calculate_transform_shapes(
        self, input_shape: List[int], transform_info_list: List[Dict]
    ) -> List[List[int]]:
        """
        Calculate shape at each step of transform chain.

        Args:
            input_shape: Input tensor shape (from TensorRegistry)
            transform_info_list: List of transform operations

        Returns:
            List of shapes: [input_shape, shape_after_op1, shape_after_op2, ...]
        """
        if not input_shape:
            return []

        shapes = []
        current_shape = input_shape
        shapes.append(current_shape)

        # Apply each transform and calculate resulting shape
        for transform_info in transform_info_list:
            op = transform_info.get("op")

            if op == "reshape":
                target_shape = transform_info.get("target_shape", [])
                if target_shape:
                    # Calculate actual shape (handle -1)
                    new_shape = self._resolve_reshape_shape(current_shape, target_shape)
                    shapes.append(new_shape)
                    current_shape = new_shape

            elif op == "transpose":
                permutation = transform_info.get("permutation", [])
                if permutation and len(permutation) == len(current_shape):
                    # Apply permutation to shape
                    new_shape = [current_shape[i] for i in permutation]
                    shapes.append(new_shape)
                    current_shape = new_shape

        return shapes

    def _resolve_reshape_shape(self, input_shape: List[int], target_shape: List[int]) -> List[int]:
        """
        Resolve reshape target shape, handling -1 (auto-infer dimension).

        Args:
            input_shape: Input tensor shape
            target_shape: Target shape (may contain -1)

        Returns:
            Resolved shape with -1 replaced by calculated value
        """
        # If no -1, return as-is
        if -1 not in target_shape:
            return target_shape

        # Calculate total elements
        import math

        total_elements = math.prod(input_shape)

        # Calculate known elements
        known_elements = 1
        auto_dim_index = -1
        for i, dim in enumerate(target_shape):
            if dim == -1:
                auto_dim_index = i
            else:
                known_elements *= dim

        # Calculate auto dimension
        if known_elements == 0:
            # Can't divide by zero
            return target_shape

        auto_dim_value = total_elements // known_elements

        # Replace -1 with calculated value
        resolved_shape = target_shape.copy()
        if auto_dim_index >= 0:
            resolved_shape[auto_dim_index] = auto_dim_value

        return resolved_shape

    def _infer_shape(self, fx_node: fx.Node) -> List[int]:
        """
        Infer tensor shape from FX node metadata.

        torch.fx.passes.shape_prop.ShapeProp fills node.meta with:
        - 'tensor_meta': FakeTensor with shape/dtype info
        - 'val': Actual tensor value (from shape propagation)
        """
        # Try to get shape from 'val' (ShapeProp result)
        if hasattr(fx_node, "meta") and "val" in fx_node.meta:
            val = fx_node.meta["val"]
            if hasattr(val, "shape"):
                return list(val.shape)

        # Try to get shape from 'tensor_meta' (FakeTensor)
        if hasattr(fx_node, "meta") and "tensor_meta" in fx_node.meta:
            tensor_meta = fx_node.meta["tensor_meta"]
            if hasattr(tensor_meta, "shape"):
                return list(tensor_meta.shape)

        # Default unknown shape
        return []

    def _extract_transform_info(self, fx_node: fx.Node, operation_type) -> Dict:
        """
        Extract transform metadata from FX node for RESHAPE/TRANSPOSE operations.

        Simplified format:
        - RESHAPE: {"op": "reshape", "target_shape": [64, 768, 8, 64]}
        - TRANSPOSE: {"op": "transpose", "permutation": [0, 2, 1, 3]}

        Args:
            fx_node: FX node
            operation_type: OperationType enum

        Returns:
            Simplified transform info dict
        """
        return self.transform_extractor.extract(fx_node, operation_type)

    def _add_output_nodes(
        self, nn_graph, traced_graph: fx.GraphModule, node_outputs: Dict[str, str]
    ):
        """
        Add DRAM_WRITE nodes for graph outputs.

        Finds the output node in FX graph and creates DRAM_WRITE for final results.
        """
        # Lazy imports
        from nettlm_dse.domain.graph import OperationNode, TensorEdge
        from nettlm_dse.domain.graph.node_types import OperationType, ResourceType

        # Find output node in FX graph
        output_node = None
        for fx_node in traced_graph.graph.nodes:
            if fx_node.op == "output":
                output_node = fx_node
                break

        if not output_node:
            logger.debug("No output node found in FX graph")
            return

        # Get the actual output tensor (output node args contains the final tensor)
        if not output_node.args or len(output_node.args) == 0:
            logger.debug("Output node has no args")
            return

        # Output args can be a single node or tuple of nodes
        output_arg = output_node.args[0]

        # Handle tuple output (multiple outputs)
        output_sources = output_arg if isinstance(output_arg, (tuple, list)) else [output_arg]

        # Create DRAM_WRITE for each output
        for i, source in enumerate(output_sources):
            if not hasattr(source, "name"):
                continue

            source_name = source.name
            if source_name not in node_outputs:
                continue

            source_tensor = node_outputs[source_name]

            # Create ACTIVATION_WRITE node for output
            write_node_id = f"output_{i}" if len(output_sources) > 1 else "output"

            # Get output shape for pseudo einsum
            output_shape = self._infer_shape(source)

            write_node = OperationNode(
                node_id=write_node_id,
                operation_type=OperationType.ACTIVATION_WRITE,
                resource_type=ResourceType.DRAM,
            )

            # Add pseudo einsum for output write (identity operation)
            if output_shape:
                pseudo_einsum = self._generate_identity_einsum(output_shape)
                write_node.einsum_equation = pseudo_einsum

            nn_graph.add_node(write_node)

            # Create edge from source to DRAM_WRITE
            source_node_id = self.naming.fx_to_node_id.get(source_name)
            if not source_node_id:
                continue

            edge_id = f"{source_node_id}_to_{write_node_id}"
            edge = TensorEdge(
                edge_id=edge_id,
                source_node=source_node_id,
                target_node=write_node_id,
                tensor_ref=source_tensor,
            )
            nn_graph.add_edge(edge)

            # Update node connectivity
            source_node = nn_graph.get_node(source_node_id)
            if source_node:
                source_node.output_edges.append(edge_id)
            write_node.input_edges.append(edge_id)

            logger.debug(f"Created DRAM_WRITE node: {write_node_id} for tensor {source_tensor}")


# Singleton instance
fx_converter = FXGraphConverter()
