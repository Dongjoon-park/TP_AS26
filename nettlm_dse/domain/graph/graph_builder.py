"""
Graph building logic from PyTorch models using torch.fx tracing.
"""

import logging
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.fx as fx
import torch.nn as nn

from nettlm_dse.domain.graph.operation_types import OperationType
from nettlm_dse.domain.graph.tensor_registry import TensorInfo

from .einsum_generator import generate_einsum_info


class GraphBuilder:
    """Handles the conversion from PyTorch model to graph representation"""

    def __init__(self, graph):
        self.graph = graph
        self.node_outputs = {}
        self.memory_usage = {}
        self.operation_costs = {}
        self.node_map = {}

    def build_from_model(
        self, model: nn.Module, dummy_input: torch.Tensor
    ) -> Tuple[fx.GraphModule, Dict]:
        """
        Build graph from PyTorch model using torch.fx tracing with forward execution
        """
        logging.info("Tracing model with torch.fx...")

        # Use torch.fx to trace the model
        try:
            traced = fx.symbolic_trace(model)
        except Exception as e:
            logging.error(f"torch.fx tracing failed: {e}")
            raise RuntimeError(f"Failed to trace model with torch.fx: {e}") from e

        # Execute traced model to get accurate tensor shapes and information
        logging.info("Executing forward pass to collect tensor information...")
        self._execute_traced_model(traced, dummy_input)

        # Build graph from traced model
        self._build_graph_from_traced(traced, model, dummy_input)

        logging.info(
            f"Graph built: {len(self.graph.compute_nodes)} compute nodes, "
            f"{len(self.graph.reshape_nodes)} reshape nodes, "
            f"{len(self.graph.tensor_nodes)} tensor nodes"
        )

        return traced, {}

    def _execute_traced_model(self, traced, dummy_input):
        """Execute traced model and capture all intermediate tensors"""
        env = {}

        for node in traced.graph.nodes:
            start_time = time.time()

            if node.op == "placeholder":
                env[node.name] = dummy_input
                self.node_outputs[node.name] = dummy_input.clone().detach()
                self.memory_usage[node.name] = dummy_input.numel() * dummy_input.element_size()

            elif node.op == "get_attr":
                attr_value = getattr(traced, node.target)
                env[node.name] = attr_value
                if isinstance(attr_value, torch.Tensor):
                    self.node_outputs[node.name] = attr_value.clone().detach()
                    self.memory_usage[node.name] = attr_value.numel() * attr_value.element_size()

            elif node.op == "call_function":
                args = self._resolve_args(node.args, env)
                result = node.target(*args, **node.kwargs)
                env[node.name] = result

                if isinstance(result, torch.Tensor):
                    self.node_outputs[node.name] = result.clone().detach()
                    self.memory_usage[node.name] = result.numel() * result.element_size()

            elif node.op == "call_method":
                self_arg = env[node.args[0].name]
                args = self._resolve_args(node.args[1:], env)

                result = getattr(self_arg, node.target)(*args, **node.kwargs)
                env[node.name] = result

                if isinstance(result, torch.Tensor):
                    self.node_outputs[node.name] = result.clone().detach()
                    self.memory_usage[node.name] = result.numel() * result.element_size()

            elif node.op == "call_module":
                submodule = self._get_submodule(traced, node.target)
                args = self._resolve_args(node.args, env)

                result = submodule(*args, **node.kwargs)
                env[node.name] = result

                if isinstance(result, torch.Tensor):
                    self.node_outputs[node.name] = result.clone().detach()
                    self.memory_usage[node.name] = result.numel() * result.element_size()

            elif node.op == "output":
                if isinstance(node.args[0], fx.Node):
                    final_output = env[node.args[0].name]
                else:
                    final_output = node.args[0]
                return final_output

            # Record operation cost
            end_time = time.time()
            self.operation_costs[node.name] = {
                "execution_time": end_time - start_time,
                "operation_type": node.op,
                "target": str(node.target),
            }

    def _resolve_args(self, args, env):
        """Resolve fx node arguments to actual values"""
        resolved_args = []
        for arg in args:
            if isinstance(arg, fx.Node):
                resolved_args.append(env[arg.name])
            else:
                resolved_args.append(arg)
        return resolved_args

    def _get_submodule(self, traced, target):
        """Get submodule from target path"""
        target_atoms = target.split(".")
        submodule = traced
        for atom in target_atoms:
            if atom.isdigit():
                if hasattr(submodule, "__getitem__"):
                    submodule = submodule[int(atom)]
                else:
                    submodule = getattr(submodule, atom)
            else:
                submodule = getattr(submodule, atom)
        return submodule

    def _build_graph_from_traced(self, traced, model, dummy_input):
        """Build graph nodes from traced model"""
        # Find placeholder name dynamically
        placeholder_name = self._find_placeholder_name(traced)

        # Create input tensor node
        input_info = TensorInfo.from_tensor(dummy_input)
        input_tensor_id = self.graph.add_tensor_node(
            input_info, is_weight=False, fx_name="input", suffix="0"
        )

        # Track node mappings
        self.node_map = {placeholder_name: input_tensor_id}

        # Process graph nodes
        for node in traced.graph.nodes:
            self._process_node(node, model)

    def _find_placeholder_name(self, traced):
        """Find placeholder name dynamically"""
        for node in traced.graph.nodes:
            if node.op == "placeholder":
                return node.name
        return None

    def _process_node(self, node, model):
        """Process individual fx node based on its type"""
        logging.debug(f"Processing node: {node.name}, op: {node.op}, target: {node.target}")

        if node.op == "placeholder":
            pass  # Already handled

        elif node.op == "call_module":
            self._process_module_call(node, model)

        elif node.op == "call_function":
            self._process_function_call(node)

        elif node.op == "call_method":
            self._process_method_call(node)

        elif node.op == "get_attr":
            self._process_get_attr(node, model)

        elif node.op == "output":
            self._process_output(node)

    def _process_module_call(self, node, model):
        """Process call_module operations (e.g., linear layer)"""
        module = dict(model.named_modules())[node.target]
        operation = self._get_operation_type(module)

        # Get input tensor IDs
        inputs = [self.node_map[arg.name] for arg in node.args if arg.name in self.node_map]

        # Handle weights - TRANSPOSE for more intuitive einsum patterns
        if hasattr(module, "weight"):
            weight = module.weight
            # Only transpose 2D weights (Linear layers)
            # Conv2d weights are [out_channels, in_channels, H, W] - don't transpose
            # Transpose weight from PyTorch format [out_dim, in_dim] to [in_dim, out_dim] for Linear
            weight_transposed = weight.T if weight.dim() == 2 else weight

            weight_info = TensorInfo.from_tensor(weight_transposed)
            weight_tensor_id = self.graph.add_tensor_node(
                weight_info, is_weight=True, fx_name=node.name
            )
            inputs.append(weight_tensor_id)

        # Create output tensor
        if node.name not in self.node_outputs:
            raise RuntimeError(f"No output tensor found for module {node.target} ({node.name})")

        actual_output = self.node_outputs[node.name]
        output_info = TensorInfo.from_tensor(actual_output)
        output_tensor_id = self.graph.add_tensor_node(
            output_info, is_weight=False, fx_name=node.name
        )
        outputs = [output_tensor_id]

        # Generate einsum information
        input_shapes = []
        for input_id in inputs:
            if input_id in self.graph.tensor_nodes:
                input_shapes.append(self.graph.tensor_nodes[input_id].tensor_info.shape)

        einsum_info = generate_einsum_info(operation, input_shapes, output_info.shape)

        # Add compute node
        attributes = self._get_node_attributes(node.name)
        self.graph.add_compute_node(
            operation=operation,
            inputs=inputs,
            outputs=outputs,
            fx_name=node.name,
            einsum_equation=einsum_info.get("einsum_equation"),
            operand_dims=einsum_info.get("operand_dims"),
            output_dims=einsum_info.get("output_dims"),
            dim_mapping=einsum_info.get("dim_mapping"),
            compute_dependencies=einsum_info.get("compute_dependencies"),
            attributes=attributes,
        )

        # Map fx node to output tensor
        self.node_map[node.name] = output_tensor_id

    def _process_function_call(self, node):
        """Process call_function operations (e.g., torch.add, torch.matmul)"""
        operation = self._get_function_operation(node.target)

        inputs = []
        for arg in node.args:
            if hasattr(arg, "name") and arg.name in self.node_map:
                inputs.append(self.node_map[arg.name])

        # Skip non-tensor operations like getattr
        if node.name not in self.node_outputs:
            logging.debug(f"Skipping function {node.target} ({node.name}) - no tensor output")
            return

        if inputs:
            actual_output = self.node_outputs[node.name]
            output_info = TensorInfo.from_tensor(actual_output)
            output_tensor_id = self.graph.add_tensor_node(output_info, is_weight=False)
            outputs = [output_tensor_id]

            # Generate einsum information
            input_shapes = []
            for input_id in inputs:
                if input_id in self.graph.tensor_nodes:
                    input_shapes.append(self.graph.tensor_nodes[input_id].tensor_info.shape)

            einsum_info = generate_einsum_info(operation, input_shapes, output_info.shape)

            # Add compute node
            attributes = self._get_node_attributes(node.name)
            self.graph.add_compute_node(
                operation=operation,
                inputs=inputs,
                outputs=outputs,
                fx_name=node.name,
                einsum_equation=einsum_info.get("einsum_equation"),
                operand_dims=einsum_info.get("operand_dims"),
                output_dims=einsum_info.get("output_dims"),
                dim_mapping=einsum_info.get("dim_mapping"),
                compute_dependencies=einsum_info.get("compute_dependencies"),
                attributes=attributes,
            )

            self.node_map[node.name] = output_tensor_id

    def _process_method_call(self, node):
        """Process call_method operations (e.g., tensor.view, tensor.transpose)"""
        operation = self._get_method_operation(node.target)
        node_category = (
            "compute"  # All method calls treated as compute (works for current BERT model)
        )

        inputs = []
        if node.args and hasattr(node.args[0], "name") and node.args[0].name in self.node_map:
            inputs.append(self.node_map[node.args[0].name])

        if inputs and node_category == "reshape":
            self._create_reshape_node(node, operation, inputs)
        elif node_category == "utility":
            # Utility operations are no longer tracked
            pass

    def _create_reshape_node(self, node, operation, inputs):
        """Create a reshape node"""
        if node.name not in self.node_outputs:
            raise RuntimeError(f"No output tensor found for method {node.target} ({node.name})")

        actual_output = self.node_outputs[node.name]
        output_info = TensorInfo.from_tensor(actual_output)
        output_tensor_id = self.graph.add_tensor_node(
            output_info, is_weight=False, fx_name=node.name
        )
        outputs = [output_tensor_id]

        # Generate transformation chain using the new format
        # TODO: Implement transform_generator module for automatic transform chain generation
        transform_chain = None
        # if input_tensor and output_tensor:
        #     input_shape = input_tensor.tensor_info.shape
        #     output_shape = output_tensor.tensor_info.shape
        #     # Import locally to avoid circular imports
        #     from .transform_generator import generate_transform_chain  # type: ignore[import-not-found]
        #
        #     # Generate TransformChain with operations, shapes, and constraints
        #     chain = generate_transform_chain(input_shape, output_shape, fx_name=node.name)
        #     # Convert to dict for storage
        #     transform_chain = chain.to_dict() if chain else None

        # Prepare transform parameters
        transform_params = {"method_args": self._serialize_method_args(node)}
        attributes = self._get_node_attributes(node.name)

        # Add reshape node with new transform_chain format
        self.graph.add_reshape_node(
            operation=operation,
            inputs=inputs,
            outputs=outputs,
            fx_name=node.name,
            transform_params=transform_params,
            transform_chain=transform_chain,
            attributes=attributes,
        )

        self.node_map[node.name] = output_tensor_id

    def _process_get_attr(self, node, model):
        """Process get_attr operations (usually weights/constants)"""
        try:
            attr_value = getattr(model, node.target)
            if isinstance(attr_value, torch.Tensor):
                tensor_info = TensorInfo.from_tensor(attr_value)
                attr_tensor_id = self.graph.add_tensor_node(
                    tensor_info, is_weight=True, fx_name=node.name, suffix="attr"
                )
                self.node_map[node.name] = attr_tensor_id
        except AttributeError:
            logging.warning(f"Could not access attribute: {node.target}")

    def _process_output(self, node):
        """Process output operations"""
        if hasattr(node.args[0], "name") and node.args[0].name in self.node_map:
            # Final output tensor stays as activation (no special marking needed)
            pass

    def _serialize_method_args(self, node) -> List[Any]:
        """Serialize method arguments to JSON-safe format"""
        method_args_serializable: List[Any] = []
        for arg in list(node.args)[1:]:
            if hasattr(arg, "name"):
                method_args_serializable.append(f"node:{arg.name}")
            elif isinstance(arg, (int, float, str, bool, list, tuple)):
                method_args_serializable.append(arg)
            else:
                method_args_serializable.append(str(arg))
        return method_args_serializable

    def _get_node_attributes(self, node_name):
        """Get attributes for a node"""
        attributes = {}
        if node_name in self.operation_costs:
            attributes["execution_time"] = self.operation_costs[node_name]["execution_time"]
        if node_name in self.memory_usage:
            attributes["memory_usage"] = self.memory_usage[node_name]
        return attributes

    def _get_operation_type(self, module: nn.Module) -> OperationType:
        """Map PyTorch module to operation type"""
        if isinstance(module, nn.Linear):
            return OperationType.LINEAR
        elif isinstance(module, nn.Conv2d):
            return OperationType.CONV2D
        elif isinstance(module, nn.ReLU):
            return OperationType.RELU
        elif isinstance(module, nn.Softmax):
            return OperationType.SOFTMAX
        elif isinstance(module, nn.LayerNorm):
            return OperationType.LAYERNORM
        elif isinstance(module, nn.Embedding):
            return OperationType.EMBEDDING
        else:
            return OperationType.UNKNOWN

    def _get_function_operation(self, func) -> OperationType:
        """Map PyTorch function to operation type"""
        func_name = str(func)
        if "matmul" in func_name:
            return OperationType.MATMUL
        elif "add" in func_name:
            return OperationType.ADD
        elif "mul" in func_name:
            return OperationType.MUL
        elif "div" in func_name or "truediv" in func_name:
            return OperationType.DIV
        elif "softmax" in func_name:
            return OperationType.SOFTMAX
        else:
            return OperationType.UNKNOWN

    def _get_method_operation(self, method_name: str) -> OperationType:
        """Map tensor method name to operation type"""
        method_map = {
            "view": OperationType.VIEW,
            "reshape": OperationType.RESHAPE,
            "transpose": OperationType.TRANSPOSE,
            "permute": OperationType.PERMUTE,
            "squeeze": OperationType.SQUEEZE,
            "unsqueeze": OperationType.UNSQUEEZE,
            "contiguous": OperationType.CONTIGUOUS,
        }
        return method_map.get(method_name, OperationType.UNKNOWN)
