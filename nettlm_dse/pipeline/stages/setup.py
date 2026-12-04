"""
Stage 1: Setup - Graph construction from PyTorch model.

Automatically generates computation graph from any PyTorch model using torch.fx:
- Universal model support (Transformer, CNN, RNN, etc.)
- Automatic node naming from FX graph
- No manual graph construction
- Fail-fast error handling
"""

import importlib.util
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.domain.graph import GraphVisualizer, NeuralNetworkGraph
from nettlm_dse.domain.graph.fx_converter import FXGraphConverter
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


class SetupStage:
    """
    Stage 1: Automatic graph generation from PyTorch models.

    Uses torch.fx symbolic tracing to automatically extract computation graph
    from any PyTorch model. Supports Transformer, CNN, RNN, and custom architectures.
    """

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        workspace_name: str,
        model_config: Dict[str, Any],
    ):
        """
        Initialize setup stage.

        Args:
            workspace_manager: WorkspaceManager instance
            workspace_name: Name of the workspace
            model_config: Model configuration dictionary containing:
                - model_name: Name of the model preset
                - batch_size: Batch size for input (optional)
                - sequence_length: Sequence length for transformers (optional)
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.model_config = model_config
        self.stage_name = "setup"
        self.graph: Optional[NeuralNetworkGraph] = None

    def run(self) -> NeuralNetworkGraph:
        """
        Execute Stage 1: Build computation graph from PyTorch model.

        Returns:
            NeuralNetworkGraph: Constructed graph

        Raises:
            ValueError: If model_name not provided
            FileNotFoundError: If model preset not found
            RuntimeError: If model loading or graph conversion fails
        """
        logger.info("Stage 1: Setup - Building computation graph")

        # Load and parse PyTorch model (required)
        model_name = self.model_config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in model_config")

        # Load model preset
        model_preset = self._load_model_preset(model_name)
        if not model_preset:
            raise FileNotFoundError(f"Model preset not found for: {model_name}")

        # Load PyTorch model and build graph
        logger.info(f"Loading PyTorch model: {model_name}")
        model = self._load_model(model_name, model_preset)
        input_sample = self._create_input_sample(model_preset)
        self._build_graph_from_model(model, input_sample)

        assert self.graph is not None  # Set by _build_graph_from_model
        logger.info(
            f"Graph created: {len(self.graph.nodes)} nodes, "
            f"{len(self.graph.edges)} edges, "
            f"{len(self.graph.tensor_registry.tensors)} tensors"
        )

        # Save outputs
        self._save_outputs()

        return self.graph

    def _save_outputs(self) -> None:
        """Save graph, visualization, stage result, and Stage 2 config."""
        assert self.graph is not None  # Set by _build_graph_from_model
        stage_dir = self.workspace_manager.get_stage_path(self.workspace_name, self.stage_name)

        # 1. Save graph JSON
        self.workspace_manager.save_stage_result(
            self.workspace_name, self.stage_name, "graph.json", self.graph.to_dict()
        )

        # 2. Save visualization
        visualizer = GraphVisualizer()
        viz_file = stage_dir / "graph"
        visualizer.visualize(self.graph, str(viz_file), format="pdf")
        logger.info(f"Visualization saved to {viz_file}.pdf")

        # 3. Generate Stage 2 filter config in stage_2_filter_graph directory
        from .components.stage2_config_generator import Stage2ConfigGenerator

        config_generator = Stage2ConfigGenerator(self.graph)
        stage2_dir = self.workspace_manager.get_stage_path(self.workspace_name, "filter_graph")
        stage2_dir.mkdir(parents=True, exist_ok=True)
        config_path = stage2_dir / "config.json"
        config_generator.generate_config(config_path)
        logger.info(f"Stage 2 config saved to {config_path}")

        # 4. Save stage result
        pe_nodes = sum(1 for n in self.graph.nodes.values() if n.resource_type == "core")
        dram_nodes = sum(1 for n in self.graph.nodes.values() if n.resource_type == "dram")

        stage_result = {
            "stage_name": "setup",
            "success": True,
            "message": f"Successfully created graph with {len(self.graph.nodes)} nodes",
            "data": {
                "total_nodes": len(self.graph.nodes),
                "pe_nodes": pe_nodes,
                "dram_nodes": dram_nodes,
                "model": self.model_config.get("model_name", "unknown"),
            },
            "timestamp": datetime.now().isoformat(),
        }

        self.workspace_manager.save_stage_result(
            self.workspace_name, self.stage_name, "stage_result.json", stage_result
        )

    def _load_model_preset(self, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Load model preset configuration from presets/models/{model_name}.json

        Args:
            model_name: Name of the model preset

        Returns:
            Model preset dictionary or None if not found
        """
        preset_path = Path(f"presets/models/{model_name}.json")
        if not preset_path.exists():
            logger.warning(f"Model preset not found: {preset_path}")
            return None

        model_preset = ConfigManager.load_config(preset_path)
        logger.info(f"Loaded model preset from {preset_path}")
        return model_preset

    def _load_model(self, model_name: str, model_preset: Dict[str, Any]) -> nn.Module:
        """
        Load PyTorch model from preset configuration.

        Args:
            model_name: Name of the model
            model_preset: Model preset dictionary

        Returns:
            Loaded PyTorch model in eval mode

        Raises:
            ValueError: If preset is malformed
            FileNotFoundError: If model file not found
        """
        # Get model file path from preset
        if "model_file" not in model_preset:
            raise ValueError("Model preset must contain 'model_file' field")

        model_path = Path(model_preset["model_file"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Load module
        module_name = f"model_{model_name.replace('-', '_').replace('.', '_')}"
        spec = importlib.util.spec_from_file_location(module_name, model_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module spec from {model_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Get model class
        if "model_class" not in model_preset:
            raise ValueError("Model preset must contain 'model_class' field")

        model_class_name = model_preset["model_class"]
        model_class = getattr(module, model_class_name, None)
        if model_class is None:
            raise ValueError(f"Model class '{model_class_name}' not found in {model_path}")

        # Instantiate model with parameters from preset
        # Filter parameters to match model's __init__ signature
        import inspect

        model_params = model_preset.get("model_parameters", {})
        sig = inspect.signature(model_class.__init__)
        valid_params = {k: v for k, v in model_params.items() if k in sig.parameters}

        logger.info(f"Instantiating {model_class_name} with params: {valid_params}")

        model = model_class(**valid_params)
        model.eval()

        logger.info(f"Loaded model: {model_name}")
        return model

    def _create_input_sample(self, model_preset: Dict[str, Any]) -> torch.Tensor:
        """
        Create input sample tensor from preset configuration.

        Supports multiple model types:
        - Transformer: [batch, seq, embed_dim]
        - CNN: [batch, channels, height, width]
        - RNN: [batch, seq, input_dim]

        Args:
            model_preset: Model preset dictionary

        Returns:
            Input tensor with appropriate shape

        Raises:
            ValueError: If model type is unknown
        """
        input_config = model_preset.get("input_config", {})

        # Get input shape from preset (flexible for different model types)
        if "input_shape" in input_config:
            # Direct shape specification: [batch, *dims]
            input_shape = input_config["input_shape"]
        else:
            # Legacy support for transformer models
            batch_size = input_config.get("batch_size", self.model_config.get("batch_size", 1))

            # Check model type hint (defaults to transformer for backward compatibility)
            model_type = model_preset.get("model_type", "transformer")
            if model_type not in ["transformer", "cnn", "rnn"]:
                raise ValueError(
                    f"Invalid model_type '{model_type}' in preset. "
                    f"Must be one of: transformer, cnn, rnn"
                )

            if model_type == "transformer":
                # Require explicit configuration in preset
                if "sequence_length" not in input_config:
                    raise ValueError(
                        "Model preset must specify 'input_config.sequence_length' for transformer model"
                    )
                sequence_length = input_config["sequence_length"]

                model_params = model_preset.get("model_parameters", {})
                if "embed_dim" not in model_params:
                    raise ValueError(
                        "Model preset must specify 'model_parameters.embed_dim' for transformer model"
                    )
                embed_dim = model_params["embed_dim"]
                input_shape = [batch_size, sequence_length, embed_dim]

            elif model_type == "cnn":
                # Require explicit configuration in preset
                if "channels" not in input_config:
                    raise ValueError(
                        "Model preset must specify 'input_config.channels' for CNN model"
                    )
                if "height" not in input_config or "width" not in input_config:
                    raise ValueError(
                        "Model preset must specify 'input_config.height' and 'input_config.width' for CNN model"
                    )
                channels = input_config["channels"]
                height = input_config["height"]
                width = input_config["width"]
                input_shape = [batch_size, channels, height, width]

            elif model_type == "rnn":
                # Require explicit configuration in preset
                if "sequence_length" not in input_config:
                    raise ValueError(
                        "Model preset must specify 'input_config.sequence_length' for RNN model"
                    )
                if "input_dim" not in input_config:
                    raise ValueError(
                        "Model preset must specify 'input_config.input_dim' for RNN model"
                    )
                sequence_length = input_config["sequence_length"]
                input_dim = input_config["input_dim"]
                input_shape = [batch_size, sequence_length, input_dim]

            else:
                raise ValueError(f"Unknown model type: {model_type}")

        input_sample = torch.randn(*input_shape)
        logger.info(
            f"Created input sample with shape: {list(input_sample.shape)} (type: {model_type})"
        )
        return input_sample

    def _build_graph_from_model(self, model: nn.Module, input_sample: torch.Tensor):
        """
        Build graph from PyTorch model using torch.fx tracing.

        Universal approach for any model type (Transformer, CNN, RNN, etc.)

        Args:
            model: PyTorch model in eval mode
            input_sample: Sample input tensor

        Raises:
            RuntimeError: If model tracing or graph conversion fails
        """
        logger.info("Building graph from PyTorch model using torch.fx")

        traced = self._trace_model(model)
        self._propagate_shapes(traced, input_sample)
        self._convert_to_graph(traced)

    def _trace_model(self, model: nn.Module):
        """
        Trace PyTorch model with torch.fx symbolic tracing.

        Args:
            model: PyTorch model in eval mode

        Returns:
            Traced FX GraphModule

        Raises:
            RuntimeError: If tracing fails
        """
        import torch.fx as fx

        try:
            traced = fx.symbolic_trace(model)
            logger.info(f"Successfully traced model with {len(list(traced.graph.nodes))} FX nodes")
            return traced
        except Exception as e:
            raise RuntimeError(f"Failed to trace model with torch.fx: {e}") from e

    def _propagate_shapes(self, traced, input_sample: torch.Tensor):
        """
        Propagate tensor shapes through FX graph.

        Args:
            traced: FX GraphModule
            input_sample: Sample input tensor for shape inference

        Note:
            Warnings are logged if shape propagation fails, but execution continues
        """
        from torch.fx.passes.shape_prop import ShapeProp

        try:
            ShapeProp(traced).propagate(input_sample)
            logger.info("Successfully propagated shapes through graph")
        except Exception as e:
            logger.warning(f"Shape propagation failed: {e}, continuing without shape info")

    def _convert_to_graph(self, traced):
        """
        Convert FX graph to NeuralNetworkGraph.

        Args:
            traced: FX GraphModule

        Raises:
            RuntimeError: If conversion fails
        """
        graph_id = self.model_config.get("model_name", "model")
        try:
            self.graph = FXGraphConverter().convert(traced, graph_id)
        except Exception as e:
            raise RuntimeError(f"Failed to convert FX graph to NeuralNetworkGraph: {e}") from e

        logger.info(
            f"Successfully converted FX graph: {len(self.graph.nodes)} nodes, "
            f"{len(self.graph.edges)} edges, {len(self.graph.tensor_registry.tensors)} tensors"
        )

        # Add batch dimension no_split constraint to all nodes
        self._add_batch_constraints()

    def _add_batch_constraints(self):
        """
        Add no_split constraint to batch dimension for all nodes that have it.

        Batch dimension is always labeled 'b' in our einsum convention.
        This ensures batch processing is not split across multiple Cores/DRAM partitions.

        Applies to:
        - Compute nodes (PE): All operations with batch dimension
        - Tensor nodes (DRAM): activation_read/write with batch dimension
        """
        assert self.graph is not None  # Set by _build_graph_from_model
        constraints_added = 0

        for _node_id, node in self.graph.nodes.items():
            # Only process nodes with einsum equations
            if not node.einsum_equation:
                continue

            # Parse einsum to check if it has batch dimension 'b'
            einsum = node.einsum_equation
            if "->" not in einsum:
                continue

            # Check if 'b' (batch dimension) exists in the equation
            # Example: "bsi,io->bso" has 'b', "io->io" (weight) does not
            if "b" not in einsum:
                continue

            # Add no_split constraint for batch dimension 'b'
            if node.partition_constraints is None:
                node.partition_constraints = {}

            # Only add if not already constrained
            if "b" not in node.partition_constraints:
                node.partition_constraints["b"] = "no_split"
                constraints_added += 1

        logger.info(f"Added batch dimension no_split constraints to {constraints_added} nodes")
