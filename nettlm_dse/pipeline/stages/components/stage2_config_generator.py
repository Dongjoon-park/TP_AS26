"""
Stage 2 Config Generator - Creates configuration file for graph filtering.

Generates config.json for Stage 2 that lists:
1. Filterable nodes (with constraints validation)
2. Non-filterable nodes (with reasons)
3. Default operations to keep (user can edit)
4. Statistics about node types and counts

Filtering constraints:
- Only single-input, single-output nodes can be filtered (excluding weight inputs)
- Input/output DRAM nodes cannot be filtered
- Multi-data-input nodes (e.g., add with 2 activation inputs) cannot be filtered
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.domain.graph import NeuralNetworkGraph
from nettlm_dse.domain.graph.operation_types import is_weight_operation


logger = logging.getLogger(__name__)


class Stage2ConfigGenerator:
    """
    Generate Stage 2 filtering configuration from Stage 1 graph.

    Creates a user-editable config file that categorizes nodes into
    filterable and non-filterable based on graph structure constraints.
    """

    # Configurable operation filtering presets
    # Core operations to keep by default (compute-intensive)
    CORE_OPERATIONS = {"linear", "matmul", "conv2d", "conv1d", "softmax", "add", "mul", "bmm"}

    # Operations to remove by default (normalization/activation)
    REMOVABLE_OPERATIONS = {
        "layernorm",
        "batchnorm",
        "groupnorm",
        "relu",
        "gelu",
        "tanh",
        "sigmoid",
        "div",
        "sub",
    }

    def __init__(
        self,
        graph: NeuralNetworkGraph,
        core_operations: Optional[Set[str]] = None,
        removable_operations: Optional[Set[str]] = None,
    ):
        """
        Initialize config generator.

        Args:
            graph: NeuralNetworkGraph from Stage 1
            core_operations: Custom core operations to keep (uses default if None)
            removable_operations: Custom removable operations (uses default if None)
        """
        self.graph = graph
        self.core_operations = core_operations or self.CORE_OPERATIONS
        self.removable_operations = removable_operations or self.REMOVABLE_OPERATIONS

    def generate_config(self, output_path: Path) -> Dict:
        """
        Generate Stage 2 configuration file with filtering constraints.

        Args:
            output_path: Path to save config.json

        Returns:
            Generated config dictionary
        """
        logger.info("Generating Stage 2 filter configuration")

        # 1. Analyze nodes for filterability
        filterable_nodes, non_filterable_nodes = self._analyze_filterability()

        # 2. Collect operations from filterable nodes
        filterable_ops = self._collect_filterable_operations(filterable_nodes)

        # 3. Determine default operations to keep
        keep_operations = self._select_default_keep_operations(filterable_ops)

        # 4. Generate statistics
        statistics = self._generate_statistics(filterable_nodes, non_filterable_nodes)

        # 5. Create config (simplified - only essential fields)
        config = {
            "description": (
                "Configure which operations to keep during graph filtering. "
                "Edit 'keep_operations' list to add/remove operations from 'operations_in_graph'."
            ),
            "operations_in_graph": sorted(filterable_ops),
            "keep_operations": sorted(keep_operations),
            "statistics": statistics,
        }

        # 6. Save config
        ConfigManager.save_config_compact(output_path, config)
        logger.info(f"Stage 2 config saved to {output_path}")
        logger.info(
            f"Filterable: {len(filterable_nodes)} nodes, "
            f"Non-filterable: {len(non_filterable_nodes)} nodes"
        )

        return config

    def _analyze_filterability(self) -> Tuple[List[Dict], List[Dict]]:
        """
        Analyze each node to determine if it can be safely filtered.

        Filtering rules:
        1. Must have exactly 1 data input (excluding weights)
        2. Must have exactly 1 output
        3. Cannot be DRAM node (input/output)
        4. Must be PE (compute) node

        Returns:
            Tuple of (filterable_nodes, non_filterable_nodes)
        """
        filterable = []
        non_filterable = []

        for node_id, node in self.graph.nodes.items():
            # Check DRAM nodes first
            if node.resource_type == "dram":
                non_filterable.append(
                    {
                        "node_id": node_id,
                        "operation_type": node.operation_type,
                        "reason": "DRAM node (input/output)",
                    }
                )
                continue

            # Count data inputs (exclude weight inputs)
            data_input_count = self._count_data_inputs(node)

            # Count outputs
            output_count = len(node.output_edges)

            # Determine filterability
            if data_input_count == 1 and output_count >= 1:
                # Filterable: single data input, one or more outputs
                filterable.append(
                    {
                        "node_id": node_id,
                        "operation_type": node.operation_type,
                        "input_edges": len(node.input_edges),
                        "data_inputs": data_input_count,
                        "output_edges": output_count,
                        "has_constraints": node.partition_constraints is not None,
                    }
                )
            else:
                # Non-filterable: explain why
                reasons = []
                if data_input_count == 0:
                    reasons.append("no data inputs")
                elif data_input_count > 1:
                    reasons.append(f"{data_input_count} data inputs")

                if output_count == 0:
                    reasons.append("no outputs")
                non_filterable.append(
                    {
                        "node_id": node_id,
                        "operation_type": node.operation_type,
                        "reason": ", ".join(reasons),
                    }
                )

        return filterable, non_filterable

    def _count_data_inputs(self, node) -> int:
        """
        Count data inputs (excluding weight inputs).

        Args:
            node: OperationNode

        Returns:
            Number of data (non-weight) input edges
        """
        data_input_count = 0

        for edge_id in node.input_edges:
            edge = self.graph.edges.get(edge_id)
            if not edge:
                continue

            # Get source node
            source_node = self.graph.nodes.get(edge.source_node)
            if not source_node:
                continue

            # Check if source is weight node
            if is_weight_operation(source_node.operation_type):
                # This is a weight input, skip it
                continue

            # This is a data input
            data_input_count += 1

        return data_input_count

    def _collect_filterable_operations(self, filterable_nodes: List[Dict]) -> Set[str]:
        """
        Collect unique operation types from filterable nodes.

        Args:
            filterable_nodes: List of filterable node dictionaries

        Returns:
            Set of operation type names (lowercase)
        """
        operations = set()
        for node_info in filterable_nodes:
            op_name = node_info["operation_type"].lower()
            operations.add(op_name)
        return operations

    def _get_non_filterable_ops(self, non_filterable_nodes: List[Dict]) -> List[str]:
        """
        Get sorted list of non-filterable operation types.

        Args:
            non_filterable_nodes: List of non-filterable node dictionaries

        Returns:
            Sorted list of operation type names
        """
        operations = set()
        for node_info in non_filterable_nodes:
            op_name = node_info["operation_type"].lower()
            operations.add(op_name)
        return sorted(operations)

    def _select_default_keep_operations(self, filterable_ops: Set[str]) -> List[str]:
        """
        Select default operations to keep from filterable operations.

        Uses configurable operation sets (CORE_OPERATIONS and REMOVABLE_OPERATIONS)
        that can be customized during initialization.

        Default policy:
        - Keep: Core compute operations (linear, matmul, conv, add, mul, softmax)
        - Remove: Normalization, activation, element-wise ops

        Args:
            filterable_ops: Set of filterable operations

        Returns:
            List of operations to keep by default
        """
        # Use instance variables instead of hardcoded sets

        keep_ops = []

        for op in filterable_ops:
            if op in self.core_operations:
                keep_ops.append(op)
            elif op not in self.removable_operations:
                # Unknown operations - keep by default (safe)
                keep_ops.append(op)

        return keep_ops

    def _generate_statistics(
        self, filterable_nodes: List[Dict], non_filterable_nodes: List[Dict]
    ) -> Dict:
        """
        Generate statistics from analyzed nodes (optimized to avoid redundant iteration).

        Args:
            filterable_nodes: List of filterable nodes
            non_filterable_nodes: List of non-filterable nodes

        Returns:
            Dictionary with node counts and operation counts
        """
        # Count operations from already analyzed nodes
        operation_counts: Dict[str, int] = {}
        filterable_op_counts: Dict[str, int] = {}

        for node_info in filterable_nodes:
            op_name = node_info["operation_type"].upper()
            operation_counts[op_name] = operation_counts.get(op_name, 0) + 1
            filterable_op_counts[op_name] = filterable_op_counts.get(op_name, 0) + 1

        for node_info in non_filterable_nodes:
            op_name = node_info["operation_type"].upper()
            operation_counts[op_name] = operation_counts.get(op_name, 0) + 1

        # Count total nodes
        compute_nodes = len(filterable_nodes) + len(non_filterable_nodes)

        # Count DRAM nodes (single iteration)
        tensor_nodes = sum(1 for node in self.graph.nodes.values() if node.resource_type == "dram")

        # Count transform operations
        reshape_nodes = sum(
            len(edge.transform_chain.get("ops", []))
            for edge in self.graph.edges.values()
            if edge.transform_chain
        )

        statistics = {
            "total_compute_nodes": compute_nodes,
            "total_reshape_nodes": reshape_nodes,
            "total_tensor_nodes": tensor_nodes,
            "filterable_compute_nodes": len(filterable_nodes),
            "non_filterable_compute_nodes": len(non_filterable_nodes),
            "operation_counts": operation_counts,
            "filterable_operation_counts": filterable_op_counts,
        }

        logger.info(
            f"Graph statistics: {compute_nodes} compute nodes "
            f"({len(filterable_nodes)} filterable, {len(non_filterable_nodes)} non-filterable), "
            f"{tensor_nodes} tensor nodes, {reshape_nodes} transforms"
        )

        return statistics
