"""
Graph visualization for new architecture.
"""

import logging
from typing import Optional

from nettlm_dse.domain.graph.nn_graph import NeuralNetworkGraph


logger = logging.getLogger(__name__)


class GraphVisualizer:
    """Visualize neural network graphs using graphviz."""

    def visualize(
        self, graph: NeuralNetworkGraph, output_path: str, format: str = "svg"
    ) -> Optional[str]:
        """
        Visualize graph and save to file.

        Args:
            graph: NeuralNetworkGraph instance
            output_path: Output file path (without extension)
            format: Output format ('svg', 'png', 'pdf')

        Returns:
            Path to generated file, or None if graphviz not available
        """
        try:
            import graphviz
        except ImportError:
            logger.warning("graphviz not installed. Skipping visualization.")
            return None

        dot = graphviz.Digraph(comment="Neural Network Graph")

        # Graph attributes
        dot.attr(rankdir="TB")  # Top to bottom
        dot.attr("node", fontsize="10")
        dot.attr("edge", fontsize="8")

        # Add nodes
        for node_id, node in graph.nodes.items():
            self._add_node(dot, graph, node_id, node)

        # Add edges
        for _edge_id, edge in graph.edges.items():
            self._add_edge(dot, graph, edge)

        # Render
        output_base = str(output_path).replace(f".{format}", "")
        dot.render(output_base, format=format, cleanup=True)

        logger.info(f"Graph visualization saved to {output_base}.{format}")
        return f"{output_base}.{format}"

    def _add_node(self, dot, graph: NeuralNetworkGraph, node_id: str, node) -> None:
        """Add a single node to the graph."""
        # Create label
        label = f"[{node_id}]\\n{node.operation_type}"

        # Add einsum for compute nodes
        if node.einsum_equation:
            label += f"\\n{node.einsum_equation}"

        # Choose shape and color based on resource type and operation type
        if node.resource_type == "core":
            # Compute operations - blue boxes
            dot.node(node_id, label, shape="box", color="blue", style="filled", fillcolor="#E3F2FD")
        else:  # dram
            # Memory operations - different colors for weight vs activation
            if "weight" in node.operation_type:
                # Weight operations - orange (static, read-only)
                dot.node(
                    node_id,
                    label,
                    shape="ellipse",
                    color="orange",
                    style="filled",
                    fillcolor="#FFF3E0",
                )
            elif "read" in node.operation_type:
                # Activation read - green
                dot.node(
                    node_id,
                    label,
                    shape="ellipse",
                    color="green",
                    style="filled",
                    fillcolor="#E8F5E9",
                )
            else:  # activation write
                # Activation write - dark green
                dot.node(
                    node_id,
                    label,
                    shape="ellipse",
                    color="darkgreen",
                    style="filled",
                    fillcolor="#E8F5E9",
                )

    def _add_edge(self, dot, graph: NeuralNetworkGraph, edge) -> None:
        """Add an edge to the graph."""
        # Get tensor info
        tensor = graph.tensor_registry.get(edge.tensor_ref)
        label = f"{edge.tensor_ref}\\n{tensor.shape}" if tensor else edge.tensor_ref

        # Add transform info if present
        if edge.transform_chain:
            shapes = edge.transform_chain.get("shapes", [])
            ops = edge.transform_chain.get("ops", [])

            if shapes and len(shapes) >= 2:
                # Show input shape → output shape
                label += "\\n[Transform]"
                label += f"\\n{shapes[0]} →"

                # Show each transform step
                for i, op in enumerate(ops):
                    op_name = op.get("op", "transform")
                    if i + 1 < len(shapes):
                        label += f"\\n  {op_name} → {shapes[i + 1]}"
            else:
                label += "\\n[T]"  # Fallback if no shapes

        dot.edge(edge.source_node, edge.target_node, label=label)
