"""
Neural network graph representation.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from .node_types import OperationNode
from .tensor_edge import TensorEdge
from .tensor_registry import TensorRegistry


class ComponentMapping(BaseModel):
    """
    Mapping between logical and physical IDs.

    Core and DRAM have separate ID spaces, both starting from 0.
    """

    core: List[Dict[str, int]] = Field(
        default_factory=list,
        description="Core mapping: [{'logical_id': 0, 'router_id': 5}, ...]",
    )
    dram: List[Dict[str, int]] = Field(
        default_factory=list,
        description="DRAM mapping: [{'logical_id': 0, 'router_id': 12}, ...]",
    )

    class Config:
        """Pydantic configuration."""

        validate_assignment = True
        extra = "forbid"


class NeuralNetworkGraph(BaseModel):
    """
    Neural network computation graph.

    Core components:
    - nodes: Operation nodes (compute + memory operations)
    - edges: Tensor edges (data flow with transforms)
    - tensor_registry: Central tensor metadata storage
    - component_mapping: Logical to physical ID mapping
    """

    graph_id: str = Field(..., description="Unique graph identifier")
    group_id: Optional[str] = Field(
        default=None, description="Group ID for layer-grouped subgraphs"
    )

    # ==========================================
    # Graph structure
    # ==========================================

    nodes: Dict[str, OperationNode] = Field(
        default_factory=dict, description="Operation nodes (key: node_id)"
    )

    edges: Dict[str, TensorEdge] = Field(
        default_factory=dict, description="Tensor edges (key: edge_id)"
    )

    # ==========================================
    # TensorRegistry - central tensor metadata
    # ==========================================

    tensor_registry: TensorRegistry = Field(
        default_factory=TensorRegistry, description="Central tensor registry"
    )

    # ==========================================
    # Component mapping (Stage 3)
    # ==========================================

    # component_mapping: ComponentMapping = Field(
    #     default_factory=ComponentMapping,
    #     description="Logical to physical ID mapping for Core and DRAM",
    # )

    # ==========================================
    # Metadata
    # ==========================================

    #model_name: Optional[str] = Field(default=None, description="Source model name")
    #hardware_config: Optional[str] = Field(default=None, description="Hardware configuration")

    class Config:
        """Pydantic configuration."""

        validate_assignment = True
        extra = "forbid"

    def add_node(self, node: OperationNode) -> None:
        """Add a node to the graph."""
        if node.node_id in self.nodes:
            raise ValueError(f"Node '{node.node_id}' already exists in graph")
        self.nodes[node.node_id] = node

    def add_edge(self, edge: TensorEdge) -> None:
        """Add an edge to the graph."""
        if edge.edge_id in self.edges:
            raise ValueError(f"Edge '{edge.edge_id}' already exists in graph")

        # Verify source and target nodes exist
        if edge.source_node not in self.nodes:
            raise ValueError(f"Source node '{edge.source_node}' not found in graph")
        if edge.target_node not in self.nodes:
            raise ValueError(f"Target node '{edge.target_node}' not found in graph")

        # Verify tensor exists in registry
        if not self.tensor_registry.exists(edge.tensor_ref):
            raise ValueError(f"Tensor '{edge.tensor_ref}' not found in tensor registry")

        self.edges[edge.edge_id] = edge

    def get_node(self, node_id: str) -> Optional[OperationNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_edge(self, edge_id: str) -> Optional[TensorEdge]:
        """Get an edge by ID."""
        return self.edges.get(edge_id)

    def to_dict(self) -> Dict:
        """Convert graph to dictionary for JSON serialization."""
        return self.model_dump(mode="json")
