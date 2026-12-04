"""
Stage 3: Layer Grouping Stage
Groups operations into subgraphs based on configuration.
"""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.domain.graph import NeuralNetworkGraph, OperationNode, TensorEdge
from nettlm_dse.domain.graph.operation_types import OperationType
from nettlm_dse.domain.graph.resource_type import ResourceType
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


class LayerGroupingStage:
    """Stage 3: Group operations into subgraphs"""

    def __init__(self, workspace_manager: WorkspaceManager, workspace_name: str):
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.stage_name = "layer_grouping"

    def run(
        self,
        input_graph: NeuralNetworkGraph,
        hardware_config: Dict[str, Any],
        seed: Optional[int] = None,
        empty_router_ids: Optional[str] = None,
        init_lp_sm: str = "random",
    ) -> NeuralNetworkGraph:
        """
        Group operations into subgraphs based on config.

        Args:
            input_graph: Input neural network graph
            hardware_config: Hardware configuration dict
            seed: Seed for init_lp_sm="random" (None: a new seed each run)
            init_lp_sm: How Stage 4 builds the initial LP-SM.json: "random" or
                "reference" (manual example). See generate_init_lp_sm().
            empty_router_ids: If set, override router_ids with [-1] in generated LP-SM.json.
                'c' = compute nodes only, 't' = tensor nodes only, 'a' = all nodes.

        Process:
        1. Load grouping config
        2. For each group, create subgraph containing:
           - All nodes in the group
           - All edges connected to those nodes
           - DRAM nodes connected via edges
           - Activation Read/Write nodes for cross-group edges
        """
        logger.info("Starting layer grouping")

        # Load config
        config = self._load_config()
        groups = config.get("groups", {})

        if not groups:
            logger.warning("No groups defined in config - returning input graph")
            return input_graph

        # Validate grouping configuration
        self._validate_grouping(groups, input_graph)

        logger.info(f"Processing {len(groups)} groups")

        # Process each group to create subgraphs
        subgraphs = {}
        for group_name, group_config in groups.items():
            subgraph = self._create_subgraph(group_name, group_config, input_graph)
            subgraphs[group_name] = subgraph
            logger.info(
                f"Created {group_name}: {len(subgraph.nodes)} nodes, {len(subgraph.edges)} edges"
            )

        # Collect inter-group edges information
        inter_group_edges = self._collect_inter_group_edges(groups, input_graph)
        logger.info(f"Found {len(inter_group_edges)} inter-group edges")

        # Calculate tensor ownership (producer and consumers)
        tensor_ownership = self._calculate_tensor_ownership(groups, input_graph)
        logger.info(f"Calculated ownership for {len(tensor_ownership)} tensors")

        # Save each subgraph as separate JSON file
        self._save_subgraphs(subgraphs)

        # Generate and save stage result with inter-group info
        self._save_stage_result(
            subgraphs, groups, inter_group_edges, tensor_ownership, hardware_config, seed,
            init_lp_sm,
        )

        # Post-process LP-SM.json to zero out router_ids if requested
        if empty_router_ids is not None:
            self._apply_empty_router_ids(empty_router_ids)

        logger.info(f"Layer grouping complete: {len(subgraphs)} subgraphs created")

        # Return first subgraph as representative (stages expect a graph)
        # Note: Subsequent stages should load individual group files
        return list(subgraphs.values())[0] if subgraphs else input_graph

    def _load_config(self) -> Dict[str, Any]:
        """Load Stage 3 configuration."""
        stage_path = self.workspace_manager.get_stage_path(self.workspace_name, self.stage_name)
        config_path = stage_path / "config.json"

        if not config_path.exists():
            raise FileNotFoundError(f"Stage 3 config not found: {config_path}")

        return ConfigManager.load_config(config_path)

    def _validate_grouping(self, groups: Dict[str, Any], graph: NeuralNetworkGraph) -> None:
        """
        Validate grouping configuration for completeness and DAG topological ordering.

        Checks:
        1. All compute nodes are assigned to exactly one group (no missing, no duplicates).
        2. Topological ordering: for every edge (u -> v) between compute nodes,
           group_index(u) <= group_index(v). Equivalently, each accumulated prefix
           layer_group_0 ∪ ... ∪ layer_group_i is a valid topological prefix of the DAG.

        Note: We intentionally do NOT require consecutive BFS-levels within a group
        or non-overlapping level ranges between groups. A group may contain a node
        at level 0 alongside a node at level 5 as long as the overall ordering
        respects the DAG. This matches the topological-prefix grouping model used by
        the batch init-point generator.

        Args:
            groups: Group configuration dictionary (insertion order defines group_index)
            graph: Input graph

        Raises:
            ValueError: If validation fails
        """
        compute_nodes = {
            node_id for node_id, node in graph.nodes.items() if node.resource_type.lower() == "core"
        }

        self._validate_node_assignment(groups, compute_nodes)
        self._validate_topological_ordering(groups, graph, compute_nodes)

        logger.info("✓ Grouping validation passed: topological ordering respected")

    def _validate_node_assignment(self, groups: Dict[str, Any], compute_nodes: Set[str]) -> None:
        """Validate that all compute nodes are assigned to exactly one group."""
        assigned_nodes: Set[str] = set()

        for group_name, group_config in groups.items():
            group_nodes = set(group_config.get("nodes", []))

            # Check for duplicates
            duplicates = assigned_nodes & group_nodes
            if duplicates:
                raise ValueError(
                    f"{group_name}: Duplicate nodes found (already assigned to another group): {sorted(duplicates)}"
                )

            assigned_nodes.update(group_nodes)

        # Check for missing nodes
        missing_nodes = compute_nodes - assigned_nodes
        if missing_nodes:
            raise ValueError(f"Missing nodes not assigned to any group: {sorted(missing_nodes)}")

        # Check for extra nodes (not in compute_nodes)
        extra_nodes = assigned_nodes - compute_nodes
        if extra_nodes:
            raise ValueError(f"Invalid nodes assigned (not compute nodes): {sorted(extra_nodes)}")

        logger.info(
            f"✓ All {len(compute_nodes)} compute nodes assigned (no missing, no duplicates)"
        )

    def _validate_topological_ordering(
        self,
        groups: Dict[str, Any],
        graph: NeuralNetworkGraph,
        compute_nodes: Set[str],
    ) -> None:
        """
        Validate that group indices respect the DAG topological order on compute nodes.

        For every edge u -> v where both endpoints are compute nodes, the group index
        of u must be <= the group index of v. A backward edge (later group to earlier
        group) indicates the grouping is not a valid sequence of topological prefixes.
        """
        node_to_group_index: Dict[str, int] = {}
        group_name_by_index: List[str] = []
        for idx, (group_name, group_config) in enumerate(groups.items()):
            group_name_by_index.append(group_name)
            for node_id in group_config.get("nodes", []):
                node_to_group_index[node_id] = idx

        for edge in graph.edges.values():
            src, tgt = edge.source_node, edge.target_node
            if src not in compute_nodes or tgt not in compute_nodes:
                continue
            src_idx = node_to_group_index.get(src)
            tgt_idx = node_to_group_index.get(tgt)
            if src_idx is None or tgt_idx is None:
                continue
            if src_idx > tgt_idx:
                raise ValueError(
                    f"Group ordering violation: edge {src} -> {tgt} goes from "
                    f"{group_name_by_index[src_idx]} (index {src_idx}) back to "
                    f"{group_name_by_index[tgt_idx]} (index {tgt_idx}). "
                    f"Each group must be a topological prefix of the DAG."
                )

    def _compute_node_levels(
        self, graph: NeuralNetworkGraph, nodes_set: Set[str]
    ) -> Dict[str, int]:
        """
        Compute level (depth) for each node using 2-phase approach.

        Phase 1: Compute levels for compute nodes only (PE nodes)
        Phase 2: Assign levels to DRAM nodes based on rules:
        - weight/parameter_read: always -1
        - activation_write: producer_level + 1
        - activation_read: min(consumer_levels) - 1

        Args:
            graph: Graph to analyze
            nodes_set: Set of nodes to include

        Returns:
            Dictionary mapping node_id to level
        """
        # Phase 1: Compute nodes only
        compute_nodes = {
            node_id for node_id in nodes_set if graph.nodes[node_id].resource_type.lower() == "core"
        }
        compute_levels = self._compute_compute_node_levels(graph, compute_nodes)

        # Phase 2: DRAM nodes based on rules
        dram_nodes = {
            node_id for node_id in nodes_set if graph.nodes[node_id].resource_type.lower() == "dram"
        }
        dram_levels = self._compute_dram_node_levels(graph, dram_nodes, compute_levels)

        # Combine results
        return {**compute_levels, **dram_levels}

    def _compute_compute_node_levels(
        self, graph: NeuralNetworkGraph, compute_nodes: Set[str]
    ) -> Dict[str, int]:
        """
        Phase 1: Compute levels for compute nodes (PE) only using BFS.

        All compute nodes start at level 0 if they have no compute predecessors,
        otherwise level = max(compute_predecessor_levels) + 1.

        Args:
            graph: Graph to analyze
            compute_nodes: Set of compute node IDs

        Returns:
            Dictionary mapping compute node_id to level
        """
        adj, in_degree = self._build_adjacency_graph(graph, compute_nodes)
        node_levels: Dict[str, int] = {}
        queue: List[str] = []

        # Initialize: All root compute nodes start at level 0
        for node_id in compute_nodes:
            if in_degree[node_id] == 0:
                node_levels[node_id] = 0
                queue.append(node_id)

        # BFS traversal
        while queue:
            node_id = queue.pop(0)
            current_level = node_levels[node_id]

            for neighbor in adj[node_id]:
                in_degree[neighbor] -= 1

                # Update level (max of all predecessors + 1)
                if neighbor not in node_levels:
                    node_levels[neighbor] = current_level + 1
                else:
                    node_levels[neighbor] = max(node_levels[neighbor], current_level + 1)

                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # Handle unprocessed nodes (cycles or unreachable)
        for node_id in compute_nodes:
            if node_id not in node_levels:
                logger.warning(f"Compute node {node_id} not reachable via BFS, assigning level 0")
                node_levels[node_id] = 0

        return node_levels

    def _compute_dram_node_levels(
        self, graph: NeuralNetworkGraph, dram_nodes: Set[str], compute_levels: Dict[str, int]
    ) -> Dict[str, int]:
        """
        Phase 2: Assign levels to DRAM nodes based on operation type.

        Rules:
        - weight_read / parameter_read: always -1
        - activation_write: producer_compute_node_level + 1
        - activation_read: min(consumer_compute_node_levels) - 1

        Args:
            graph: Graph to analyze
            dram_nodes: Set of DRAM node IDs
            compute_levels: Already computed levels for compute nodes

        Returns:
            Dictionary mapping DRAM node_id to level
        """
        dram_levels: Dict[str, int] = {}

        for node_id in dram_nodes:
            node = graph.nodes[node_id]
            op_type = node.operation_type

            # Rule 1: Weight/parameter nodes always -1
            if op_type in ["weight_read", "parameter_read"]:
                dram_levels[node_id] = -1

            # Rule 2: activation_write = producer + 1
            elif op_type == "activation_write":
                producer_level = self._get_producer_level(graph, node_id, compute_levels)
                dram_levels[node_id] = producer_level + 1

            # Rule 3: activation_read = min(consumers) - 1
            elif op_type == "activation_read":
                consumer_levels = self._get_consumer_levels(graph, node_id, compute_levels)
                if consumer_levels:
                    dram_levels[node_id] = min(consumer_levels) - 1
                else:
                    # No consumers (shouldn't happen, but fallback)
                    logger.warning(
                        f"activation_read node {node_id} has no consumers, assigning level 0"
                    )
                    dram_levels[node_id] = 0

            # Unknown DRAM operation type
            else:
                logger.warning(
                    f"Unknown DRAM operation type '{op_type}' for node {node_id}, assigning level 0"
                )
                dram_levels[node_id] = 0

        return dram_levels

    def _get_producer_level(
        self, graph: NeuralNetworkGraph, dram_node_id: str, compute_levels: Dict[str, int]
    ) -> int:
        """Get the level of the producer (compute node) for an activation_write node."""
        # Find incoming edge from compute node
        for edge in graph.edges.values():
            if edge.target_node == dram_node_id:
                source_node = edge.source_node
                if source_node in compute_levels:
                    return compute_levels[source_node]

        # No producer found (shouldn't happen)
        raise ValueError(
            f"activation_write node '{dram_node_id}' has no compute node producer. "
            f"This indicates graph inconsistency."
        )

    def _get_consumer_levels(
        self, graph: NeuralNetworkGraph, dram_node_id: str, compute_levels: Dict[str, int]
    ) -> List[int]:
        """Get the levels of all consumer (compute nodes) for an activation_read node."""
        consumer_levels = []

        # Find outgoing edges to compute nodes
        for edge in graph.edges.values():
            if edge.source_node == dram_node_id:
                target_node = edge.target_node
                if target_node in compute_levels:
                    consumer_levels.append(compute_levels[target_node])

        return consumer_levels

    def _build_adjacency_graph(
        self, graph: NeuralNetworkGraph, nodes_set: Set[str]
    ) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
        """Build adjacency list and in-degree map for BFS."""
        adj: Dict[str, List[str]] = {node_id: [] for node_id in nodes_set}
        in_degree: Dict[str, int] = {node_id: 0 for node_id in nodes_set}  # noqa: C420

        for edge in graph.edges.values():
            source = edge.source_node
            target = edge.target_node
            if source in nodes_set and target in nodes_set:
                adj[source].append(target)
                in_degree[target] += 1

        return adj, in_degree

    def _create_subgraph(
        self, group_name: str, group_config: Dict[str, Any], input_graph: NeuralNetworkGraph
    ) -> NeuralNetworkGraph:
        """Create subgraph for a single group."""
        group_nodes = set(group_config.get("nodes", []))

        # Collect nodes and edges for this subgraph
        subgraph_nodes: Dict[str, OperationNode] = {}
        subgraph_edges: Dict[str, TensorEdge] = {}

        # Build subgraph components
        self._copy_group_nodes(group_nodes, input_graph, subgraph_nodes)
        self._process_edges(group_nodes, input_graph, subgraph_nodes, subgraph_edges)

        # IMPORTANT: Sort input_edges to ensure INPUT edges come before WEIGHT edges
        # This is required by C++ simulator which assumes input_edges[0] = input, [1] = weight
        self._sort_input_edges(subgraph_nodes, subgraph_edges, input_graph)

        # IMPORTANT: Filter node edges to match edges dict
        # This ensures nodes' input_edges/output_edges only reference edges that exist in edges dict
        self._filter_node_edges(subgraph_nodes, subgraph_edges)

        # Extract group ID from group_name (e.g., "layer_group_0" -> 0)
        group_id = (group_name.split("_")[-1])

        # Create and return subgraph
        return NeuralNetworkGraph(
            graph_id=f"{input_graph.graph_id}_{group_name}",
            group_id=group_id,
            nodes=subgraph_nodes,
            edges=subgraph_edges,
            tensor_registry=input_graph.tensor_registry,  # Share tensor registry
            # component_mapping=input_graph.component_mapping,  # Share component mapping
        )

    def _copy_group_nodes(
        self,
        group_nodes: Set[str],
        input_graph: NeuralNetworkGraph,
        subgraph_nodes: Dict[str, OperationNode],
    ) -> None:
        """Copy all group nodes to subgraph, in input graph order.

        The order is kept fixed because the Stage 4 LP-SM generator breaks ties by it;
        iterating the set would change it with Python's per-process string hash seed.
        """
        for node_id, node in input_graph.nodes.items():
            if node_id in group_nodes:
                subgraph_nodes[node_id] = node

    def _process_edges(
        self,
        group_nodes: Set[str],
        input_graph: NeuralNetworkGraph,
        subgraph_nodes: Dict[str, OperationNode],
        subgraph_edges: Dict[str, TensorEdge],
    ) -> None:
        """Process all edges and add DRAM nodes or Activation Read/Write nodes."""
        for edge_id, edge in input_graph.edges.items():
            source = edge.source_node
            target = edge.target_node

            source_in_group = source in group_nodes
            target_in_group = target in group_nodes

            if source_in_group or target_in_group:
                self._handle_edge(
                    edge_id,
                    edge,
                    source_in_group,
                    target_in_group,
                    input_graph,
                    subgraph_nodes,
                    subgraph_edges,
                )

    def _handle_edge(
        self,
        edge_id: str,
        edge: TensorEdge,
        source_in_group: bool,
        target_in_group: bool,
        input_graph: NeuralNetworkGraph,
        subgraph_nodes: Dict[str, OperationNode],
        subgraph_edges: Dict[str, TensorEdge],
    ) -> None:
        """Handle a single edge based on whether source/target are in group."""
        if source_in_group and target_in_group:
            # Both nodes in group - include edge as-is
            subgraph_edges[edge_id] = edge

            # Ensure edge is in both nodes' edge lists
            # (may not be there if node was copied from full graph with different edge IDs)
            source_id = edge.source_node
            target_id = edge.target_node
            if source_id in subgraph_nodes:
                source_node = subgraph_nodes[source_id]
                if edge_id not in source_node.output_edges:
                    source_node.output_edges.append(edge_id)
            if target_id in subgraph_nodes:
                target_node = subgraph_nodes[target_id]
                if edge_id not in target_node.input_edges:
                    # For matmul/linear ops: INPUT edge must be first
                    # Check if this is an input or weight edge based on source node type
                    source = input_graph.nodes[source_id]
                    is_weight_edge = (
                        "weight" in source.node_id or source.operation_type == "constant"
                    )
                    if is_weight_edge:
                        target_node.input_edges.append(edge_id)  # Weight edges go at the end
                    else:
                        target_node.input_edges.insert(
                            0, edge_id
                        )  # Input edges go at the beginning

        elif source_in_group and not target_in_group:
            self._handle_outgoing_edge(edge, input_graph, subgraph_nodes, subgraph_edges)

        elif target_in_group and not source_in_group:
            self._handle_incoming_edge(edge, input_graph, subgraph_nodes, subgraph_edges)

    def _handle_outgoing_edge(
        self,
        edge: TensorEdge,
        input_graph: NeuralNetworkGraph,
        subgraph_nodes: Dict[str, OperationNode],
        subgraph_edges: Dict[str, TensorEdge],
    ) -> None:
        """Handle edge going out of group (source in group, target outside)."""
        target = edge.target_node
        if self._is_dram_node(target, input_graph):
            # Target is DRAM - include DRAM node and edge
            # Use deep copy to avoid shared references across layer groups
            if target not in subgraph_nodes:
                subgraph_nodes[target] = input_graph.nodes[target].model_copy(deep=True)
            subgraph_edges[edge.edge_id] = edge
        else:
            # Target is compute node in another group - add Activation Write
            act_write_id, act_write_node, new_edge = self._create_activation_write(
                edge, input_graph
            )
            subgraph_nodes[act_write_id] = act_write_node
            subgraph_edges[new_edge.edge_id] = new_edge

            # NOTE: Do NOT include original inter-group edge - target node not in this group
            # _filter_node_edges will remove this edge_id from source node's output_edges

            # IMPORTANT: Update source node's output_edges to include new edge
            source_id = edge.source_node
            if source_id in subgraph_nodes:
                source_node = subgraph_nodes[source_id]
                if new_edge.edge_id not in source_node.output_edges:
                    source_node.output_edges.append(new_edge.edge_id)

    def _handle_incoming_edge(
        self,
        edge: TensorEdge,
        input_graph: NeuralNetworkGraph,
        subgraph_nodes: Dict[str, OperationNode],
        subgraph_edges: Dict[str, TensorEdge],
    ) -> None:
        """Handle edge coming into group (target in group, source outside)."""
        source = edge.source_node
        if self._is_dram_node(source, input_graph):
            # Source is DRAM - include DRAM node and edge
            # Use deep copy to avoid shared references across layer groups
            if source not in subgraph_nodes:
                subgraph_nodes[source] = input_graph.nodes[source].model_copy(deep=True)
            subgraph_edges[edge.edge_id] = edge
        else:
            # Source is compute node in another group - add Activation Read
            act_read_id, act_read_node, new_edge = self._create_activation_read(edge, input_graph)
            subgraph_nodes[act_read_id] = act_read_node
            subgraph_edges[new_edge.edge_id] = new_edge

            # NOTE: Do NOT include original inter-group edge - source node not in this group
            # _filter_node_edges will remove this edge_id from target node's input_edges

            # IMPORTANT: Update target node's input_edges to include new edge
            # For matmul/linear ops: INPUT edge must be first, WEIGHT edge second
            # This matches C++ assumption: input_edges[0] = input, input_edges[1] = weight
            target_id = edge.target_node
            if target_id in subgraph_nodes:
                target_node = subgraph_nodes[target_id]
                if new_edge.edge_id not in target_node.input_edges:
                    # Preserve the original input ordering if possible.
                    insert_idx: Optional[int] = None
                    original_target = input_graph.nodes.get(target_id)
                    if original_target:
                        try:
                            insert_idx = original_target.input_edges.index(edge.edge_id)
                        except ValueError:
                            insert_idx = None

                    if insert_idx is not None:
                        # Replace the original cross-group edge position with the new edge.
                        if edge.edge_id in target_node.input_edges:
                            target_node.input_edges.remove(edge.edge_id)
                        target_node.input_edges.insert(
                            min(insert_idx, len(target_node.input_edges)), new_edge.edge_id
                        )
                    else:
                        # Fall back to original behaviour when we cannot determine ordering.
                        target_node.input_edges.insert(0, new_edge.edge_id)

    def _sort_input_edges(
        self,
        subgraph_nodes: Dict[str, OperationNode],
        subgraph_edges: Dict[str, TensorEdge],
        input_graph: NeuralNetworkGraph,
    ) -> None:
        """
        Sort node input_edges to ensure INPUT edges come before WEIGHT edges.

        C++ simulator assumes: input_edges[0] = input tensor, input_edges[1] = weight tensor
        This sorting ensures correct order for matmul/linear operations.
        """
        for _node_id, node in subgraph_nodes.items():
            if len(node.input_edges) <= 1:
                continue  # No sorting needed for 0 or 1 edges

            # Sort edges: INPUT edges first, WEIGHT edges last
            def is_weight_edge(edge_id: str) -> bool:
                if edge_id not in subgraph_edges:
                    return False  # Edge doesn't exist, will be filtered out later
                edge = subgraph_edges[edge_id]
                source_id = edge.source_node
                if source_id not in input_graph.nodes:
                    return False
                source = input_graph.nodes[source_id]
                # Weight edges: source node contains "weight" or is a constant/parameter
                return "weight" in source.node_id.lower() or source.operation_type in [
                    "constant",
                    "parameter",
                ]

            # Sort: non-weight edges first (input), weight edges last
            node.input_edges = sorted(node.input_edges, key=is_weight_edge)

    def _filter_node_edges(
        self,
        subgraph_nodes: Dict[str, OperationNode],
        subgraph_edges: Dict[str, TensorEdge],
    ) -> None:
        """
        Filter node input_edges/output_edges to only include edges that exist in edges dict.

        This is necessary because DRAM nodes may be shared across multiple groups,
        but each group's edges dict only contains edges relevant to that group.
        """
        available_edges = set(subgraph_edges.keys())

        for _node_id, node in subgraph_nodes.items():
            # Filter input_edges
            filtered_input_edges = [
                edge_id for edge_id in node.input_edges if edge_id in available_edges
            ]
            node.input_edges = filtered_input_edges

            # Filter output_edges
            filtered_output_edges = [
                edge_id for edge_id in node.output_edges if edge_id in available_edges
            ]
            node.output_edges = filtered_output_edges

    def _is_dram_node(self, node_id: str, graph: NeuralNetworkGraph) -> bool:
        """Check if a node is a DRAM node."""
        if node_id not in graph.nodes:
            return False
        node = graph.nodes[node_id]
        return node.resource_type.lower() == "dram"

    def _find_node_group(self, node_id: str, groups: Dict[str, Any]) -> Optional[int]:
        """
        Find which group a node belongs to.

        Args:
            node_id: Node to search for
            groups: Groups configuration dictionary

        Returns:
            Group ID (integer) if found, None otherwise
        """
        for group_name, group_config in groups.items():
            if node_id in group_config.get("nodes", []):
                # Extract group ID from group_name (e.g., "layer_group_0" -> 0)
                return (group_name.split("_")[-1])
        return None

    def _collect_inter_group_edges(
        self, groups: Dict[str, Any], input_graph: NeuralNetworkGraph
    ) -> List[Dict[str, Any]]:
        """
        Collect edges that cross group boundaries.

        Inter-group edges are edges where source and target nodes
        are in different groups. These edges are replaced by
        activation_write/activation_read nodes in subgraphs.

        Args:
            groups: Groups configuration dictionary
            input_graph: Original input graph

        Returns:
            List of inter-group edge information dictionaries
        """
        inter_group_edges = []

        for edge_id, edge in input_graph.edges.items():
            source_node = edge.source_node
            target_node = edge.target_node

            # Find groups for source and target
            source_group = self._find_node_group(source_node, groups)
            target_group = self._find_node_group(target_node, groups)

            # Check if this is an inter-group edge
            # (both nodes must be in groups and in different groups)
            if (
                source_group is not None
                and target_group is not None
                and source_group != target_group
            ):
                inter_group_edges.append(
                    {
                        "edge_id": edge_id,
                        "tensor_ref": edge.tensor_ref,
                        "source_node": source_node,
                        "target_node": target_node,
                        "source_group": source_group,
                        "target_group": target_group,
                    }
                )

        return inter_group_edges

    def _calculate_tensor_ownership(
        self, groups: Dict[str, Any], input_graph: NeuralNetworkGraph
    ) -> Dict[str, Dict[str, Any]]:
        """
        Calculate producer and consumer groups for each tensor.

        For each tensor, identifies:
        - producer_group: The group where the tensor is generated
        - producer_node: The node that generates the tensor
        - consumer_groups: List of groups that use the tensor
        - consumer_nodes: List of nodes that use the tensor

        Args:
            groups: Groups configuration dictionary
            input_graph: Original input graph

        Returns:
            Dictionary mapping tensor_ref to ownership information
        """
        tensor_ownership: Dict[str, Dict[str, Any]] = {}

        # Process each edge to find producer and consumers
        for _edge_id, edge in input_graph.edges.items():
            tensor_ref = edge.tensor_ref
            if not tensor_ref:
                continue

            source_node = edge.source_node
            target_node = edge.target_node

            # Find groups for source and target
            source_group = self._find_node_group(source_node, groups)
            target_group = self._find_node_group(target_node, groups)

            # Initialize tensor ownership if not exists
            if tensor_ref not in tensor_ownership:
                tensor_ownership[tensor_ref] = {
                    "producer_group": source_group,
                    "producer_node": source_node,
                    "consumer_groups": [],
                    "consumer_nodes": [],
                }

            # Add consumer information
            if (
                target_group is not None
                and target_node not in tensor_ownership[tensor_ref]["consumer_nodes"]
            ):
                if target_group not in tensor_ownership[tensor_ref]["consumer_groups"]:
                    tensor_ownership[tensor_ref]["consumer_groups"].append(target_group)
                tensor_ownership[tensor_ref]["consumer_nodes"].append(target_node)

        # Post-process: For tensors with producer_group=None (e.g., activation_read nodes),
        # assign the first consumer group as the owner
        for tensor_ref, ownership in tensor_ownership.items():
            if ownership["producer_group"] is None and ownership["consumer_groups"]:
                # Assign first consumer as owner
                first_consumer_group = min(ownership["consumer_groups"])
                ownership["producer_group"] = first_consumer_group
                logger.info(
                    f"Tensor '{tensor_ref}' has no producer group (node '{ownership['producer_node']}' "
                    f"not in any group). Assigning first consumer group {first_consumer_group} as owner."
                )

        return tensor_ownership

    def _generate_pseudo_einsum(self, edge: TensorEdge, graph: NeuralNetworkGraph) -> str:
        """
        Generate pseudo einsum equation for activation read/write nodes.

        Uses actual dimension labels from producer node's einsum if available.
        Otherwise generates generic labels based on tensor shape.

        Args:
            edge: Edge containing tensor reference
            graph: Graph containing tensor registry

        Returns:
            Pseudo einsum equation (e.g., "bso->bso" for 3D tensor)
        """
        # Get tensor shape from registry
        tensor_ref = edge.tensor_ref
        if not tensor_ref or tensor_ref not in graph.tensor_registry.tensors:
            # Default to 3D if tensor not found
            return "abc->abc"

        tensor_info = graph.tensor_registry.tensors[tensor_ref]

        # Try to get dimension labels from producer node's einsum
        producer_node_id = tensor_info.producer_node
        if producer_node_id in graph.nodes:
            producer_node = graph.nodes[producer_node_id]
            if producer_node.einsum_equation and "->" in producer_node.einsum_equation:
                # Extract output dims from producer's einsum
                # E.g., "bsi,io->bso" → "bso"
                output_dims = producer_node.einsum_equation.split("->")[1]
                # Identity einsum using actual dimension labels
                pseudo_einsum = f"{output_dims}->{output_dims}"
                return pseudo_einsum

        # Fallback: Generate generic dimension labels (a, b, c, d, e, ...)
        num_dims = len(tensor_info.shape)
        dim_labels = "".join(chr(ord("a") + i) for i in range(num_dims))

        # Identity einsum: same labels on both sides
        pseudo_einsum = f"{dim_labels}->{dim_labels}"

        return pseudo_einsum

    def _inherit_partition_constraints(
        self, edge: TensorEdge, graph: NeuralNetworkGraph
    ) -> Optional[Dict[str, str]]:
        """
        Inherit partition constraints from producer node.

        Activation read/write nodes should have the same partition constraints
        as their producer nodes since they represent the same tensor.

        Additionally, batch dimension ('b') is always enforced as 'no_split'.

        Args:
            edge: Edge containing tensor reference
            graph: Graph containing tensor registry

        Returns:
            Partition constraints dict or None
        """
        tensor_ref = edge.tensor_ref
        if not tensor_ref or tensor_ref not in graph.tensor_registry.tensors:
            return None

        tensor_info = graph.tensor_registry.tensors[tensor_ref]
        producer_node_id = tensor_info.producer_node

        constraints = {}

        if producer_node_id in graph.nodes:
            producer_node = graph.nodes[producer_node_id]
            # Copy constraints from producer
            if producer_node.partition_constraints:
                constraints = dict(producer_node.partition_constraints)

        # Enforce batch dimension as no_split
        # Extract dimension labels from producer's einsum to find batch dim
        if producer_node_id in graph.nodes:
            producer_node = graph.nodes[producer_node_id]
            if producer_node.einsum_equation and "->" in producer_node.einsum_equation:
                output_dims = producer_node.einsum_equation.split("->")[1]
                # If first dimension is 'b', enforce no_split
                if output_dims and output_dims[0] == "b":
                    constraints["b"] = "no_split"

        return constraints if constraints else None

    def _create_activation_write(
        self, original_edge: TensorEdge, input_graph: NeuralNetworkGraph
    ) -> Tuple[str, OperationNode, TensorEdge]:
        """Create Activation Write node for cross-group output edge."""
        # Use tensor_ref as node name for consistency
        act_id = original_edge.tensor_ref

        # Create new edge from source to activation write
        new_edge_id = f"{original_edge.source_node}_to_{act_id}"
        new_edge = TensorEdge(
            edge_id=new_edge_id,
            source_node=original_edge.source_node,
            target_node=act_id,
            tensor_ref=original_edge.tensor_ref,
        )

        # Generate pseudo einsum based on tensor shape
        pseudo_einsum = self._generate_pseudo_einsum(original_edge, input_graph)

        # Inherit partition constraints from producer node
        partition_constraints = self._inherit_partition_constraints(original_edge, input_graph)

        # Create Activation Write node
        act_node = OperationNode(
            node_id=act_id,
            operation_type=OperationType.ACTIVATION_WRITE,
            resource_type=ResourceType.DRAM,
            input_edges=[new_edge_id],
            output_edges=[],  # No output edges for write
            einsum_equation=pseudo_einsum,
            partition_constraints=partition_constraints,
        )

        return act_id, act_node, new_edge

    def _create_activation_read(
        self, original_edge: TensorEdge, input_graph: NeuralNetworkGraph
    ) -> Tuple[str, OperationNode, TensorEdge]:
        """
        Create Activation Read node for cross-group input edge.

        Transform chain from original edge is assigned to the new edge
        (target group takes the transform).
        """
        # Use tensor_ref as node name for consistency
        act_id = original_edge.tensor_ref

        # Create new edge from activation read to target
        # Important: Preserve transform_chain from original edge
        new_edge_id = f"{act_id}_to_{original_edge.target_node}"
        new_edge = TensorEdge(
            edge_id=new_edge_id,
            source_node=act_id,
            target_node=original_edge.target_node,
            tensor_ref=original_edge.tensor_ref,
            transform_chain=original_edge.transform_chain,  # Target group gets transform
        )

        # Generate pseudo einsum based on tensor shape
        pseudo_einsum = self._generate_pseudo_einsum(original_edge, input_graph)

        # Inherit partition constraints from producer node
        partition_constraints = self._inherit_partition_constraints(original_edge, input_graph)

        # Create Activation Read node
        act_node = OperationNode(
            node_id=act_id,
            operation_type=OperationType.ACTIVATION_READ,
            resource_type=ResourceType.DRAM,
            input_edges=[],  # No input edges for read
            output_edges=[new_edge_id],
            einsum_equation=pseudo_einsum,
            partition_constraints=partition_constraints,
        )

        return act_id, act_node, new_edge

    def _save_subgraphs(self, subgraphs: Dict[str, NeuralNetworkGraph]):
        """Save each subgraph as separate JSON file and visualize."""
        from nettlm_dse.domain.graph import GraphVisualizer

        stage_path = self.workspace_manager.get_stage_path(self.workspace_name, self.stage_name)

        for group_name, subgraph in subgraphs.items():
            # Save subgraph as JSON
            graph_file = stage_path / f"{group_name}.json"
            graph_json = subgraph.model_dump_json(indent=2)
            graph_file.write_text(graph_json)
            logger.info(f"Saved {group_name} to {graph_file}")

            # Visualize subgraph
            viz_file = stage_path / f"{group_name}"
            visualizer = GraphVisualizer()
            result = visualizer.visualize(subgraph, str(viz_file), format="pdf")
            if result:
                logger.info(f"Saved {group_name} visualization to {result}")

    def _save_stage_result(
        self,
        subgraphs: Dict[str, NeuralNetworkGraph],
        groups: Dict[str, Any],
        inter_group_edges: List[Dict[str, Any]],
        tensor_ownership: Dict[str, Dict[str, Any]],
        hardware_config: Dict[str, Any],
        seed: Optional[int] = None,
        init_lp_sm: str = "random",
    ):
        """
        Generate and save stage result summary with inter-group information.

        Args:
            subgraphs: Created subgraphs for each group
            groups: Group configuration
            inter_group_edges: List of edges crossing group boundaries
            seed: Seed for init_lp_sm="random" (None: a new seed each run)
            init_lp_sm: Initial LP-SM mode, see generate_init_lp_sm()
            tensor_ownership: Producer/consumer information for each tensor
            hardware_config: Hardware configuration for Stage 4 generation
        """
        from datetime import datetime

        stage_path = self.workspace_manager.get_stage_path(self.workspace_name, self.stage_name)

        # Build group summaries
        group_summaries = []
        group_ids = []
        total_compute_nodes = 0
        total_weight_tensors = 0

        for idx, (_group_name, subgraph) in enumerate(subgraphs.items()):
            # Count node types
            compute_nodes = []
            for node_id, node in subgraph.nodes.items():
                if node.resource_type == ResourceType.CORE:
                    compute_nodes.append(
                        {
                            "id": node_id,
                            "operation": str(node.operation_type).upper(),
                            "fx_name": node_id,
                        }
                    )
                    total_compute_nodes += 1

            # Count tensor types
            weight_tensors = 0
            for _tensor_name, tensor_info in subgraph.tensor_registry.tensors.items():
                if tensor_info.is_weight:
                    weight_tensors += 1

            total_weight_tensors += weight_tensors

            group_summaries.append(
                {
                    "group_id": subgraph.group_id,
                    "num_compute_nodes": len(compute_nodes),
                    "compute_node_names": compute_nodes,
                    "num_weight_tensors": weight_tensors,
                }
            )
            group_ids.append(subgraph.group_id)

        # Create stage result with inter-group information
        stage_result = {
            "stage_name": "layer_grouping",
            "success": True,
            "message": f"Created {len(subgraphs)} layer groups",
            "data": {
                "num_groups": len(subgraphs),
                "group_ids": group_ids,
                "groups": group_summaries,
                "total_compute_nodes": total_compute_nodes,
                "total_weight_tensors": total_weight_tensors,
                "inter_group_edges": inter_group_edges,
                "tensor_ownership": tensor_ownership,
            },
            "timestamp": datetime.now().isoformat(),
        }

        # Save stage result
        result_file = stage_path / "stage_result.json"
        ConfigManager.save_config_compact(result_file, stage_result)
        logger.info(f"Saved stage result to {result_file}")
        logger.info(f"  - Inter-group edges: {len(inter_group_edges)}")
        logger.info(f"  - Tracked tensors: {len(tensor_ownership)}")

        # Auto-generate Stage 4 partitioning config
        logger.info("Generating Stage 4 partitioning configuration")
        import traceback

        from nettlm_dse.pipeline.stages.components.stage4_lp_sm_generator import (
            generate_init_lp_sm,
        )
        from nettlm_dse.pipeline.stages.components.vis_report_config_generator import (
            VisReportConfigGenerator,
        )

        logger.info(f"Initial LP-SM mode: {init_lp_sm}")
        try:
            config_path = generate_init_lp_sm(
                self.workspace_manager, self.workspace_name, hardware_config,
                init_lp_sm=init_lp_sm, seed=seed,
            )
            logger.info(f"Stage 4 LP-SM auto-generated: {config_path}")
        except Exception as e:
            logger.error(f"Failed to auto-generate Stage 4 LP-SM: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            logger.warning("You can manually create Stage 4 LP-SM later")

        # Auto-generate unified visualization config
        logger.info("Generating unified visualization report configuration")
        vis_gen = VisReportConfigGenerator(self.workspace_manager, self.workspace_name)
        try:
            vis_config_path = vis_gen.generate(hardware_config)
            logger.info(f"Visualization config auto-generated: {vis_config_path}")
        except Exception as e:
            logger.error(f"Failed to auto-generate visualization config: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            logger.warning("Visualization config generation failed - plots will use defaults")

    def _apply_empty_router_ids(self, mode: str) -> None:
        """
        Override router_ids with [-1, ..., -1] (same count as original) in LP-SM.json.

        Args:
            mode: 'c' = compute nodes only, 't' = tensor nodes only, 'a' = all nodes.
        """
        import json

        stage4_path = self.workspace_manager.get_stage_path(self.workspace_name, "simulation")
        lp_sm_path = stage4_path / "LP-SM.json"

        if not lp_sm_path.exists():
            logger.warning(f"LP-SM.json not found at {lp_sm_path}, skipping --empty")
            return

        with open(lp_sm_path, "r") as f:
            lp_sm = json.load(f)

        partitions = lp_sm.get("partitions", {})
        empty_compute = mode in ("c", "a")
        empty_tensor = mode in ("t", "a")

        for group_data in partitions.values():
            if empty_compute:
                for node in group_data.get("compute_nodes", {}).values():
                    n = len(node.get("router_ids", [-1]))
                    node["router_ids"] = [-1] * n
            if empty_tensor:
                for node in group_data.get("tensor_nodes", {}).values():
                    n = len(node.get("router_ids", [-1]))
                    node["router_ids"] = [-1] * n

        ConfigManager.save_config_compact(lp_sm_path, lp_sm)
        logger.info(f"Applied --empty {mode}: router_ids set to [-1]*N in {lp_sm_path}")
