"""
Stage 2: Filter Graph - Remove filterable operations based on configuration.

Reads Stage 2 config and removes operations not in keep_operations list,
reconnecting the graph by creating bypass edges with merged transform chains.
"""

import contextlib
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.common.utils.utils import is_weight_operation
from nettlm_dse.domain.graph import GraphVisualizer, NeuralNetworkGraph, OperationNode, TensorEdge
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


class FilterGraphStage:
    """
    Stage 2: Filter Graph based on configuration.

    Removes filterable operations and reconnects graph with bypass edges.
    """

    def __init__(self, workspace_manager: WorkspaceManager, workspace_name: str):
        """
        Initialize filter graph stage.

        Args:
            workspace_manager: WorkspaceManager instance
            workspace_name: Name of the workspace
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name
        self.stage_name = "filter_graph"
        self.graph: Optional[NeuralNetworkGraph] = None

    def run(self, input_graph: NeuralNetworkGraph) -> NeuralNetworkGraph:
        """
        Execute graph filtering.

        Args:
            input_graph: Graph from Stage 1

        Returns:
            Filtered graph with bypass edges
        """
        logger.info(
            f"Starting graph filtering: {len(input_graph.nodes)} nodes, {len(input_graph.edges)} edges"
        )

        # Create deep copy for modification
        filtered_graph = NeuralNetworkGraph.model_validate(input_graph.model_dump())
        self.graph = filtered_graph

        # Load config
        config = self._load_config()
        keep_operations = set(config.get("keep_operations", []))

        # Validate config
        self._validate_config(config, filtered_graph)

        logger.info(f"Keep operations: {sorted(keep_operations)}")

        # Identify nodes to remove
        remove_nodes = self._identify_removable_nodes(keep_operations)
        logger.info(f"Nodes to remove: {len(remove_nodes)}")

        if not remove_nodes:
            logger.info("No nodes to remove")
            self._save_results(filtered_graph, set(), [], [])
            return filtered_graph

        # Analyze reconnections needed
        reconnections = self._analyze_reconnections(remove_nodes)
        logger.info(f"Reconnections to create: {len(reconnections)}")

        # Create bypass edges
        new_edges = self._create_bypass_edges(reconnections)
        logger.info(f"New bypass edges: {len(new_edges)}")

        # Remove nodes and old edges
        self._remove_nodes_and_edges(remove_nodes)

        # Remove orphaned weight nodes
        orphaned_weights = self._identify_orphaned_weights()
        if orphaned_weights:
            logger.info(f"Removing {len(orphaned_weights)} orphaned weight nodes")
            self._remove_nodes_and_edges(orphaned_weights)

        # Validate graph
        self._validate_graph()
        logger.info(
            f"Filtering complete: {len(filtered_graph.nodes)} nodes ({len(remove_nodes)} removed), "
            f"{len(filtered_graph.edges)} edges"
        )

        # Add partition constraints based on transform chains
        self._add_partition_constraints(filtered_graph)
        logger.info("Partition constraints added based on transform chains")

        # Save results
        self._save_results(filtered_graph, remove_nodes, reconnections, new_edges)

        # Generate Stage 3 config
        self._generate_stage3_config(filtered_graph)

        return filtered_graph

    def _load_config(self) -> Dict[str, Any]:
        """Load Stage 2 configuration."""
        stage_path = self.workspace_manager.get_stage_path(self.workspace_name, self.stage_name)
        config_path = stage_path / "config.json"

        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        return ConfigManager.load_config(config_path)

    def _validate_config(self, config: Dict[str, Any], graph: NeuralNetworkGraph) -> None:
        """
        Validate Stage 2 configuration.

        Checks:
        1. keep_operations field exists and is non-empty
        2. All operations in keep_operations are valid operation types
        3. At least some nodes will remain after filtering

        Args:
            config: Configuration dictionary
            graph: Input graph to validate against

        Raises:
            ValueError: If validation fails
        """
        # Check 1: keep_operations exists
        if "keep_operations" not in config:
            raise ValueError("Config missing required field: 'keep_operations'")

        keep_operations = config.get("keep_operations", [])

        # Check 2: keep_operations is non-empty
        if not keep_operations:
            raise ValueError("Config 'keep_operations' cannot be empty")

        # Check 3: All keep_operations are valid
        # Get all unique operation types from graph
        graph_operations = set()
        for node in graph.nodes.values():
            if node.resource_type.lower() == "core":  # Only compute nodes
                graph_operations.add(node.operation_type)

        keep_ops_set = set(keep_operations)

        # Check if any keep_operations exist in graph
        valid_keeps = keep_ops_set & graph_operations
        if not valid_keeps:
            raise ValueError(
                f"No operations from keep_operations found in graph.\n"
                f"  Keep operations: {sorted(keep_ops_set)}\n"
                f"  Available operations: {sorted(graph_operations)}"
            )

        # Warn about operations in config that don't exist in graph
        invalid_keeps = keep_ops_set - graph_operations
        if invalid_keeps:
            logger.warning(
                f"Some keep_operations not found in graph (will be ignored): {sorted(invalid_keeps)}"
            )

        # Check 4: At least some nodes will remain (count nodes with keep_operations)
        nodes_to_keep = sum(
            1
            for node in graph.nodes.values()
            if node.resource_type.lower() == "core" and node.operation_type in keep_ops_set
        )

        if nodes_to_keep == 0:
            raise ValueError(
                f"Config would remove ALL compute nodes. At least one node must remain.\n"
                f"  Keep operations: {sorted(keep_ops_set)}\n"
                f"  Graph operations: {sorted(graph_operations)}"
            )

        logger.info(
            f"✓ Config validation passed: {len(valid_keeps)} valid keep operations, "
            f"{nodes_to_keep} nodes will remain"
        )

    def _identify_removable_nodes(self, keep_operations: Set[str]) -> Set[str]:
        """
        Identify nodes that can be safely removed.

        A node is removable if:
        1. Its operation is not in keep_operations
        2. It's a compute node (not DRAM)
        3. It has exactly 1 data input
        4. It has at least 1 output
        """
        assert self.graph is not None  # Set in run() method
        remove_nodes = set()

        for node_id, node in self.graph.nodes.items():
            # Skip DRAM nodes
            if node.resource_type == "dram":
                continue

            # Skip if operation should be kept
            if node.operation_type.lower() in keep_operations:
                continue

            # Check filterability: single data input, at least one output
            if self._is_filterable(node):
                remove_nodes.add(node_id)

        return remove_nodes

    def _is_filterable(self, node: OperationNode) -> bool:
        """Check if node can be safely filtered."""
        assert self.graph is not None  # Set in run() method
        # Count data inputs (exclude weight/parameter inputs)
        data_inputs = 0
        for edge_id in node.input_edges:
            edge = self.graph.edges.get(edge_id)
            if not edge:
                continue
            source_node = self.graph.nodes.get(edge.source_node)
            if not source_node:
                continue
            # Skip weight operations
            if is_weight_operation(source_node.operation_type):
                continue
            data_inputs += 1

        # Must have exactly 1 data input and at least 1 output
        return data_inputs == 1 and len(node.output_edges) > 0

    def _analyze_reconnections(self, remove_nodes: Set[str]) -> List[Dict]:
        """
        Analyze what reconnections are needed.

        For each node being removed, find its source and targets,
        and create reconnection info with merged transform chains.

        Handles chains of removed nodes by traversing backwards to find
        the first non-removed source, and forwards to find non-removed targets.
        """
        assert self.graph is not None  # Set in run() method
        reconnections = []
        seen_pairs = set()  # Track (from_node, to_node) to avoid duplicates

        # Visit removed nodes in graph order: set order changes with Python's per-process
        # string hash seed, and it decides the order of the new edges.
        for node_id in [nid for nid in self.graph.nodes if nid in remove_nodes]:
            node = self.graph.nodes[node_id]

            # Find data input edge
            input_edge = self._get_data_input_edge(node)
            if not input_edge:
                continue

            # Traverse backwards to find first non-removed source
            source_node_id = input_edge.source_node
            source_chain = [input_edge.transform_chain]
            source_tensor_ref = input_edge.tensor_ref  # Track original tensor_ref

            while source_node_id in remove_nodes:
                source_node = self.graph.nodes[source_node_id]
                source_input_edge = self._get_data_input_edge(source_node)

                if not source_input_edge:
                    # Dead end - no valid source found
                    break

                # Add transform chain from this intermediate node
                source_chain.insert(0, source_input_edge.transform_chain)
                source_tensor_ref = source_input_edge.tensor_ref  # Update tensor_ref as we go back
                source_node_id = source_input_edge.source_node

            # If source is still in remove_nodes, we couldn't find a valid source
            if source_node_id in remove_nodes:
                continue

            # Traverse forwards to find all non-removed targets
            # Use BFS to handle multiple output paths
            from collections import deque

            queue = deque([(node_id, node, list(source_chain))])
            visited = {node_id}

            while queue:
                current_id, current_node, chain_so_far = queue.popleft()

                # Get all output edges from current node
                for out_edge_id in current_node.output_edges:
                    out_edge = self.graph.edges[out_edge_id]
                    target_node_id = out_edge.target_node

                    # Build transform chain up to this point
                    edge_chain = chain_so_far + [out_edge.transform_chain]

                    if target_node_id in remove_nodes:
                        # Target is also being removed - continue traversal
                        if target_node_id not in visited:
                            visited.add(target_node_id)
                            target_node = self.graph.nodes[target_node_id]
                            queue.append((target_node_id, target_node, edge_chain))
                    else:
                        # Found a non-removed target - create reconnection
                        # Check for duplicates
                        pair_key = (source_node_id, target_node_id)
                        if pair_key in seen_pairs:
                            continue  # Skip duplicate

                        seen_pairs.add(pair_key)

                        # Merge all transform chains in the path
                        merged_chain = None
                        for tc in edge_chain:
                            merged_chain = self._merge_transforms(merged_chain, tc)

                        reconnections.append(
                            {
                                "from_node": source_node_id,
                                "to_node": target_node_id,
                                "tensor_ref": source_tensor_ref,  # Use tensor from final source
                                "transform_chain": merged_chain,
                                #"partition_info": out_edge.partition_info,
                            }
                        )

        return reconnections

    def _get_data_input_edge(self, node: OperationNode) -> Optional[TensorEdge]:
        """Get the data input edge (excluding weight inputs)."""
        assert self.graph is not None  # Set in run() method
        for edge_id in node.input_edges:
            edge = self.graph.edges.get(edge_id)
            if not edge:
                continue
            source_node = self.graph.nodes.get(edge.source_node)
            if not source_node:
                continue
            # Skip weight operations
            if source_node.operation_type.lower() in ["getattr", "get_attr", "parameter"]:
                continue
            return edge
        return None

    def _merge_transforms(self, chain1: Optional[Dict], chain2: Optional[Dict]) -> Optional[Dict]:
        """Merge two transform chains."""
        if not chain1 and not chain2:
            return None

        ops = []
        if chain1 and chain1.get("ops"):
            ops.extend(chain1["ops"])
        if chain2 and chain2.get("ops"):
            ops.extend(chain2["ops"])

        return {"ops": ops} if ops else None

    def _create_bypass_edges(self, reconnections: List[Dict]) -> List[TensorEdge]:
        """Create new bypass edges."""
        assert self.graph is not None  # Set in run() method
        new_edges = []
        edge_counter: dict[tuple[str, str], int] = {}

        for recon in reconnections:
            from_node = recon["from_node"]
            to_node = recon["to_node"]

            # Generate unique edge ID
            key = (from_node, to_node)
            counter = edge_counter.get(key, 0)
            edge_id = f"{from_node}_to_{to_node}_{counter}"
            edge_counter[key] = counter + 1

            # Create new edge
            new_edge = TensorEdge(
                edge_id=edge_id,
                source_node=from_node,
                target_node=to_node,
                tensor_ref=recon["tensor_ref"],
                transform_chain=recon["transform_chain"],
                #partition_info=recon["partition_info"],
            )

            # Add to graph
            self.graph.edges[edge_id] = new_edge

            # Update node edge lists
            self.graph.nodes[from_node].output_edges.append(edge_id)
            self.graph.nodes[to_node].input_edges.append(edge_id)

            new_edges.append(new_edge)

        return new_edges

    def _remove_nodes_and_edges(self, remove_nodes: Set[str]):
        """Remove nodes and their associated edges."""
        assert self.graph is not None  # Set in run() method
        # Collect edges to remove
        edges_to_remove = set()
        for node_id in remove_nodes:
            node = self.graph.nodes[node_id]
            edges_to_remove.update(node.input_edges)
            edges_to_remove.update(node.output_edges)

        # Remove edges
        for edge_id in edges_to_remove:
            if edge_id in self.graph.edges:
                edge = self.graph.edges[edge_id]

                # Remove from source node's output_edges
                if edge.source_node in self.graph.nodes:
                    source_node = self.graph.nodes[edge.source_node]
                    if edge_id in source_node.output_edges:
                        source_node.output_edges.remove(edge_id)

                # Remove from target node's input_edges
                if edge.target_node in self.graph.nodes:
                    target_node = self.graph.nodes[edge.target_node]
                    if edge_id in target_node.input_edges:
                        target_node.input_edges.remove(edge_id)

                # Remove edge
                del self.graph.edges[edge_id]

        # Remove nodes
        for node_id in remove_nodes:
            if node_id in self.graph.nodes:
                del self.graph.nodes[node_id]

    def _validate_graph(self):
        """Validate graph integrity."""
        assert self.graph is not None  # Set in run() method
        # Check all edge references are valid
        for edge_id, edge in self.graph.edges.items():
            if edge.source_node not in self.graph.nodes:
                raise ValueError(f"Edge {edge_id} references missing source: {edge.source_node}")
            if edge.target_node not in self.graph.nodes:
                raise ValueError(f"Edge {edge_id} references missing target: {edge.target_node}")

        # Check all node edge lists contain valid edges
        for node_id, node in self.graph.nodes.items():
            for edge_id in node.input_edges:
                if edge_id not in self.graph.edges:
                    raise ValueError(
                        f"Node {node_id} input_edges references missing edge: {edge_id}"
                    )
            for edge_id in node.output_edges:
                if edge_id not in self.graph.edges:
                    raise ValueError(
                        f"Node {node_id} output_edges references missing edge: {edge_id}"
                    )

        logger.info("Graph validation passed")

    def _save_results(
        self,
        filtered_graph: NeuralNetworkGraph,
        remove_nodes: Set[str],
        reconnections: List[Dict],
        new_edges: List[TensorEdge],
    ):
        """Save filtering results and visualization."""
        stage_path = self.workspace_manager.get_stage_path(self.workspace_name, self.stage_name)

        # 1. Save filtered graph JSON
        graph_path = stage_path / "graph.json"
        with open(graph_path, "w") as f:
            f.write(filtered_graph.model_dump_json(indent=2))
        logger.info(f"Saved filtered graph to {graph_path}")

        # 2. Generate visualization
        viz_path = stage_path / "graph.pdf"
        visualizer = GraphVisualizer()
        visualizer.visualize(filtered_graph, str(viz_path.with_suffix("")), format="pdf")
        logger.info(f"Saved visualization to {viz_path}")

        # 3. Create stage_result.json
        # Note: removed_by_type tracking removed (nodes already deleted)
        # Just count total removed nodes

        stage_result = {
            "stage": "filter_graph",
            "status": "success",
            "filtering_summary": {
                "nodes_removed": len(remove_nodes),
                "reconnections_created": len(reconnections),
                "bypass_edges_created": len(new_edges),
            },
            "files": {
                "graph": str(graph_path.name),
                "visualization": str(viz_path.name),
                "config": "config.json",
            },
        }

        result_path = stage_path / "stage_result.json"
        ConfigManager.save_config_compact(result_path, stage_result)
        logger.info(f"Saved stage result to {result_path}")

    def _identify_orphaned_weights(self) -> Set[str]:
        """
        Identify weight nodes that have no consumers.

        Returns weight_read nodes whose output edges no longer exist
        or point to removed nodes.
        """
        assert self.graph is not None  # Set in run() method
        orphaned = set()

        for node_id, node in self.graph.nodes.items():
            # Check if it's a weight node
            if node.operation_type.lower() != "weight_read":
                continue

            # Check if it has any valid output edges
            has_valid_output = False
            for edge_id in node.output_edges:
                if edge_id in self.graph.edges:
                    has_valid_output = True
                    break

            # If no valid outputs, it's orphaned
            if not has_valid_output:
                orphaned.add(node_id)

        return orphaned

    def _generate_stage3_config(self, filtered_graph: NeuralNetworkGraph):
        """Generate configuration for Stage 3 (Layer Grouping)."""
        from .components.stage3_config_generator import Stage3ConfigGenerator

        generator = Stage3ConfigGenerator(self.workspace_manager, self.workspace_name)
        config_path = generator.generate(filtered_graph)

        logger.info(f"Stage 3 config saved to {config_path}")
        logger.info(
            f"Filterable: {len([n for n in filtered_graph.nodes.values() if n.resource_type.lower() == 'core'])} nodes, "
            f"Non-filterable: {len([n for n in filtered_graph.nodes.values() if n.resource_type.lower() == 'dram'])} nodes"
        )

    # ==========================================
    # Partition Constraints Generation
    # ==========================================

    def _add_partition_constraints(self, graph: NeuralNetworkGraph) -> None:
        """
        Add partition constraints to nodes based on transform chains.

        Analyzes transform chains in input edges to determine partitioning constraints:
        - Split reshape: Right dimension gets "no_split" constraint
        - Merge reshape: Merged dimension gets "aligned:N" constraint

        Args:
            graph: Graph to analyze and add constraints to
        """
        constraint_count = 0

        for node in graph.nodes.values():
            # Skip nodes without einsum (e.g., DRAM nodes)
            if not node.einsum_equation:
                continue

            constraints = self._analyze_node_transforms(node, graph)

            if constraints:
                # Preserve existing constraints (e.g., batch dimension from Stage 1)
                if node.partition_constraints is None:
                    node.partition_constraints = {}

                # Merge new constraints with existing ones
                node.partition_constraints.update(constraints)
                constraint_count += 1
                logger.debug(f"Node '{node.node_id}': constraints = {node.partition_constraints}")

        logger.info(f"Added constraints to {constraint_count} nodes")

    def _analyze_node_transforms(
        self, node: OperationNode, graph: NeuralNetworkGraph
    ) -> Dict[str, str]:
        """
        Analyze transform chains in both input and output edges.

        Args:
            node: Node to analyze
            graph: Graph containing edges

        Returns:
            Dictionary of dimension constraints (e.g., {"k": "no_split", "i": "aligned:64"})
        """
        constraints = {}

        # Extract operand labels from einsum equation
        operand_labels_list = self._extract_operand_labels(node.einsum_equation)
        output_labels = self._extract_output_labels(node.einsum_equation)

        # Check input edges for SPLIT operations only
        # When an input edge has a SPLIT reshape (3D -> 4D), the consumer needs to know
        # about the new dimension structure for partitioning purposes.
        #
        # Example: q_proj -> [reshape: [1,512,512] -> [1,512,8,64]] -> matmul
        #   - Producer (q_proj) gets "o": "no_split" (can't partition before reshape)
        #   - Consumer (matmul) can partition the NEW 'h' dimension (num_heads=8)
        #   - matmul needs "h": "no_split" to prevent breaking attention heads
        for edge_id in node.input_edges:
            if edge_id not in graph.edges:
                continue

            edge = graph.edges[edge_id]
            if not edge.transform_chain or "ops" not in edge.transform_chain:
                continue

            # Analyze ONLY for split operations (not merge)
            # Get input operand index
            input_idx = node.input_edges.index(edge_id)
            if input_idx >= len(operand_labels_list):
                continue

            operand_labels = operand_labels_list[input_idx]

            # Check for split reshapes in transform chain
            edge_constraints = self._analyze_input_edge_splits(edge.transform_chain, operand_labels)
            constraints.update(edge_constraints)

        # Check output edges
        for _edge_id, edge in graph.edges.items():
            if edge.source_node != node.node_id:
                continue

            if not edge.transform_chain or "ops" not in edge.transform_chain:
                continue

            # Output edge uses output labels from einsum
            edge_constraints = self._analyze_transform_chain(edge.transform_chain, output_labels)
            constraints.update(edge_constraints)

        return constraints

    def _extract_operand_labels(self, einsum_equation: Optional[str]) -> List[str]:
        """
        Extract operand dimension labels from einsum equation.

        Args:
            einsum_equation: Einsum equation (e.g., "abik,abkj->abij")

        Returns:
            List of operand label strings (e.g., ["abik", "abkj"])
        """
        if not einsum_equation:
            return []
        # Split on '->' to get input part
        input_part = einsum_equation.split("->")[0]
        # Split on ',' to get individual operands
        return input_part.split(",")

    def _extract_output_labels(self, einsum_equation: Optional[str]) -> str:
        """
        Extract output dimension labels from einsum equation.

        Args:
            einsum_equation: Einsum equation (e.g., "abik,abkj->abij")

        Returns:
            Output label string (e.g., "abij")
        """
        if not einsum_equation:
            return ""
        # Split on '->' to get output part
        parts = einsum_equation.split("->")
        if len(parts) != 2:
            return ""
        return parts[1]

    def _analyze_input_edge_splits(
        self, transform_chain: Dict[str, Any], operand_labels: str
    ) -> Dict[str, str]:
        """
        Analyze input edge transform chain for SPLIT and MERGE operations.

        When a dimension is split (e.g., 512 -> 8x64), the consumer sees
        the NEW dimensions and needs constraints for partitioning.

        When dimensions are merged (e.g., 8x64 -> 512), the consumer sees
        the MERGED dimension and needs alignment constraints.

        Args:
            transform_chain: Transform chain from input edge
            operand_labels: Consumer's dimension labels AFTER transform

        Returns:
            Dictionary of constraints for new split/merged dimensions

        Example (SPLIT):
            Transform: [1,512,512] -> reshape -> [1,512,8,64] -> transpose -> [1,8,512,64]
            Consumer einsum: bhsd (final shape [1,8,512,64])
            Result: {"d": "no_split"}  # RIGHT part (head_dim=64)

        Example (MERGE):
            Transform: [1,8,512,64] -> transpose -> [1,512,8,64] -> reshape -> [1,512,512]
            Consumer einsum: bsi (final shape [1,512,512])
            Result: {"i": "aligned:64"}  # Merged dimension needs alignment
        """
        constraints: dict[str, str] = {}
        ops = transform_chain.get("ops", [])
        shapes = transform_chain.get("shapes", [])

        if not ops or not shapes:
            return constraints

        final_shape = shapes[-1]
        if len(operand_labels) != len(final_shape):
            return constraints

        # Process each reshape operation
        for i, op in enumerate(ops):
            if op.get("op") != "reshape":
                continue

            before_shape = shapes[i]
            after_shape = shapes[i + 1] if i + 1 < len(shapes) else None
            if not after_shape:
                continue

            # SPLIT: dimension increased
            if len(after_shape) > len(before_shape):
                split_info = self._detect_split(before_shape, after_shape)
                if not split_info:
                    continue

                split_pos, right_size = split_info

                # Find consumer dimension with size = right_size (RIGHT part of split)
                for dim_idx, size in enumerate(final_shape):
                    if size == right_size:
                        dim_label = operand_labels[dim_idx]
                        constraints[dim_label] = "no_split"
                        logger.debug(
                            f"Input split constraint: dimension '{dim_label}' (size {right_size}, RIGHT part) = no_split"
                        )
                        break

            # MERGE: dimension decreased
            elif len(after_shape) < len(before_shape):
                merge_info = self._detect_merge(before_shape, after_shape)
                if not merge_info:
                    continue

                merge_pos, alignment = merge_info

                # The merge_pos indicates the position in after_shape where merge occurred
                # We need to track this position through subsequent transforms to find
                # the final position in the consumer's einsum

                # Track the merged dimension position through remaining operations
                tracked_pos = merge_pos

                # Apply subsequent operations to track dimension position
                for j in range(i + 1, len(ops)):
                    next_op = ops[j]
                    if next_op.get("op") == "transpose":
                        # Transpose changes dimension order
                        # permutation[i] tells us: result[i] comes from input[permutation[i]]
                        # We need inverse: if input[tracked_pos], where does it go?
                        perm = next_op.get("permutation", [])
                        if perm:
                            # Find where tracked_pos appears in permutation
                            with contextlib.suppress(ValueError):
                                # tracked_pos not in permutation (shouldn't happen)
                                tracked_pos = perm.index(tracked_pos)

                # Now tracked_pos is the final position in consumer's einsum
                if tracked_pos < len(operand_labels):
                    dim_label = operand_labels[tracked_pos]
                    constraints[dim_label] = f"aligned:{alignment}"
                    logger.debug(
                        f"Input merge constraint: dimension '{dim_label}' at position {tracked_pos} "
                        f"(merged size {after_shape[merge_pos]}) = aligned:{alignment}"
                    )

        return constraints

    def _analyze_transform_chain(
        self, transform_chain: Dict[str, Any], operand_labels: str
    ) -> Dict[str, str]:
        """
        Analyze output edge transform chain to extract partition constraints.

        Args:
            transform_chain: Transform chain from edge
            operand_labels: Dimension labels for this operand (e.g., "abik")

        Returns:
            Dictionary of constraints (e.g., {"k": "no_split", "i": "aligned:64"})
        """
        constraints: dict[str, str] = {}
        ops = transform_chain.get("ops", [])
        shapes = transform_chain.get("shapes", [])

        if not ops or not shapes:
            return constraints

        # Track how einsum dimension labels flow through the transform chain
        axis_label_states = self._compute_axis_label_states(operand_labels, ops, shapes)

        # Process each reshape operation
        for i, op in enumerate(ops):
            # Explicitly check for expected field
            op_type = op.get("op")
            if op_type is None:
                raise ValueError(
                    f"Transform operation missing 'op' field at index {i}. "
                    f"Found: {op}. Expected format: {{'op': 'reshape', ...}}"
                )
            if op_type != "reshape":
                continue

            # Get before/after shapes
            before_shape = shapes[i]
            after_shape = shapes[i + 1] if i + 1 < len(shapes) else None

            if not after_shape:
                continue

            # Detect split or merge
            if len(after_shape) > len(before_shape):
                # SPLIT: dimension increased (e.g., [1,512,512] → [1,512,8,64])
                # The original dimension can be partitioned in multiples of right_size
                # Example: 512 → 8×64
                #   - With aligned:64, can partition: 1-way (512), 2-way (256), 4-way (128), 8-way (64)
                #   - 8-way partition: each PE gets [1,512,64]
                #   - Reshape on each PE: [1,512,64] → [1,512,1,64] (one complete head)
                #   - Each PE processes one attention head independently!
                split_info = self._detect_split(before_shape, after_shape)
                if split_info:
                    split_pos, right_size = split_info
                    dim_label = self._resolve_axis_label(
                        axis_label_states,
                        operand_labels,
                        current_index=i,  # Use index BEFORE reshape (i, not i+1)
                        preferred_index=split_pos,
                        fallback_indices=[split_pos],
                    )
                    if dim_label:
                        # Aligned constraint allows partitioning while preserving structure
                        constraints[dim_label] = f"aligned:{right_size}"
                        logger.debug(
                            f"Split constraint: dimension at position {split_pos} (size {before_shape[split_pos]}) "
                            f"→ '{dim_label}' = aligned:{right_size} (allows {before_shape[split_pos] // right_size}-way partition)"
                        )

            elif len(after_shape) < len(before_shape):
                # MERGE: dimension decreased
                # Skip merge analysis in output edges - it's handled by consumer's input edge
                # Reason: Transpose operations make dimension matching unreliable from producer side
                # The consumer (via input edge analysis) will correctly identify the merged dimension
                logger.debug(
                    f"Skipping output edge merge analysis at position {i} "
                    f"(consumer's input edge will handle this correctly)"
                )
                continue

        return constraints

    def _detect_split(self, before: List[int], after: List[int]) -> Optional[tuple[int, int]]:
        """
        Detect split position and right dimension size.

        Args:
            before: Shape before reshape (e.g., [64, 768, 512])
            after: Shape after reshape (e.g., [64, 768, 8, 64])

        Returns:
            Tuple of (split_position, right_size) or None
        """
        # Find where dimension count changed
        for i in range(min(len(before), len(after))):
            if before[i] != after[i]:
                # Found split position
                # Right dimension is the next one after split position
                if i + 1 < len(after):
                    return (i, after[i + 1])
                break
        return None

    def _detect_merge(self, before: List[int], after: List[int]) -> Optional[tuple[int, int]]:
        """
        Detect merge position and alignment size.

        Args:
            before: Shape before reshape (e.g., [64, 768, 8, 64])
            after: Shape after reshape (e.g., [64, 768, 512])

        Returns:
            Tuple of (merged_position, alignment) or None
        """
        # Find where dimension count changed
        for i in range(min(len(before), len(after))):
            if before[i] != after[i]:
                # Found merge position
                # Alignment is the rightmost merged dimension
                if i + 1 < len(before):
                    alignment = before[i + 1]  # Right dimension being merged
                    return (i, alignment)
                break
        return None

    def _compute_axis_label_states(
        self, operand_labels: str, ops: List[Dict[str, Any]], shapes: List[List[int]]
    ) -> List[Optional[List[Tuple[str, ...]]]]:
        """
        Track how einsum dimension labels map through a transform chain.

        Returns a list of label assignments (as tuples) for each recorded shape.
        """
        if not shapes or not operand_labels:
            return []

        final_rank = len(shapes[-1])
        if len(operand_labels) != final_rank:
            logger.debug(
                "Operand label count (%d) does not match final rank (%d); "
                "skipping advanced axis tracking.",
                len(operand_labels),
                final_rank,
            )
            return []

        axis_states: List[Optional[List[Tuple[str, ...]]]] = [None] * len(shapes)
        current_labels: List[Tuple[str, ...]] = [(label,) for label in operand_labels]
        axis_states[-1] = current_labels.copy()

        for idx in reversed(range(len(ops))):
            op = ops[idx]
            before_shape = shapes[idx]
            after_shape = shapes[idx + 1]
            op_type = op.get("op")

            if op_type == "transpose":
                permutation = op.get("permutation")
                if not permutation or len(permutation) != len(current_labels):
                    logger.debug("Skipping transpose with invalid permutation metadata.")
                else:
                    inverse_perm = [permutation.index(i) for i in range(len(permutation))]
                    current_labels = [
                        current_labels[inverse_perm[i]] for i in range(len(inverse_perm))
                    ]

            elif op_type == "reshape":
                if len(after_shape) > len(before_shape):
                    split_info = self._detect_split(before_shape, after_shape)
                    if split_info:
                        split_pos, _ = split_info
                        if split_pos + 1 < len(current_labels):
                            merged = current_labels[split_pos] + current_labels[split_pos + 1]
                            current_labels = (
                                current_labels[:split_pos]
                                + [merged]
                                + current_labels[split_pos + 2 :]
                            )
                elif len(after_shape) < len(before_shape):
                    merge_info = self._detect_merge(before_shape, after_shape)
                    if merge_info:
                        merge_pos, _ = merge_info
                        if merge_pos < len(current_labels):
                            label = current_labels[merge_pos]
                            current_labels = (
                                current_labels[:merge_pos]
                                + [label, label]
                                + current_labels[merge_pos + 1 :]
                            )

            axis_states[idx] = current_labels.copy()

        return axis_states

    def _resolve_axis_label(
        self,
        axis_states: List[Optional[List[Tuple[str, ...]]]],
        operand_labels: str,
        current_index: int,
        preferred_index: int,
        fallback_indices: List[int],
    ) -> Optional[str]:
        """
        Resolve a single-character dimension label for a given transform step/index.
        """
        if axis_states and 0 <= current_index < len(axis_states):
            labels = axis_states[current_index]
            if labels and 0 <= preferred_index < len(labels):
                resolved = self._extract_single_label(labels[preferred_index])
                if resolved:
                    return resolved

        for idx in fallback_indices:
            if 0 <= idx < len(operand_labels):
                candidate = operand_labels[idx]
                if len(candidate) == 1:
                    return candidate
        return None

    @staticmethod
    def _extract_single_label(label_entry: Tuple[str, ...]) -> Optional[str]:
        """Return the single label from a tuple/list entry if it is unambiguous."""
        if not label_entry:
            return None
        if len(label_entry) == 1 and len(label_entry[0]) == 1:
            return label_entry[0]
        return None
