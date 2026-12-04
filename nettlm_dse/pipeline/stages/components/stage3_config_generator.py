"""
Stage 3 Config Generator - Generate layer grouping configuration.

Analyzes the filtered graph and creates a configuration file for Stage 3 (Layer Grouping).
Users can manually edit this config to control how operations are grouped into subgraphs.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.domain.graph import NeuralNetworkGraph
from nettlm_dse.infrastructure.workspace import WorkspaceManager


logger = logging.getLogger(__name__)


class Stage3ConfigGenerator:
    """Generate configuration for Stage 3 (Layer Grouping)."""

    def __init__(self, workspace_manager: WorkspaceManager, workspace_name: str):
        """
        Initialize Stage 3 config generator.

        Args:
            workspace_manager: WorkspaceManager instance
            workspace_name: Name of the workspace
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name

    def generate(self, filtered_graph: NeuralNetworkGraph) -> Path:
        """
        Generate Stage 3 configuration from filtered graph.

        Args:
            filtered_graph: Graph from Stage 2

        Returns:
            Path to generated config file
        """
        logger.info("Generating Stage 3 layer grouping configuration")

        # Get all compute operation nodes (exclude DRAM)
        available_nodes = self._get_available_nodes(filtered_graph)
        logger.info(f"Available compute nodes: {len(available_nodes)}")

        # Analyze graph structure and suggest groupings
        suggested_groups = self._suggest_groups(filtered_graph, available_nodes)
        logger.info(f"Suggested groups: {len(suggested_groups)}")

        # Create config
        config = {
            "source_filter": "config.json",
            "available_nodes": sorted(available_nodes),
            "groups": suggested_groups,
        }

        # Save config
        config_path = self._save_config(config)
        logger.info(f"Stage 3 config saved to {config_path}")

        return config_path

    def _get_available_nodes(self, graph: NeuralNetworkGraph) -> List[str]:
        """
        Get list of available compute nodes (exclude DRAM operations).

        Args:
            graph: Filtered graph from Stage 2

        Returns:
            List of node IDs available for grouping
        """
        available = []

        for node_id, node in graph.nodes.items():
            # Only include compute nodes (PE resource type)
            if node.resource_type.lower() == "core":
                available.append(node_id)

        return available

    def _get_default_num_groups(self) -> int:
        """
        Get default number of groups.

        Users can manually edit the generated config.json to change the number
        of groups if needed. The code supports any number of groups.

        Returns:
            Default number of groups (3)
        """
        return 3

    def _suggest_groups(
        self, graph: NeuralNetworkGraph, available_nodes: List[str]
    ) -> Dict[str, Dict[str, List[str]]]:
        """
        Suggest initial grouping based on graph levels (depth-based).

        Strategy:
        1. Compute level (depth) for each node using BFS
        2. Group nodes by level to keep adjacent nodes together
        3. Use default of 3 groups (users can manually change in config)
        4. Distribute consecutive levels across groups
           - Start from smallest level
           - Fill each group with consecutive levels
           - Move to next group when current group reaches target size

        Args:
            graph: Filtered graph
            available_nodes: List of available node IDs

        Returns:
            Dictionary of suggested groups with consecutive level distribution
        """
        groups = {}
        nodes_set = set(available_nodes)

        # Compute levels for all nodes
        node_levels = self._compute_node_levels(graph, nodes_set)

        # Group nodes by level
        levels: dict[int, list[str]] = {}
        for node_id, level in node_levels.items():
            if level not in levels:
                levels[level] = []
            levels[level].append(node_id)

        # Sort nodes within each level for determinism
        for level in levels:
            levels[level].sort()

        # Use default number of groups (users can edit config.json to change)
        num_groups = self._get_default_num_groups()
        sorted_levels = sorted(levels.keys())
        total_nodes = len(available_nodes)
        target_size = total_nodes // num_groups  # Target nodes per group

        groups_nodes: list[list[str]] = [[] for _ in range(num_groups)]
        current_group = 0

        for level in sorted_levels:
            level_nodes = levels[level]
            groups_nodes[current_group].extend(level_nodes)

            # Move to next group when current group has enough nodes
            # (but stay if it's the last group)
            if len(groups_nodes[current_group]) >= target_size and current_group < num_groups - 1:
                current_group += 1

        # Create layer group config
        for i in range(num_groups):
            if groups_nodes[i]:
                groups[f"layer_group_{i}"] = {"nodes": groups_nodes[i]}

        return groups

    def _compute_node_levels(self, graph: NeuralNetworkGraph, nodes_set: set) -> Dict[str, int]:
        """
        Compute level (depth) for each node using BFS.

        Strategy:
        1. Include ALL nodes (compute, DRAM, weight) in level calculation
        2. Weight nodes get level = connected_compute_node_level - 1
        3. DRAM nodes participate in normal BFS traversal

        Level -1: Weight nodes (one level before their compute nodes)
        Level 0: Activation input nodes (activation_read with no predecessors)
        Level 1+: Nodes that depend on previous levels

        Args:
            graph: Graph to analyze
            nodes_set: Set of compute nodes to group (PE only)

        Returns:
            Dictionary mapping node_id to level (for compute nodes only)
        """
        # Build full graph structure (all nodes)
        all_nodes = set(graph.nodes.keys())
        adj: dict[str, list[str]] = {node_id: [] for node_id in all_nodes}
        in_degree = dict.fromkeys(all_nodes, 0)

        for edge in graph.edges.values():
            source = edge.source_node
            target = edge.target_node
            if source in all_nodes and target in all_nodes:
                adj[source].append(target)
                in_degree[target] += 1

        # BFS to compute levels
        node_levels = {}
        queue = []

        # Start with nodes that have no predecessors (activation_read, weight_read)
        for node_id in all_nodes:
            if in_degree[node_id] == 0:
                node = graph.nodes[node_id]
                # Weight nodes start at level -1, activation inputs at level 0
                if node.operation_type in ["weight_read", "parameter_read"]:
                    node_levels[node_id] = -1
                else:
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

        # Handle any remaining nodes (in case of cycles)
        for node_id in all_nodes:
            if node_id not in node_levels:
                node_levels[node_id] = 999

        # Return only compute node levels
        compute_levels = {
            node_id: level for node_id, level in node_levels.items() if node_id in nodes_set
        }

        return compute_levels

    def _topological_sort(self, graph: NeuralNetworkGraph, nodes_set: set) -> List[str]:
        """
        Topological sort of nodes to respect execution order.

        Args:
            graph: Graph to sort
            nodes_set: Set of nodes to include in sort

        Returns:
            List of node IDs in topological order
        """
        # Build adjacency list for nodes in nodes_set
        adj: dict[str, list[str]] = {node_id: [] for node_id in nodes_set}
        in_degree = dict.fromkeys(nodes_set, 0)

        for _edge_id, edge in graph.edges.items():
            source = edge.source_node
            target = edge.target_node

            # Only consider edges between nodes in our set
            if source in nodes_set and target in nodes_set:
                adj[source].append(target)
                in_degree[target] += 1

        # Kahn's algorithm for topological sort
        queue = [node_id for node_id in nodes_set if in_degree[node_id] == 0]
        sorted_nodes = []

        while queue:
            # Sort queue for deterministic ordering
            queue.sort()
            node_id = queue.pop(0)
            sorted_nodes.append(node_id)

            for neighbor in adj[node_id]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # If not all nodes processed, there's a cycle
        # Just append remaining nodes in sorted order
        if len(sorted_nodes) < len(nodes_set):
            remaining = sorted(nodes_set - set(sorted_nodes))
            sorted_nodes.extend(remaining)

        return sorted_nodes

    def _save_config(self, config: Dict[str, Any]) -> Path:
        """
        Save Stage 3 configuration.

        Args:
            config: Configuration dictionary

        Returns:
            Path to saved config file
        """
        stage_path = self.workspace_manager.get_stage_path(self.workspace_name, "layer_grouping")
        config_path = stage_path / "config.json"

        ConfigManager.save_config_compact(config_path, config)
        return config_path
