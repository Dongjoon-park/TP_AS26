"""Tensor Node Builder - Helper class for Stage 4 tensor node generation."""

import logging
from typing import Dict, List, Optional, Tuple


logger = logging.getLogger(__name__)


class TensorNodeBuilder:
    """
    Helper class for building tensor nodes in Stage 4 config.

    Responsibilities:
    - Collect DRAM nodes from graph
    - Classify local vs inter-group tensors
    - Create inter-group references
    - Allocate DRAMs to local tensors
    - Generate partition dimensions
    """

    def __init__(
        self,
        group_id: int,
        graph: Dict,
        num_drams: int,
        num_cores: int,
        tensor_ownership: Dict,
        edge_getter,
        dram_allocator,
        partition_generator,
        component_mapping: Optional[List[Dict]] = None,
        id_converter=None,
    ):
        """
        Initialize tensor node builder.

        Args:
            group_id: Group ID
            graph: Graph dictionary
            num_drams: Number of DRAMs
            num_cores: Number of Cores (for DRAM ID offset)
            tensor_ownership: Tensor ownership dictionary
            edge_getter: Function to get edge safely
            dram_allocator: Function to allocate DRAMs
            partition_generator: Function to generate partitions
            component_mapping: Logical to physical ID mapping (optional)
            id_converter: Function to convert logical to physical IDs (optional)
        """
        self.group_id = group_id
        self.graph = graph
        self.num_drams = num_drams
        self.num_cores = num_cores
        self.tensor_ownership = tensor_ownership
        self.edge_getter = edge_getter
        self.dram_allocator = dram_allocator
        self.partition_generator = partition_generator
        self.component_mapping = component_mapping
        self.id_converter = id_converter

    def build_tensor_nodes(self) -> Dict:
        """
        Build tensor nodes for group.

        Returns:
            Dictionary of tensor node configs
        """
        # Step 1: Collect DRAM nodes
        dram_nodes = self._collect_dram_nodes()

        # Step 2: Classify local vs inter-group
        local_node_ids, inter_group_refs = self._classify_tensors(dram_nodes)

        # Step 3: Create inter-group references
        tensor_nodes = self._create_inter_group_refs(inter_group_refs)

        # Step 4: Allocate DRAMs to local tensors
        node_to_tensor = self._build_node_to_tensor_map(local_node_ids, dram_nodes)
        dram_allocation = self._allocate_local_drams(node_to_tensor)

        # Step 5: Generate partition for local tensors
        self._generate_local_partitions(
            tensor_nodes, local_node_ids, node_to_tensor, dram_nodes, dram_allocation
        )

        logger.info(
            f"Group {self.group_id}: Created {len(local_node_ids)} local + "
            f"{len(inter_group_refs)} inter-group tensor partitions (node-based)"
        )

        return tensor_nodes

    def _collect_dram_nodes(self) -> Dict:
        """
        Collect DRAM nodes from graph.

        Returns:
            Dictionary of DRAM nodes (node_id -> node)
        """
        dram_nodes = {
            node_id: node
            for node_id, node in self.graph["nodes"].items()
            if node["resource_type"] == "dram"
        }
        return dram_nodes

    def _classify_tensors(self, dram_nodes: Dict) -> Tuple[List[str], Dict[str, Tuple[int, str, str]]]:
        """
        Classify tensors as local or inter-group.

        Args:
            dram_nodes: Dictionary of DRAM nodes

        Returns:
            Tuple of (local_node_ids, inter_group_refs)
            inter_group_refs: Dict[tensor_ref -> (producer_group, producer_node, node_id)]
        """
        local_node_ids = []
        inter_group_refs = {}

        for node_id, node in dram_nodes.items():
            # Get tensor reference
            tensor_ref = self._get_tensor_ref(node)
            if not tensor_ref:
                continue

            # Get tensor info
            tensor_info = self.graph["tensor_registry"]["tensors"][tensor_ref]

            # Weight → always local
            if tensor_info["is_weight"]:
                local_node_ids.append(node_id)
                continue

            # Check ownership
            ownership_result = self._check_ownership(tensor_ref, node_id)

            if ownership_result is None:
                # Local tensor
                local_node_ids.append(node_id)
            else:
                # Inter-group reference - store node_id as well
                producer_group, producer_node = ownership_result
                inter_group_refs[tensor_ref] = (producer_group, producer_node, node_id)

        return local_node_ids, inter_group_refs

    def _get_tensor_ref(self, node: Dict) -> str:
        """
        Get tensor reference from DRAM node.

        Args:
            node: DRAM node

        Returns:
            Tensor reference or empty string
        """
        # Get edge ID
        if node["operation_type"] == "activation_write":
            edge_id = node["input_edges"][0] if node["input_edges"] else None
        else:
            edge_id = node["output_edges"][0] if node["output_edges"] else None

        if not edge_id:
            return ""

        # Get edge
        edge = self.edge_getter(self.graph, edge_id, node)
        if not edge:
            return ""

        return edge["tensor_ref"]

    def _check_ownership(self, tensor_ref: str, node_id: str) -> Optional[Tuple[int, str]]:
        """
        Check tensor ownership.

        Args:
            tensor_ref: Tensor reference
            node_id: Node ID

        Returns:
            (producer_group, producer_node) if inter-group, None if local
        """
        # No ownership → local input
        if tensor_ref not in self.tensor_ownership:
            logger.debug(
                f"Tensor '{tensor_ref}' (node '{node_id}') has no ownership - treating as local input"
            )
            return None

        ownership = self.tensor_ownership[tensor_ref]
        producer_group = ownership.get("producer_group")

        # Inter-group?
        if producer_group is not None and producer_group != self.group_id:
            producer_node = ownership.get("producer_node")
            logger.debug(
                f"Tensor '{tensor_ref}' produced by group {producer_group}, node {producer_node}"
            )
            return (producer_group, producer_node)

        # Local
        return None

    def _create_inter_group_refs(self, inter_group_refs: Dict[str, Tuple[int, str, str]]) -> Dict:
        """
        Create inter-group reference entries.

        Args:
            inter_group_refs: Dictionary of inter-group references
                             Dict[tensor_ref -> (producer_group, producer_node, node_id)]

        Returns:
            Dictionary of tensor node configs (keyed by node_id)
        """
        tensor_nodes = {}

        for tensor_ref, (producer_group, _producer_node, node_id) in inter_group_refs.items():
            # Use node_id as key (not tensor_ref) to match C++ simulator expectations
            tensor_nodes[node_id] = {
                "is_reference": True,
                "source_group": producer_group,
            }

        return tensor_nodes

    def _build_node_to_tensor_map(
        self, local_node_ids: List[str], dram_nodes: Dict
    ) -> Dict[str, str]:
        """
        Build mapping from node_id to tensor_ref.

        Args:
            local_node_ids: List of local node IDs
            dram_nodes: Dictionary of DRAM nodes

        Returns:
            Dictionary mapping node_id -> tensor_ref
        """
        node_to_tensor = {}

        for node_id in local_node_ids:
            node = dram_nodes[node_id]
            tensor_ref = self._get_tensor_ref(node)

            if tensor_ref:
                node_to_tensor[node_id] = tensor_ref

        return node_to_tensor

    def _allocate_local_drams(self, node_to_tensor: Dict[str, str]) -> Dict:
        """
        Allocate DRAMs to local tensors.

        Args:
            node_to_tensor: Mapping from node_id to tensor_ref

        Returns:
            DRAM allocation dictionary
        """
        dram_start_id = self.num_cores
        local_tensor_refs = list(node_to_tensor.values())

        dram_allocation = self.dram_allocator(
            local_tensor_refs, self.num_drams, dram_start_id, self.graph
        )

        return dram_allocation

    def _generate_local_partitions(
        self,
        tensor_nodes: Dict,
        local_node_ids: List[str],
        node_to_tensor: Dict[str, str],
        dram_nodes: Dict,
        dram_allocation: Dict,
    ) -> None:
        """
        Generate partition dimensions for local tensors with physical IDs.

        Args:
            tensor_nodes: Dictionary to populate (modified in-place)
            local_node_ids: List of local node IDs
            node_to_tensor: Mapping from node_id to tensor_ref
            dram_nodes: Dictionary of DRAM nodes
            dram_allocation: DRAM allocation dictionary
        """
        for node_id in local_node_ids:
            if node_id not in node_to_tensor:
                continue

            tensor_ref = node_to_tensor[node_id]
            dram_node = dram_nodes[node_id]

            # Generate random partition
            logical_ids = dram_allocation[tensor_ref]["logical_ids"]
            num_allocated_drams = len(logical_ids)
            partition_dims = self.partition_generator(dram_node, num_allocated_drams, self.graph)

            # Convert to physical IDs if converter provided
            if self.id_converter and self.component_mapping:
                router_ids = self.id_converter(logical_ids, self.component_mapping)
                # Create tensor node entry with physical IDs
                tensor_nodes[node_id] = {
                    "router_ids": router_ids,
                    "partition_dims": partition_dims,
                }
            else:
                # Fallback to logical IDs (for backward compatibility)
                tensor_nodes[node_id] = {
                    #"logical_ids": logical_ids,
                    "partition_dims": partition_dims,
                }
