"""
Schedule generator for Stage 5 TLM simulation.

Generates schedule.json files from Stage 4 partition mappings.
"""

import logging
from typing import Any, Dict, List, Union

import orjson

from .tile_utils import (
    TileRegion,
    compute_required_region,
    compute_tile_bytes,
    compute_tile_for_partition,
    decompose_into_non_overlapping_subregions,
    validate_coverage,
)


logger = logging.getLogger(__name__)


class ScheduleGenerator:
    """
    Generate TLM simulator schedule files from Stage 4 partition mappings.

    Single-pass scheduling with multicast optimization.
    """

    def __init__(self, workspace_manager, workspace_name: str):
        """
        Initialize schedule generator.

        Args:
            workspace_manager: Workspace manager instance
            workspace_name: Name of the workspace
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name

    def generate_schedule(self, group_id: str) -> Dict[str, Any]:
        """
        Generate complete schedule for a group.

        Args:
            group_id: Group ID (e.g., "layer_group_0")

        Returns:
            Complete schedule dictionary
        """
        logger.info(f"Generating schedule for {group_id}...")

        # Load inputs
        stage4_config = self._load_stage4_config()
        group_graph = self._load_group_graph(group_id)

        # Generate schedule sections
        schedule = {
            "subgraph_id": int(group_id.split("_")[1]),
            "pipeline_config": self._generate_pipeline_config(group_graph),
            "hardware_config": stage4_config["hardware"],
            "component_mapping": stage4_config["component_mapping"],
            "passes": self._generate_passes(group_id, group_graph, stage4_config),
            "core_allocations": self._generate_core_allocations(
                group_id, group_graph, stage4_config
            ),
            "tensor_allocations": self._generate_tensor_allocations(
                group_id, group_graph, stage4_config
            ),
        }

        logger.info(f"✅ Schedule generated for {group_id}")
        return schedule

    def _normalize_partition_dims(self, partition_dims: Union[Dict, List]) -> List[int]:
        """
        Normalize partition_dims to list format.

        Handles both dict format ({"0": 1, "1": 3, "2": 8}) and list format ([1, 3, 8]).

        Args:
            partition_dims: Partition dimensions as dict or list

        Returns:
            List of partition dimensions
        """
        if isinstance(partition_dims, dict):
            # Dict format: {"0": 1, "1": 3, "2": 8} → [1, 3, 8]
            return [partition_dims[str(i)] for i in range(len(partition_dims))]
        return partition_dims

    def _load_stage4_config(self) -> Dict[str, Any]:
        """Load Stage 4 LP-SM.json."""
        config_path = (
            self.workspace_manager.get_workspace_path(self.workspace_name)
            / "stage_4_mapping"
            / "LP-SM.json"
        )

        if not config_path.exists():
            raise FileNotFoundError(f"Stage 4 partition placement not found: {config_path}")

        with open(config_path, "rb") as f:
            config = orjson.loads(f.read())

        # Convert groups list to dict format if needed
        if isinstance(config.get("groups"), list):
            groups_dict = {}
            for group in config["groups"]:
                group_id = group.get("group_id")
                group_key = f"layer_group_{group_id}" if isinstance(group_id, int) else group_id
                groups_dict[group_key] = group
            config["partitions"] = groups_dict
        elif "groups" in config:
            config["partitions"] = config["groups"]

        return config

    def _load_group_graph(self, group_id: str) -> Dict[str, Any]:
        """Load Stage 3 group graph."""
        graph_path = (
            self.workspace_manager.get_workspace_path(self.workspace_name)
            / "stage_3_layer_grouping"
            / f"{group_id}.json"
        )

        if not graph_path.exists():
            raise FileNotFoundError(f"Group graph not found: {graph_path}")

        with open(graph_path, "rb") as f:
            return orjson.loads(f.read())

    def _generate_pipeline_config(self, group_graph: Dict) -> Dict[str, int]:
        """
        Generate pipeline configuration.

        Returns:
            {
                "total_passes": 1,
                "total_batches": <batch_size>,
                "pipeline_depth": <max_level + 1>
            }
        """
        # Extract batch size from first tensor with 'b' dimension
        total_batches = self._extract_batch_size(group_graph)

        # Compute pipeline depth from node levels
        max_level = max(node.get("level", 0) for node in group_graph["nodes"].values())
        pipeline_depth = max_level + 1

        return {
            "total_passes": 1,  # Single-pass scheduling
            "total_batches": total_batches,
            "pipeline_depth": pipeline_depth,
        }

    def _extract_batch_size(self, group_graph: Dict) -> int:
        """
        Extract batch size from graph tensors.

        Tries multiple strategies:
        1. einsum_labels with 'b' dimension (if available)
        2. First dimension of any tensor (common convention for batch)
        3. Default to 1 if no valid batch size found
        """
        # Strategy 1: Try einsum_labels
        for _tensor_ref, tensor_info in group_graph["tensor_registry"]["tensors"].items():
            einsum_labels = tensor_info.get("einsum_labels", "")
            if "b" in einsum_labels:
                # Find 'b' dimension index
                b_idx = einsum_labels.index("b")
                shape = tensor_info["shape"]
                if b_idx < len(shape):
                    return shape[b_idx]

        # Strategy 2: Use first dimension of first tensor as batch size
        for tensor_ref, tensor_info in group_graph["tensor_registry"]["tensors"].items():
            shape = tensor_info.get("shape", [])
            if (
                shape and len(shape) >= 3
            ):  # Typical tensor has at least 3 dims (batch, seq/spatial, features)
                batch_size = shape[0]
                if batch_size > 0:
                    logger.debug(
                        f"Extracted batch_size={batch_size} from tensor {tensor_ref} shape {shape}"
                    )
                    return batch_size

        # Default if no valid batch dimension found
        logger.warning("No batch dimension found, using default batch size 1")
        return 1

    def _generate_passes(self, group_id: str, group_graph: Dict, stage4_config: Dict) -> List[Dict]:
        """
        Generate execution passes.

        Single-pass approach: All operations in pass 0.

        Returns:
            [
                {
                    "pass_id": 0,
                    "traffic": [...],
                    "compute_operations": [...]
                }
            ]
        """
        # Classify nodes
        classification = self._classify_nodes(group_graph, stage4_config, group_id)

        logger.info(
            f"Node classification: {len(classification['traffic_sources'])} traffic sources, "
            f"{len(classification['skip'])} skipped, "
            f"{len(classification.get('reference_tensors', []))} reference tensors"
        )

        # Generate traffic for all sources
        all_traffic = []
        for src_node_id in classification["traffic_sources"]:
            traffic_items = self._generate_traffic_for_node(
                src_node_id, group_id, group_graph, stage4_config
            )
            all_traffic.extend(traffic_items)

        logger.info(f"Generated {len(all_traffic)} traffic items from local sources")

        # Generate traffic for inter-group reference tensors (DRAM→PE)
        for tensor_id in classification.get("reference_tensors", []):
            inter_group_traffic = self._generate_inter_group_traffic(
                tensor_id, group_id, group_graph, stage4_config
            )
            all_traffic.extend(inter_group_traffic)

        logger.info(f"Generated {len(all_traffic)} total traffic items (including inter-group)")

        # Generate compute operations
        compute_ops = self._generate_compute_ops(group_id, group_graph, stage4_config)

        logger.info(f"Generated {len(compute_ops)} compute operations")

        # Validate compute operations (fail-fast)
        self._validate_compute_ops(compute_ops, group_id, group_graph, stage4_config)

        return [{"pass_id": 0, "traffic": all_traffic, "compute_operations": compute_ops}]

    def _classify_nodes(
        self, group_graph: Dict, stage4_config: Dict, group_id: str
    ) -> Dict[str, List[str]]:
        """
        Classify nodes for traffic generation.

        Args:
            group_graph: Group graph from Stage 3
            stage4_config: Stage 4 config with partition info
            group_id: Current group ID

        Returns:
            {
                "skip": [...],                # weight_read, parameter_read
                "traffic_sources": [...],     # activation_read, compute nodes (non-reference only)
                "reference_tensors": [...]    # inter-group tensors (need DRAM→PE traffic)
            }

        Note: activation_write nodes are NOT skipped - they receive traffic
              from compute nodes but don't generate traffic themselves.
        """
        skip = []
        traffic_sources = []
        reference_tensors = []  # Track inter-group tensors separately

        # Get partition info for this group
        group_partition = stage4_config["partitions"][group_id]

        for node_id, node in group_graph["nodes"].items():
            op_type = node["operation_type"]
            resource_type = node["resource_type"]

            # Skip weight nodes (pre-loaded in DRAM)
            if op_type in ["weight_read", "parameter_read"]:
                skip.append(node_id)
                continue

            # Track reference tensor nodes separately (need DRAM→PE traffic from source group)
            if node_id in group_partition.get("tensor_nodes", {}):
                tensor_info = group_partition["tensor_nodes"][node_id]
                if tensor_info.get("is_reference"):
                    reference_tensors.append(node_id)  # Track separately instead of skipping
                    continue

            # activation_write nodes: NOT in traffic_sources (they are destinations only)
            # But also NOT skipped - they can be in partition and need allocation
            if op_type == "activation_write":
                # Don't add to skip or traffic_sources
                continue

            # Traffic sources: activation_read + compute nodes
            if op_type == "activation_read" or resource_type == "core":
                traffic_sources.append(node_id)

        return {
            "skip": skip,
            "traffic_sources": traffic_sources,
            "reference_tensors": reference_tensors,
        }

    def _generate_inter_group_traffic(
        self, tensor_id: str, group_id: str, group_graph: Dict, stage4_config: Dict
    ) -> List[Dict]:
        """
        Generate DRAM→PE traffic for inter-group reference tensors.

        Args:
            tensor_id: Reference tensor ID (e.g., "q_proj_output")
            group_id: Current group ID (consumer group)
            group_graph: Group graph from Stage 3
            stage4_config: Stage 4 config with partition info

        Returns:
            List of traffic items for DRAM→PE transfers
        """
        group_partition = stage4_config["partitions"][group_id]
        tensor_info = group_partition["tensor_nodes"][tensor_id]
        source_group_id = f"layer_group_{tensor_info['source_group']}"

        # Get tensor shape
        if tensor_id not in group_graph["tensor_registry"]["tensors"]:
            logger.warning(f"Reference tensor {tensor_id} not in tensor registry, skipping")
            return []

        tensor_shape = group_graph["tensor_registry"]["tensors"][tensor_id]["shape"]
        tensor_dtype = group_graph["tensor_registry"]["tensors"][tensor_id].get("dtype", "float32")

        # Get DRAM allocation from source group
        source_partition = stage4_config["partitions"][source_group_id]
        if tensor_id not in source_partition["tensor_nodes"]:
            logger.warning(
                f"Tensor {tensor_id} not found in source group {source_group_id}, skipping"
            )
            return []

        source_tensor = source_partition["tensor_nodes"][tensor_id]
        if source_tensor.get("is_reference"):
            logger.error(
                f"Source tensor {tensor_id} in {source_group_id} is also a reference! Chain not supported."
            )
            return []

        source_dram_ids = source_tensor["logical_ids"]
        source_partition_dims = self._normalize_partition_dims(source_tensor["partition_dims"])

        # Find consumer nodes in current group that use this tensor
        # Look for edges where source_node is the reference tensor
        consumer_nodes = []
        for _edge_id, edge in group_graph["edges"].items():
            if edge.get("source_node") == tensor_id:
                target_node = edge.get("target_node")
                if target_node and target_node not in consumer_nodes:
                    consumer_nodes.append(target_node)

        if not consumer_nodes:
            logger.warning(f"No consumer nodes found for reference tensor {tensor_id}")
            return []

        # Generate traffic: DRAM (source group) → PE (current group)
        all_traffic = []
        dtype_bytes = {"float16": 2, "float32": 4, "int32": 4, "int64": 8}
        bytes_per_element = dtype_bytes.get(tensor_dtype, 4)

        # For each DRAM partition in source group
        for dram_idx, src_dram_id in enumerate(source_dram_ids):
            src_router_id = self._logical_to_physical(src_dram_id, stage4_config)

            # Compute tile owned by this DRAM
            dram_tile = compute_tile_for_partition(dram_idx, source_partition_dims, tensor_shape)

            # For each consumer node, send to all its Cores
            for consumer_node_id in consumer_nodes:
                try:
                    consumer_partition = self._get_node_partition(
                        consumer_node_id, group_id, stage4_config
                    )
                except ValueError:
                    logger.debug(f"Consumer {consumer_node_id} not in {group_id}, skipping")
                    continue

                dst_router_ids = [
                    self._logical_to_physical(lid, stage4_config)
                    for lid in consumer_partition["logical_ids"]
                ]

                # Calculate bytes for this tile
                tile_bytes = compute_tile_bytes(dram_tile, tensor_id, group_graph)
                element_count = tile_bytes // bytes_per_element

                all_traffic.append(
                    {
                        "src": src_router_id,
                        "dst_list": dst_router_ids,
                        "bytes": element_count,
                        "tensor_id": tensor_id,
                        "tile": dram_tile,
                    }
                )

        logger.info(f"Generated {len(all_traffic)} inter-group traffic items for {tensor_id}")
        return all_traffic

    def _generate_traffic_for_node(
        self, src_node_id: str, group_id: str, group_graph: Dict, stage4_config: Dict
    ) -> List[Dict]:
        """
        Generate all traffic items for a source node.

        For each logical_id owned by this node:
        1. Compute owned tile region
        2. Find all consumers and their requirements
        3. Generate multicast-optimized traffic items
        4. Validate coverage

        Returns:
            List of traffic items
        """
        # Get partition info
        partition_info = self._get_node_partition(src_node_id, group_id, stage4_config)

        # Get output tensor reference
        tensor_ref = self._get_output_tensor_ref(src_node_id, group_graph)

        # Get target nodes (consumers of this tensor)
        target_nodes_info = self._get_target_nodes_info(
            src_node_id, group_graph, group_id, stage4_config
        )

        # Generate traffic for each source logical_id
        all_traffic = []
        logical_ids = partition_info["logical_ids"]
        partition_dims = self._normalize_partition_dims(partition_info["partition_dims"])
        tensor_shape = group_graph["tensor_registry"]["tensors"][tensor_ref]["shape"]

        for idx, src_logical_id in enumerate(logical_ids):
            # Compute owned tile
            owned_tile = compute_tile_for_partition(idx, partition_dims, tensor_shape)

            # Generate multicast traffic
            traffic_items = self._generate_multicast_traffic(
                src_node_id,
                src_logical_id,
                owned_tile,
                tensor_ref,
                target_nodes_info,
                group_graph,
                stage4_config,
            )

            # Validate coverage
            traffic_tiles = [item["tile"] for item in traffic_items]
            validate_coverage(owned_tile, traffic_tiles, src_node_id)

            all_traffic.extend(traffic_items)

        return all_traffic

    def _generate_multicast_traffic(
        self,
        src_node_id: str,
        src_logical_id: int,
        owned_tile: List[Dict],
        tensor_ref: str,
        target_nodes_info: List[Dict],
        group_graph: Dict,
        stage4_config: Dict,
    ) -> List[Dict]:
        """
        Generate multicast-optimized traffic items for a single source.

        Args:
            src_node_id: Source node ID
            src_logical_id: Source logical ID
            owned_tile: Tile region owned by this source
            tensor_ref: Tensor reference being transmitted
            target_nodes_info: List of consumer nodes and their partitions
            group_graph: Group graph
            stage4_config: Stage 4 config

        Returns:
            List of multicast traffic items
        """
        # Step 1: Collect destination requirements
        dst_requirements: Dict[int, List[Dict]] = {}

        for target_info in target_nodes_info:
            target_node_id = target_info["node_id"]
            target_partition = target_info["partition_info"]

            for dst_logical_id in target_partition["logical_ids"]:
                # Compute required region for this destination
                required_region = compute_required_region(
                    target_node_id, dst_logical_id, target_partition, tensor_ref, group_graph
                )

                # Compute overlap with owned tile
                owned_region = TileRegion(owned_tile)
                required_region_obj = TileRegion(required_region)
                overlap = owned_region.compute_overlap(required_region_obj)

                # Only include if there's overlap
                if not overlap.is_empty():
                    dst_requirements[dst_logical_id] = overlap.to_dict()

        # Step 2: Multicast optimization - merge overlapping regions
        multicast_groups = self._optimize_multicast(dst_requirements)

        # Step 3: Generate traffic items
        src_router_id = self._logical_to_physical(src_logical_id, stage4_config)
        traffic_items = []

        # Get tensor dtype for element count conversion
        tensor_info = group_graph["tensor_registry"]["tensors"].get(tensor_ref, {})
        dtype = tensor_info.get("dtype", "float32")
        dtype_bytes = {"float16": 2, "float32": 4, "int32": 4, "int64": 8}
        bytes_per_element = dtype_bytes.get(dtype, 4)

        for group in multicast_groups:
            dst_router_ids = [
                self._logical_to_physical(lid, stage4_config) for lid in group["dst_logical_ids"]
            ]

            bytes_transferred = compute_tile_bytes(group["tile"], tensor_ref, group_graph)

            # Convert bytes to element count for JSON storage
            element_count = bytes_transferred // bytes_per_element

            traffic_items.append(
                {
                    "src": src_router_id,
                    "dst_list": dst_router_ids,
                    "bytes": element_count,  # Store as element count, not bytes
                    "tensor_id": tensor_ref,
                    "tile": group["tile"],
                }
            )

        return traffic_items

    def _optimize_multicast(self, dst_requirements: Dict[int, List[Dict]]) -> List[Dict]:
        """
        Optimize multicast by merging overlapping regions.

        Args:
            dst_requirements: {dst_logical_id: tile_region}

        Returns:
            List of multicast groups:
            [
                {
                    "tile": [...],
                    "dst_logical_ids": [...]
                },
                ...
            ]
        """
        if not dst_requirements:
            return []

        # Collect all unique regions
        all_regions = list(dst_requirements.values())

        # Decompose into non-overlapping subregions
        subregions = decompose_into_non_overlapping_subregions(all_regions)

        # For each subregion, find which destinations need it
        multicast_groups = []
        for subregion in subregions:
            subregion_obj = TileRegion(subregion)
            dsts_needing_this = []

            for dst_id, required_tile in dst_requirements.items():
                required_obj = TileRegion(required_tile)
                if subregion_obj.is_subset_of(required_obj):
                    dsts_needing_this.append(dst_id)

            if dsts_needing_this:
                multicast_groups.append({"tile": subregion, "dst_logical_ids": dsts_needing_this})

        return multicast_groups

    def _get_node_partition(
        self, node_id: str, group_id: str, stage4_config: Dict
    ) -> Dict[str, Any]:
        """Get partition info for a node."""
        group_partition = stage4_config["partitions"][group_id]

        # Try compute nodes first
        if node_id in group_partition["compute_nodes"]:
            return group_partition["compute_nodes"][node_id]

        # Try tensor nodes
        if node_id in group_partition["tensor_nodes"]:
            partition_info = group_partition["tensor_nodes"][node_id]
            if partition_info.get("is_reference"):
                raise ValueError(f"Node {node_id} is a reference, not locally partitioned")
            return partition_info

        raise ValueError(f"Node {node_id} not found in {group_id} partitions")

    def _get_output_tensor_ref(self, node_id: str, group_graph: Dict) -> str:
        """Get output tensor reference for a node."""
        node = group_graph["nodes"][node_id]
        output_edges = node.get("output_edges", [])

        if not output_edges:
            # No output edges - use node_id_output pattern
            return f"{node_id}_output"

        # Try to find edge in current graph
        for edge_id in output_edges:
            if edge_id in group_graph["edges"]:
                return group_graph["edges"][edge_id]["tensor_ref"]

        # Edge not in current group (inter-group edge)
        # Use node_id_output pattern
        return f"{node_id}_output"

    def _get_target_nodes_info(
        self, src_node_id: str, group_graph: Dict, group_id: str, stage4_config: Dict
    ) -> List[Dict]:
        """
        Get information about nodes that consume this source's output.

        Returns:
            [
                {
                    "node_id": str,
                    "partition_info": {...}
                },
                ...
            ]
        """
        node = group_graph["nodes"][src_node_id]
        output_edges = node.get("output_edges", [])

        target_nodes_info = []
        for edge_id in output_edges:
            # Edge might be in another group (inter-group edge)
            if edge_id not in group_graph["edges"]:
                logger.debug(f"Edge {edge_id} not in {group_id}, skipping (inter-group)")
                continue

            edge = group_graph["edges"][edge_id]
            target_node_id = edge["target_node"]

            # Get partition info for target
            try:
                partition_info = self._get_node_partition(target_node_id, group_id, stage4_config)
                target_nodes_info.append(
                    {"node_id": target_node_id, "partition_info": partition_info}
                )
            except ValueError:
                # Target node might be in another group (inter-group edge)
                logger.debug(f"Target node {target_node_id} not in {group_id}, skipping")
                continue

        return target_nodes_info

    def _logical_to_physical(self, logical_id: int, stage4_config: Dict) -> int:
        """Convert logical ID to physical ID."""
        for entry in stage4_config["component_mapping"]:
            if entry["logical_id"] == logical_id:
                return entry["router_id"]

        raise ValueError(f"Logical ID {logical_id} not found in component_mapping")

    def _generate_compute_ops(
        self, group_id: str, group_graph: Dict, stage4_config: Dict
    ) -> List[Dict]:
        """
        Generate compute operations for each PE based on output tile size.

        Each PE's FLOPs is proportional to its output tile volume:
        ops_per_pe = total_ops * (pe_output_volume / total_output_volume)

        Returns:
            [
                {"core": router_id, "ops": flops},
                ...
            ]
        """
        compute_ops = []
        group_partition = stage4_config["partitions"][group_id]

        # Get core_allocations (already generated, contains output slices)
        core_allocations = self._generate_core_allocations(group_id, group_graph, stage4_config)

        for node_id, partition_info in group_partition["compute_nodes"].items():
            node = group_graph["nodes"][node_id]
            total_ops = node.get("ops", 0)

            if total_ops == 0:
                logger.warning(f"Node {node_id} has 0 ops, skipping")
                continue

            # Get output tensor shape to calculate total volume
            output_edges = node.get("output_edges", [])

            # Find a local output edge (not inter-group edge)
            output_shape = None
            for edge_id in output_edges:
                if edge_id in group_graph["edges"]:
                    edge = group_graph["edges"][edge_id]
                    tensor_ref = edge["tensor_ref"]
                    tensor_info = group_graph["tensor_registry"]["tensors"][tensor_ref]
                    output_shape = tensor_info["shape"]
                    break

            if output_shape is None:
                logger.warning(
                    f"Node {node_id} has no local output edges, using equal distribution"
                )
                # Fallback to equal distribution
                partition_dims = self._normalize_partition_dims(partition_info["partition_dims"])
                num_partitions = 1
                for dim_size in partition_dims:
                    num_partitions *= dim_size
                ops_per_pe = total_ops // num_partitions

                for logical_id in partition_info["logical_ids"]:
                    router_id = self._logical_to_physical(logical_id, stage4_config)
                    compute_ops.append({"core": router_id, "ops": ops_per_pe, "node": node_id})
                continue

            # Calculate total output volume
            total_output_volume = 1
            for dim_size in output_shape:
                total_output_volume *= dim_size

            # Calculate ops for each PE based on its output tile volume
            node_allocations = core_allocations.get(node_id, {})
            core_slices = node_allocations.get("core_slices", {})

            for logical_id in partition_info["logical_ids"]:
                router_id = self._logical_to_physical(logical_id, stage4_config)

                # Get this PE's output tile from core_slices
                pe_slice = core_slices.get(str(router_id), {})

                if not pe_slice:
                    logger.warning(f"No slice found for PE {router_id} in {node_id}, skipping")
                    continue

                # Calculate PE's output volume
                pe_output_volume = 1
                for _dim_idx, (start, end) in pe_slice.items():
                    pe_output_volume *= end - start

                # Calculate PE's FLOPs proportionally
                ops_per_pe = int(total_ops * (pe_output_volume / total_output_volume))

                compute_ops.append({"core": router_id, "ops": ops_per_pe, "node": node_id})

        return compute_ops

    def _generate_core_allocations(
        self, group_id: str, group_graph: Dict, stage4_config: Dict
    ) -> Dict:
        """
        Generate core_allocations (compute nodes → PE slices).

        Returns:
            {
                "node_id": {
                    "core_slices": {
                        "router_id": {
                            "dim_idx": [start, end],
                            ...
                        }
                    }
                },
                ...
            }
        """
        core_allocations = {}
        group_partition = stage4_config["partitions"][group_id]

        for node_id, partition_info in group_partition["compute_nodes"].items():
            # Get output tensor shape
            tensor_ref = self._get_output_tensor_ref(node_id, group_graph)
            tensor_shape = group_graph["tensor_registry"]["tensors"][tensor_ref]["shape"]

            # Compute slices for each PE
            core_slices = {}
            logical_ids = partition_info["logical_ids"]
            partition_dims = self._normalize_partition_dims(partition_info["partition_dims"])

            for idx, logical_id in enumerate(logical_ids):
                router_id = self._logical_to_physical(logical_id, stage4_config)

                # Compute tile for this partition
                tile = compute_tile_for_partition(idx, partition_dims, tensor_shape)

                # Convert to core_slices format
                slices = {}
                for dim_info in tile:
                    slices[str(dim_info["dim"])] = [dim_info["start"], dim_info["end"]]

                core_slices[str(router_id)] = slices

            core_allocations[node_id] = {"core_slices": core_slices}

        return core_allocations

    def _generate_tensor_allocations(
        self, group_id: str, group_graph: Dict, stage4_config: Dict
    ) -> Dict:
        """
        Generate tensor_allocations (tensor nodes → DRAM slices).

        Returns:
            {
                "tensor_id": {
                    "storage_type": "dram",
                    "dram_slices": {
                        "router_id": {
                            "dim_idx": [start, end],
                            ...
                        }
                    }
                },
                ...
            }
        """
        tensor_allocations = {}
        group_partition = stage4_config["partitions"][group_id]

        for tensor_id, partition_info in group_partition["tensor_nodes"].items():
            # Skip references (allocated in source group)
            if partition_info.get("is_reference"):
                continue

            # Get tensor shape - try tensor_registry first, then node einsum
            if tensor_id in group_graph["tensor_registry"]["tensors"]:
                tensor_shape = group_graph["tensor_registry"]["tensors"][tensor_id]["shape"]
            elif tensor_id in group_graph["nodes"]:
                # This is a node (like activation_read), get shape from tensor registry
                output_tensor = f"{tensor_id}_output"
                if output_tensor in group_graph["tensor_registry"]["tensors"]:
                    tensor_shape = group_graph["tensor_registry"]["tensors"][output_tensor]["shape"]
                else:
                    logger.warning(f"Tensor {tensor_id} not found, skipping allocation")
                    continue
            else:
                logger.warning(f"Tensor {tensor_id} not found in registry or nodes, skipping")
                continue

            # Compute slices for each DRAM
            dram_slices = {}
            logical_ids = partition_info["logical_ids"]
            partition_dims = self._normalize_partition_dims(partition_info["partition_dims"])

            for idx, logical_id in enumerate(logical_ids):
                router_id = self._logical_to_physical(logical_id, stage4_config)

                # Compute tile for this partition
                tile = compute_tile_for_partition(idx, partition_dims, tensor_shape)

                # Convert to dram_slices format
                slices = {}
                for dim_info in tile:
                    slices[str(dim_info["dim"])] = [dim_info["start"], dim_info["end"]]

                dram_slices[str(router_id)] = slices

            tensor_allocations[tensor_id] = {"storage_type": "dram", "dram_slices": dram_slices}

        return tensor_allocations

    def _validate_compute_ops(
        self, compute_ops: List[Dict], group_id: str, group_graph: Dict, stage4_config: Dict
    ) -> None:
        """
        Validate that generated compute operations match expected total ops.

        Checks:
        1. Total ops per node matches original node ops
        2. All compute nodes have operations assigned
        3. No operations assigned to non-compute nodes

        Args:
            compute_ops: Generated compute operations list
            group_id: Group ID for error messages
            group_graph: Group graph from Stage 3
            stage4_config: Stage 4 config with partition info

        Raises:
            RuntimeError: If validation fails
        """
        # Group compute ops by node (using core_allocations to map PE -> node)
        core_allocations = self._generate_core_allocations(group_id, group_graph, stage4_config)

        # Build reverse mapping: router_id -> node_id
        pe_to_node = {}
        for node_id, alloc in core_allocations.items():
            for pe_str in alloc.get("core_slices", {}):
                pe_to_node[int(pe_str)] = node_id

        # Aggregate ops by node
        node_ops_sum = {}
        for op in compute_ops:
            core_id = op["core"]
            ops_value = op["ops"]

            # Find which node this PE belongs to
            node_id = pe_to_node.get(core_id)
            if node_id is None:
                raise RuntimeError(
                    f"❌ {group_id}: Compute operation assigned to PE {core_id} "
                    f"which is not allocated to any compute node.\n"
                    f"This indicates a bug in compute ops generation."
                )

            if node_id not in node_ops_sum:
                node_ops_sum[node_id] = 0
            node_ops_sum[node_id] += ops_value

        # Validate each compute node
        group_partition = stage4_config["partitions"][group_id]
        compute_nodes = group_partition["compute_nodes"]

        for node_id in compute_nodes:
            node = group_graph["nodes"][node_id]
            expected_ops = node.get("ops", 0)

            if expected_ops == 0:
                # Skip nodes with 0 ops (e.g., elementwise operations might be 0)
                continue

            actual_ops = node_ops_sum.get(node_id, 0)

            # Allow small floating point error (0.1%)
            tolerance = max(expected_ops * 0.001, 1.0)

            if abs(actual_ops - expected_ops) > tolerance:
                raise RuntimeError(
                    f"❌ {group_id}: Compute ops mismatch for node '{node_id}'\n"
                    f"   Expected: {expected_ops:,} ops (from graph)\n"
                    f"   Actual:   {actual_ops:,} ops (sum of all Cores)\n"
                    f"   Diff:     {actual_ops - expected_ops:,} ops\n"
                    f"   This indicates incorrect proportional ops calculation.\n"
                    f"   Check _generate_compute_ops logic."
                )

        # Check for missing nodes
        missing_nodes = set(compute_nodes.keys()) - set(node_ops_sum.keys())
        if missing_nodes:
            # Filter out nodes with 0 ops
            missing_with_ops = [
                n for n in missing_nodes if group_graph["nodes"][n].get("ops", 0) > 0
            ]
            if missing_with_ops:
                raise RuntimeError(
                    f"❌ {group_id}: Missing compute operations for nodes: {missing_with_ops}\n"
                    f"   These nodes have ops > 0 but no compute operations were generated."
                )

        logger.debug(f"✅ Compute ops validation passed for {group_id}")
