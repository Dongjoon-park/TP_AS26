"""
Stage helper components.

This module contains helper classes and utilities used by the main pipeline stages.
"""

from .schedule_generator import ScheduleGenerator
from .simulation_runner import SimulationRunner
from .stage2_config_generator import Stage2ConfigGenerator
from .stage3_config_generator import Stage3ConfigGenerator
from .stage4_lp_sm_generator import Stage4ConfigGenerator, Stage4LPSMGenerator
from .stage4_partition_info_generator import Stage4PartitionInfoGenerator
from .stage4_pass_info_generator import Stage4PassInfoGenerator
from .tensor_node_builder import TensorNodeBuilder
from .tile_utils import (
    TileRegion,
    compute_required_region,
    compute_tile_bytes,
    compute_tile_for_partition,
    decompose_into_non_overlapping_subregions,
    validate_coverage,
)


__all__ = [
    "ScheduleGenerator",
    "SimulationRunner",
    "Stage2ConfigGenerator",
    "Stage3ConfigGenerator",
    "Stage4LPSMGenerator",
    "Stage4ConfigGenerator",
    "Stage4PartitionInfoGenerator",
    "Stage4PassInfoGenerator",
    "TensorNodeBuilder",
    "TileRegion",
    "compute_required_region",
    "compute_tile_bytes",
    "compute_tile_for_partition",
    "decompose_into_non_overlapping_subregions",
    "validate_coverage",
]
