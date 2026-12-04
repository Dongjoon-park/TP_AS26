"""
Stage 4: Simulation - Run TLM simulation directly with group.json and LP-SM.json.

Workflow:
1. Load Stage 3 grouping config to get group IDs
2. For each group:
   a. Pass group.json and LP-SM.json to TLM simulator
   b. Collect metrics
3. Aggregate results across groups

Note: Schedule generation is now handled by the C++ simulator internally.
"""

import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional

import orjson

from nettlm_dse.common.base_stage import BaseStage, StageResult
from nettlm_dse.common.utils import ConfigManager
from nettlm_dse.core.evaluation import TLMSimulator as SimulationRunner  # Alias for compatibility


logger = logging.getLogger(__name__)


def _process_group_worker(args):
    """
    Worker function for parallel group processing.

    This runs in a separate process, so it needs all data passed as arguments.

    Args:
        args: Tuple of (group_id, workspace_manager, workspace_name, skip_tlm_execution, sim_mode, pass_mode, skip_pass_generation)

    Returns:
        Tuple of (group_id, results_dict, group_detail_dict, timing_dict)
    """
    import os
    import time

    group_id, workspace_manager, workspace_name, skip_tlm_execution, sim_mode, pass_mode, skip_pass_generation = args

    # Optional per-router port stats CSV window (ns). 0 disables CSV output; empty uses simulator default.
    stats_window_env = os.environ.get("DSE_STATS_WINDOW_NS", "").strip()
    stats_window_ns = float(stats_window_env) if stats_window_env else None

    # Create simulation runner in worker process
    simulation_runner = SimulationRunner(workspace_manager, workspace_name, sim_mode=sim_mode)

    # Get paths
    workspace_path = workspace_manager.get_workspace_path(workspace_name)
    stage3_dir = workspace_path / "stage_3_layer_grouping"
    stage4_dir = workspace_path / "stage_4_simulation"

    group_file = stage3_dir / f"{group_id}.json"
    config_file = stage4_dir / "LP-SM.json"

    # Prepare log directory: workspaces/{manual|dse}/{workspace_name}/stage_4_simulation/logs/{group_id}/
    log_dir = stage4_dir / "logs" / group_id

    # Run simulation or mock it
    t0 = time.time()
    if skip_tlm_execution:
        # Test mode: Return mock metrics without running C++ simulator
        metrics = {
            "success": True,
            "execution_time": 0.0,  # Mock value
            "throughput": 0.0,  # Mock value
            "energy": 0.0,  # Mock value
            "area": 0.0,  # Mock value
            "cost": 0.0,  # Mock value
        }
        logger.info(f"⚠️  {group_id}: TLM execution skipped (test mode)")
    else:
        # Pass both group.json and LP-SM.json to simulator with group-specific log directory
        metrics = simulation_runner.run_simulation_with_config(
            group_file,
            config_file,
            group_id,
            log_dir=log_dir,
            pass_mode=pass_mode,
            skip_pass_generation=skip_pass_generation,
            stats_window_ns=stats_window_ns,
        )
    sim_time = time.time() - t0

    # Extract group index from group_id (e.g., "layer_group_0" -> 0)
    group_idx = group_id.split("_")[-1]

    # Prepare results
    results = {"metrics": metrics}

    group_detail = {
        "group_id": group_idx,
        "status": "completed" if metrics.get("success") else "failed",
        "simulation_time_ns": metrics.get("execution_time", 0.0),
        "throughput_ops": metrics.get("throughput", 0.0),
        "energy_mj": metrics.get("energy", 0.0),
        "area_mm2": metrics.get("area", 0.0),
        "cost_usd": metrics.get("cost", 0.0),
        "power_effs_ops_per_w": metrics.get("power_efficiency", 0.0),
    }

    timing = {"simulation": sim_time}

    return (group_id, results, group_detail, timing)


class SimulationStage(BaseStage):
    """
    Stage 4: Run TLM simulation with group.json and LP-SM.json.

    The C++ simulator now handles schedule generation internally.
    """

    def __init__(self, workspace_manager, workspace_name: str, sim_mode: str = "tlm", pass_mode: str = "external"):
        """
        Initialize simulation stage.

        Args:
            workspace_manager: Workspace manager instance
            workspace_name: Name of the workspace
            sim_mode: Simulation mode ("tlm" or "analytical")
            pass_mode: pass_info handling ("internal", "external", "compare")
        """
        super().__init__(
            stage_name="simulation",
            workspace_manager=workspace_manager,
            workspace_name=workspace_name,
        )
        self.sim_mode = sim_mode
        normalized_pass = (pass_mode or "external").lower()
        if normalized_pass == "i":
            normalized_pass = "internal"
        elif normalized_pass == "e":
            normalized_pass = "external"
        elif normalized_pass == "c":
            normalized_pass = "compare"
        self.pass_mode = normalized_pass
        self.simulation_runner = SimulationRunner(
            workspace_manager, workspace_name, sim_mode=sim_mode
        )

    def execute(
        self,
        skip_tlm_execution: bool = False,
        layer_groups: Optional[List[int]] = None,
        pass_mode: Optional[str] = None,
        skip_pass_info_generation: bool = False,
        generate_lid_pass_info: bool = False,
    ) -> StageResult:
        """
        Execute Stage 4: Simulation.

        Args:
            skip_tlm_execution: If True, skip TLM binary execution (test mode)
            layer_groups: List of group IDs to simulate (None means all groups)
            generate_lid_pass_info: Also write pass_info_lid.json (LID-keyed traffic).
                Off by default; tlm_sim does not read it and tree_search DSE builds its own.

        Returns:
            StageResult with aggregated metrics
        """
        import time as time_module

        time_module.time()

        try:
            logger.info("=" * 60)
            logger.info("Stage 4: Simulation")
            if skip_tlm_execution:
                logger.info("⚠️  TLM execution disabled (test mode)")
            if layer_groups is not None:
                logger.info(f"⚠️  Simulating specific groups only: {layer_groups}")
            logger.info("=" * 60)

            # Load grouping config to get group IDs
            t0 = time_module.time()
            grouping_config = self._load_grouping_config()
            all_group_ids = grouping_config["group_ids"]

            # Filter groups if layer_groups specified
            if layer_groups is not None:
                # Convert layer_groups (integers) to group_id format (e.g., "layer_group_1")
                target_group_ids = [f"layer_group_{gid}" for gid in layer_groups]
                group_ids = [gid for gid in all_group_ids if gid in target_group_ids]
                logger.info(
                    f"Filtering groups: {all_group_ids} → {group_ids} (requested: {layer_groups})"
                )
            else:
                group_ids = all_group_ids

            time_module.time() - t0

            effective_pass_mode = (pass_mode or self.pass_mode or "external").lower()
            if effective_pass_mode == "i":
                effective_pass_mode = "internal"
            elif effective_pass_mode == "e":
                effective_pass_mode = "external"
            elif effective_pass_mode == "c":
                effective_pass_mode = "compare"
            if effective_pass_mode not in {"internal", "external", "compare"}:
                raise ValueError(f"Invalid pass_mode: {effective_pass_mode}")
            logger.info("pass_mode: %s", effective_pass_mode)

            # Generate pass_info.json before starting simulation unless internal-only or explicitly skipped
            if effective_pass_mode != "internal":
                if skip_pass_info_generation:
                    logger.info("Skipping Stage 4 pass_info generation as requested (--skip-pass-gen)")
                else:
                    from nettlm_dse.pipeline.stages.components.stage4_pass_info_generator import (
                        Stage4PassInfoGenerator,
                    )

                    pass_info_gen = Stage4PassInfoGenerator(self.workspace_manager, self.workspace_name)
                    pass_info_path = pass_info_gen.generate(layer_groups=layer_groups)
                    logger.info("Stage 4 pass_info generated: %s", pass_info_path)

                    from nettlm_dse.pipeline.stages.components.stage4_partition_info_generator import (
                        Stage4PartitionInfoGenerator,
                    )

                    partition_info_gen = Stage4PartitionInfoGenerator(self.workspace_manager, self.workspace_name)
                    partition_info_path = partition_info_gen.generate(layer_groups=layer_groups)
                    logger.info("Stage 4 partition_info generated: %s", partition_info_path)

            # pass_info_lid.json is opt-in (--gen-lid-pass-info)
            if generate_lid_pass_info:
                from nettlm_dse.pipeline.stages.components.stage4_lid_pass_info_generator import (
                    Stage4LIDPassInfoGenerator,
                )

                lid_pass_info_gen = Stage4LIDPassInfoGenerator(self.workspace_manager, self.workspace_name)
                lid_pass_info_path = lid_pass_info_gen.generate(layer_groups=layer_groups)
                logger.info("Stage 4 pass_info_lid generated: %s", lid_pass_info_path)

            # Determine number of workers (use number of groups or CPU count, whichever is smaller)
            max_workers = min(len(group_ids), multiprocessing.cpu_count())
            logger.info(
                f"Processing {len(group_ids)} groups in parallel with {max_workers} workers"
            )

            # Process groups in parallel
            all_results = {}
            group_details = []

            # Timing accumulators
            total_sim_time = 0

            # Prepare worker arguments
            worker_args = [
                (
                    group_id,
                    self.workspace_manager,
                    self.workspace_name,
                    skip_tlm_execution,
                    self.sim_mode,
                    effective_pass_mode,
                    skip_pass_info_generation,
                )
                for group_id in group_ids
            ]

            # Process in parallel
            t0 = time_module.time()
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_group = {
                    executor.submit(_process_group_worker, args): args[0] for args in worker_args
                }

                # Collect results as they complete
                for future in as_completed(future_to_group):
                    group_id = future_to_group[future]
                    try:
                        group_id_result, results, group_detail, timing = future.result()

                        # Store results
                        all_results[group_id_result] = results
                        group_details.append(group_detail)

                        # Accumulate timing
                        total_sim_time += timing["simulation"]

                        logger.info(
                            f"✅ {group_id_result} completed: Simulation={timing['simulation']:.3f}s"
                        )

                    except Exception as e:
                        logger.error(f"❌ {group_id} failed: {e}")
                        raise

            parallel_time = time_module.time() - t0
            logger.info(
                f"⏱️  Parallel execution completed in {parallel_time:.3f}s (vs {total_sim_time:.3f}s sequential estimate)"
            )

            # Groups finish in machine-dependent order; aggregate in group order so the
            # float sums (energy, throughput) are the same on every machine.
            all_results = {gid: all_results[gid] for gid in group_ids if gid in all_results}

            # Aggregate metrics
            aggregated = self._aggregate_metrics(all_results)

            # Save stage_result.json (standard format)
            self._save_stage_result(len(group_ids), aggregated, group_details)

            # Calculate speedup
            sequential_estimate = total_sim_time
            speedup = sequential_estimate / parallel_time if parallel_time > 0 else 1.0

            logger.info("\n" + "=" * 60)
            logger.info("✅ Stage 4 Complete")
            logger.info(f"   Total execution time: {aggregated['total_execution_time']:.6f} ns")
            logger.info(f"   Average throughput: {aggregated['avg_throughput']:.6f} OPS")
            logger.info(f"   Total energy: {aggregated['total_energy']:.6f} mJ")
            logger.info(f"   Max area: {aggregated['max_area']:.6f} mm²")
            logger.info(f"   Average power efficiency: {aggregated['avg_power_effs']:.6f} OPS/J")
            logger.info(
                f"   Parallel execution: {parallel_time:.2f}s ({max_workers} workers, {speedup:.2f}x speedup)"
            )
            logger.info("=" * 60)

            success_message = f"Successfully simulated {len(group_ids)} groups"
            if skip_tlm_execution:
                success_message += " (TLM execution skipped)"

            return StageResult(
                stage_name=self.stage_name,
                success=True,
                message=success_message,
                data={"group_results": all_results, "aggregated_metrics": aggregated},
            )

        except Exception as e:
            logger.exception("Stage 4 simulation failed")
            return StageResult(
                stage_name=self.stage_name,
                success=False,
                message=f"Simulation failed: {e}",
                data={},
            )

    def _load_grouping_config(self) -> Dict[str, Any]:
        """Load Stage 3 grouping config."""
        config_path = (
            self.workspace_manager.get_workspace_path(self.workspace_name)
            / "stage_3_layer_grouping"
            / "config.json"
        )

        if not config_path.exists():
            raise FileNotFoundError(f"Grouping config not found: {config_path}")

        with open(config_path, "rb") as f:
            config = orjson.loads(f.read())

        # Extract group_ids from config
        # Format: {"num_groups": 3, "groups": {"layer_group_0": {...}, ...}}
        if "groups" in config:
            return {"group_ids": list(config["groups"].keys())}
        else:
            # Fallback: scan for layer_group_X.json files
            stage_dir = config_path.parent
            group_files = sorted(stage_dir.glob("layer_group_*.json"))
            group_ids = [f.stem for f in group_files]
            return {"group_ids": group_ids}

    def _save_stage_result(self, num_groups: int, aggregated: Dict, group_details: list) -> None:
        """
        Save stage_result.json in standard format.

        Args:
            num_groups: Total number of groups
            aggregated: Aggregated metrics
            group_details: List of per-group details
        """
        stage_dir = (
            self.workspace_manager.get_workspace_path(self.workspace_name) / "stage_4_simulation"
        )

        # Total simulation time (sum - sequential execution)
        total_simulation_time = aggregated["total_execution_time"]

        avg_throughput = aggregated["avg_throughput"]

        # Total energy (sum across all groups)
        total_energy = aggregated["total_energy"]

        # Power efficiency: OPS per Joule (throughput / energy), prefer aggregated average if present
        avg_power_effs = aggregated.get("avg_power_effs")

        # Max area (maximum across all groups, not sum)
        max_area = max(g["area_mm2"] for g in group_details) if group_details else 0.0

        # Max cost (maximum across all groups)
        max_cost = max(g["cost_usd"] for g in group_details) if group_details else 0.0

        # Sort group_details by group_id for consistent output
        sorted_group_details = sorted(group_details, key=lambda g: g["group_id"])

        stage_result = {
            "stage_name": "simulation",
            "success": True,
            "message": f"Successfully simulated {num_groups} groups",
            "data": {
                "summary": {
                    "total_groups": num_groups,
                    "total_simulation_time_ns": total_simulation_time,
                    "avg_throughput_ops": avg_throughput,
                    "total_energy_mj": total_energy,
                    "avg_power_effs_ops_per_w": avg_power_effs,
                    "total_area_mm2": max_area,  # Changed to max_area
                    "max_cost_usd": max_cost,
                },
                "groups": sorted_group_details,
            },
            "timestamp": datetime.now().isoformat(),
        }

        result_file = stage_dir / "stage_result.json"
        ConfigManager.save_config_compact(result_file, stage_result)
        logger.info(f"Saved stage result to {result_file}")

    def _aggregate_metrics(self, all_results: Dict) -> Dict[str, float]:
        """
        Aggregate metrics across all groups.

        Note: Fail-fast approach means all simulations must succeed,
        so no need to filter by success flag.

        Args:
            all_results: {group_id: {"metrics": {...}}}

        Returns:
            {
                "total_execution_time": float,  # Sum across groups (sequential execution)
                "total_energy": float,          # Sum across groups
                "max_area": float,            # Sum across groups
                "num_groups": int
            }
        """
        execution_times = []
        throughput = []
        energies = []
        areas = []
        power_effs = []

        for _group_id, result in all_results.items():
            metrics = result["metrics"]
            # All metrics are guaranteed to be valid due to fail-fast
            execution_times.append(metrics["execution_time"])
            throughput.append(metrics["throughput"])
            energies.append(metrics["energy"])
            areas.append(metrics["area"])
            power_effs.append(metrics["power_efficiency"])

        return {
            "total_execution_time": sum(execution_times),  # Sequential execution: sum all times
            "avg_throughput": sum(throughput) / len(throughput),
            "total_energy": sum(energies),
            "max_area": max(areas),
            "avg_power_effs": sum(power_effs) / len(power_effs),
            "num_groups": len(all_results),
        }
