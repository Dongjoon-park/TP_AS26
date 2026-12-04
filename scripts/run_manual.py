#!/usr/bin/env python3
"""
Manual Mode Entry Point

Command-line interface for manual step-by-step execution of the DSE framework.
Provides workspace management and stage-by-stage execution.
"""

import argparse
import logging
import sys
from pathlib import Path


# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pathlib import Path
from types import SimpleNamespace

from nettlm_dse.infrastructure.workspace import WorkspaceManager
from nettlm_dse.pipeline.stages.components.stage4_lp_sm_generator import INIT_LP_SM_CHOICES
from nettlm_dse.pipeline.stages.filter_graph import FilterGraphStage
from nettlm_dse.pipeline.stages.layer_grouping import LayerGroupingStage
from nettlm_dse.pipeline.stages.setup import SetupStage
from nettlm_dse.pipeline.stages.simulation import SimulationStage


# Stage execution order (4 stages total)
STAGE_ORDER = ["setup", "filter_graph", "layer_grouping", "simulation"]


def resolve_workspace(args, workspace_manager: WorkspaceManager) -> tuple:
    """
    Resolve workspace path and name from command arguments.

    Supports both --workspace (name) and --workspace-path (direct path) options.

    Args:
        args: Command arguments with workspace or workspace_path attribute
        workspace_manager: WorkspaceManager instance for path resolution

    Returns:
        Tuple of (workspace_path: Path, workspace_name: str)
    """
    if hasattr(args, "workspace_path") and args.workspace_path:
        workspace_path = Path(args.workspace_path)
        workspace_name = workspace_path.name
    else:
        workspace_name = args.workspace
        workspace_path = workspace_manager.get_workspace_path(workspace_name)

    return workspace_path, workspace_name


def get_completed_stages(workspace_config) -> list:
    """Get list of completed stages in order."""
    completed = []
    for stage in STAGE_ORDER:
        if workspace_config.stages[stage]["completed"]:
            completed.append(stage)
        else:
            break  # Stop at first incomplete stage
    return completed


def get_next_stage(workspace_config) -> str:
    """Get next stage to run."""
    completed = get_completed_stages(workspace_config)
    if len(completed) == len(STAGE_ORDER):
        return None  # All done
    return STAGE_ORDER[len(completed)]


def get_subsequent_stages(stage_name: str) -> list:
    """Get stages after given stage."""
    idx = STAGE_ORDER.index(stage_name)
    return STAGE_ORDER[idx + 1 :]


def show_pipeline_progress(workspace_config, highlight_stage: str = None):
    """Show visual pipeline progress."""
    print("\nCurrent pipeline progress:")
    for stage in STAGE_ORDER:
        completed = workspace_config.stages[stage]["completed"]

        symbol = "✓" if completed else "⏸"

        note = ""
        if stage == highlight_stage:
            note = " ← Current"

        print(f"  {symbol} {stage:20s}{note}")
    print()


def delete_stage_output(
    workspace_manager: WorkspaceManager,
    workspace_name: str,
    stage_name: str,
    preserve_lp_sm: bool = False,
    preserve_pass_info: bool = False,
):
    """Delete output files for a stage, with optional LP-SM and pass_info preservation."""
    import shutil

    try:
        stage_path = workspace_manager.get_stage_path(workspace_name, stage_name)
        if stage_path.exists():
            # Delete all files except config + visualization configs
            for item in stage_path.iterdir():
                # Preserve top-level config.json for non-simulation stages only
                if item.name == "config.json" and stage_name != "simulation":
                    continue
                if preserve_lp_sm and stage_name == "simulation" and item.name == "LP-SM.json":
                    continue
                if preserve_pass_info and stage_name == "simulation" and item.name == "pass_info.json":
                    continue
                if (
                    stage_name == "simulation"
                    and item.is_file()
                    and (
                        item.name == "vis_report_config.json"
                        or (item.name.startswith("vis_") and item.name.endswith("_config.json"))
                    )
                ):
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
    except Exception as e:
        # Silently skip if stage directory doesn't exist or error occurs
        logging.debug(f"Could not delete stage output for {stage_name}: {e}")


def check_stage_prerequisites(stage_name: str, workspace_config) -> tuple:
    """
    Check if stage can be run (all previous stages completed).

    Returns:
        (can_run: bool, missing_stage: str or None)
    """
    stage_idx = STAGE_ORDER.index(stage_name)

    # Check all previous stages are completed
    for i in range(stage_idx):
        prev_stage = STAGE_ORDER[i]
        if not workspace_config.stages[prev_stage]["completed"]:
            return False, prev_stage

    return True, None


def run_stage_protected(
    stage_name: str,
    workspace_manager: WorkspaceManager,
    workspace_name: str,
    stage_executor,
    overwrite: bool = False,
    preserve_pass_info: bool = False,
    no_plot: bool = False,
) -> int:
    """
    Run stage with pipeline progress protection.

    Args:
        stage_name: Name of stage to run
        workspace_manager: WorkspaceManager instance
        workspace_name: Workspace name
        stage_executor: Function to execute the stage
        overwrite: If True, overwrite existing results and cleanup subsequent stages
        preserve_pass_info: If True and stage is simulation, preserve pass_info.json during cleanup
        no_plot: If True, skip post-simulation plot generation

    Returns:
        Exit code (0 = success, 1 = failure)
    """
    # Load workspace config
    workspace_config = workspace_manager.load_workspace(workspace_name)

    # Rule 1: Check if previous stages are completed
    can_run, missing_stage = check_stage_prerequisites(stage_name, workspace_config)
    if not can_run:
        print("\n❌ Cannot skip stages!\n")
        show_pipeline_progress(workspace_config, highlight_stage=missing_stage)
        print(f"Missing stage: {missing_stage}")
        print(f"Next command: ./run_manual.sh {missing_stage} --workspace {workspace_name}\n")
        return 1

    # Rule 2: Check if stage already completed
    if workspace_config.stages[stage_name]["completed"]:
        if not overwrite:
            # Show error and suggest --overwrite
            timestamp = workspace_config.stages[stage_name]["timestamp"]
            print(f"\n⚠️  Stage '{stage_name}' already completed ({timestamp})\n")
            show_pipeline_progress(workspace_config, highlight_stage=stage_name)

            subsequent = get_subsequent_stages(stage_name)
            if subsequent:
                print("To re-run and auto-cleanup subsequent stages, use:")
                print(f"  ./run_manual.sh {stage_name} --workspace {workspace_name} --overwrite\n")
                print(f"⚠️  This will regenerate {stage_name} and delete:")
                for s in subsequent:
                    if workspace_config.stages[s]["completed"]:
                        ts = workspace_config.stages[s]["timestamp"]
                        print(f"  • {s} (completed {ts})")
                    else:
                        print(f"  • {s}")
                print()

            print("❌ Aborted (use --overwrite to proceed)\n")
            return 1
        else:
            # --overwrite: Auto-cleanup current stage output and subsequent stages (no confirmation)
            subsequent = get_subsequent_stages(stage_name)

            print(f"\n⚠️  Overwriting {stage_name} and cleaning subsequent stages\n")

            # Clean current stage's output files (except config.json)
            print("Cleaning current stage output:")
            preserve_lp_sm = False
            preserve_pass_info_flag = False
            preserve_note = "config.json"
            if stage_name == "simulation":
                # For simulation stage, we no longer preserve stage-specific config.json
                preserve_note = "vis_*_config.json + LP-SM.json"
                preserve_lp_sm = True
                if preserve_pass_info:
                    preserve_note += " + pass_info.json"
                    preserve_pass_info_flag = True
            print(f"  • {stage_name} (preserving {preserve_note})")
            delete_stage_output(
                workspace_manager,
                workspace_name,
                stage_name,
                preserve_lp_sm=preserve_lp_sm,
                preserve_pass_info=preserve_pass_info_flag,
            )
            print()

            if subsequent:
                print("Will clean:")
                for s in subsequent:
                    if workspace_config.stages[s]["completed"]:
                        ts = workspace_config.stages[s]["timestamp"]
                        print(f"  • {s} (completed {ts})")
                    else:
                        print(f"  • {s}")
                print()

                # Auto-cleanup subsequent stages
                for s in subsequent:
                    preserve_pass = preserve_pass_info and s == "simulation"
                    delete_stage_output(
                        workspace_manager, workspace_name, s, preserve_pass_info=preserve_pass
                    )
                    workspace_config.stages[s]["completed"] = False
                    workspace_config.stages[s]["timestamp"] = None

                # Save workspace config
                config_file = workspace_manager.get_workspace_path(workspace_name) / "config.json"
                workspace_config.save(str(config_file))
                print(f"✓ Cleaned {len(subsequent)} subsequent stage(s)\n")

    # Execute stage
    stage_idx = STAGE_ORDER.index(stage_name)
    print(f"▶ Running {stage_name} (stage {stage_idx + 1}/{len(STAGE_ORDER)})\n")

    try:
        success = stage_executor()

        if success:
            # Mark as completed
            workspace_config.mark_stage_completed(stage_name)
            config_file = workspace_manager.get_workspace_path(workspace_name) / "config.json"
            workspace_config.save(str(config_file))

            print(f"\n✓ {stage_name} completed\n")
            show_pipeline_progress(workspace_config, highlight_stage=stage_name)

            # --- Auto-plot after simulation ---
            if stage_name == "simulation" and not no_plot:
                import subprocess

                print("\n▶ Running post-simulation plotting...")
                workspace_path = workspace_manager.get_workspace_path(workspace_name)
                plot_script_path = Path(__file__).resolve().parent.parent / "nettlm_dse" / "visualization" / "generate_plots.py"

                try:
                    # Using sys.executable to ensure the same python interpreter is used
                    # No --plot-type is specified, so generate_plots.py will run all plotters
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(plot_script_path),
                            "--workspace",
                            str(workspace_path),
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    print(f"{result.stdout.strip()}\n")
                    if result.stderr:
                        logging.warning(f"Plotting script stderr:\n{result.stderr}")

                except (subprocess.CalledProcessError, FileNotFoundError) as e:
                    print("✗ Plotting failed.")
                    logging.error(f"Could not run plotting script: {e}")
                    if isinstance(e, subprocess.CalledProcessError):
                        logging.error(f"Plotting script stdout:\n{e.stdout}")
                        logging.error(f"Plotting script stderr:\n{e.stderr}")
            # --- End auto-plot ---

            # Show next step
            next_stage = get_next_stage(workspace_config)
            if next_stage:
                print(f"Next: ./run_manual.sh {next_stage} --workspace {workspace_name}\n")
            else:
                print("✅ All stages completed!\n")

            return 0
        else:
            print(f"\n✗ {stage_name} failed\n")
            return 1

    except Exception as e:
        print(f"\n✗ {stage_name} failed: {e}\n")
        logging.error(f"Stage {stage_name} failed", exc_info=True)
        return 1


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def cmd_setup(args, workspace_manager: WorkspaceManager) -> int:
    """Execute setup command with pipeline protection"""
    try:
        workspace_path, workspace_name = resolve_workspace(args, workspace_manager)

        # Create or load workspace
        if not workspace_path.exists():
            print(f"Creating new workspace: {workspace_name}")
            workspace_config = workspace_manager.create_workspace(
                workspace_name, args.model, args.hardware
            )
        else:
            workspace_config = workspace_manager.load_workspace(workspace_name)

            # Check if hardware or model changed
            config_changed = False
            changes = []

            if workspace_config.hardware != args.hardware:
                changes.append(f"hardware: {workspace_config.hardware} → {args.hardware}")
                config_changed = True

            if workspace_config.model != args.model:
                changes.append(f"model: {workspace_config.model} → {args.model}")
                config_changed = True

            if config_changed:
                # If --overwrite flag is set, update the workspace config and continue
                if getattr(args, "overwrite", False):
                    print("\n⚠️  Configuration changed (--overwrite mode):")
                    for change in changes:
                        print(f"   • {change}")
                    print("\n✓ Updating workspace configuration...")

                    # Update workspace config with new model/hardware
                    workspace_config = workspace_manager.create_workspace(
                        workspace_name, args.model, args.hardware, overwrite=True
                    )
                else:
                    # Without --overwrite, show error and exit
                    print("\n⚠️  Configuration mismatch detected:")
                    for change in changes:
                        print(f"   • {change}")
                    print(f"\nWorkspace '{workspace_name}' was created with different settings.")
                    print("To update configuration and regenerate from stage 1:")
                    print(
                        f"  ./run_manual.sh setup --workspace {workspace_name} --model {args.model} --hardware {args.hardware} --overwrite"
                    )
                    print("\nOr delete and recreate:")
                    print(f"  ./run_manual.sh delete --workspace {workspace_name} --confirm")
                    print(
                        f"  ./run_manual.sh all --workspace {workspace_name} --model {args.model} --hardware {args.hardware}"
                    )
                    return 1

        # Always refresh hardware.json from preset (ensures it stays in sync)
        hardware_details = workspace_manager._load_hardware_preset(args.hardware)
        hardware_file = workspace_path / "hardware.json"
        import orjson
        with open(hardware_file, "wb") as f:
            f.write(orjson.dumps(hardware_details, option=orjson.OPT_INDENT_2))

        # Prepare model configuration
        model_config = {
            "model_name": args.model,
            "batch_size": getattr(workspace_config, "batch_size", 64),
            "sequence_length": getattr(workspace_config, "sequence_length", 512),
        }
        if hasattr(args, "input_shape") and args.input_shape:
            model_config["input_shape"] = args.input_shape
        if hasattr(args, "model_class") and args.model_class:
            model_config["model_class"] = args.model_class

        # Define stage executor
        def execute_setup():
            setup_stage = SetupStage(workspace_manager, workspace_name, model_config)
            graph = setup_stage.run()
            if graph:
                print(f"✓ Graph created: {len(graph.nodes)} nodes")
                return True
            return False

        # Run with pipeline protection
        return run_stage_protected(
            "setup",
            workspace_manager,
            workspace_name,
            execute_setup,
            overwrite=getattr(args, "overwrite", False),
            preserve_pass_info=getattr(args, "skip_pass_gen", False),
        )

    except Exception as e:
        print(f"✗ Setup command failed: {e}")
        logging.error("Setup command failed", exc_info=True)
        return 1


def cmd_filter_graph(args, workspace_manager: WorkspaceManager) -> int:
    """Execute filter_graph command with pipeline protection"""
    try:
        workspace_path, workspace_name = resolve_workspace(args, workspace_manager)

        if not workspace_path.exists():
            print(f"Workspace '{workspace_name}' not found")
            return 1

        # Define stage executor
        def execute_filter_graph():
            from nettlm_dse.domain.graph import NeuralNetworkGraph

            graph = workspace_manager.load_stage_result(workspace_name, "setup", "graph.json")
            input_graph = NeuralNetworkGraph.model_validate(graph)

            filter_stage = FilterGraphStage(workspace_manager, workspace_name)
            filtered_graph = filter_stage.run(input_graph)

            print(f"✓ Filtered graph: {len(filtered_graph.nodes)} nodes")
            return True

        # Run with pipeline protection
        return run_stage_protected(
            "filter_graph",
            workspace_manager,
            workspace_name,
            execute_filter_graph,
            overwrite=getattr(args, "overwrite", False),
            preserve_pass_info=getattr(args, "skip_pass_gen", False),
        )

    except Exception as e:
        print(f"✗ Filter graph command failed: {e}")
        logging.error("Filter graph command failed", exc_info=True)
        return 1


def _print_init_lp_sm(workspace_manager: WorkspaceManager, workspace_name: str) -> None:
    """Report which initial LP-SM was generated and the seed that reproduces it."""
    import json

    lp_sm_path = workspace_manager.get_stage_path(workspace_name, "simulation") / "LP-SM.json"
    try:
        meta = json.loads(lp_sm_path.read_text(encoding="utf-8")).get("_meta", {})
    except (OSError, ValueError):
        print(f"⚠️  LP-SM.json was not generated ({lp_sm_path})")
        return
    mode = meta.get("init_lp_sm", "?")
    if mode == "random":
        print(f"✓ Initial LP-SM: random, seed {meta.get('seed')} (reproduce with --seed {meta.get('seed')})")
    else:
        print(f"✓ Initial LP-SM: {mode}")


def cmd_layer_grouping(args, workspace_manager: WorkspaceManager) -> int:
    """Execute layer_grouping command with pipeline protection"""
    try:
        workspace_path, workspace_name = resolve_workspace(args, workspace_manager)

        if not workspace_path.exists():
            print(f"Workspace '{workspace_name}' not found")
            return 1

        # Define stage executor
        def execute_layer_grouping():
            from nettlm_dse.common.utils.utils import ConfigManager
            from nettlm_dse.domain.graph import NeuralNetworkGraph

            graph = workspace_manager.load_stage_result(
                workspace_name, "filter_graph", "graph.json"
            )
            input_graph = NeuralNetworkGraph.model_validate(graph)

            workspace_config = workspace_manager.load_workspace(workspace_name)
            hardware_file = f"presets/hardware/{workspace_config.hardware}.json"
            hardware_config = ConfigManager.load_config(hardware_file)

            init_lp_sm = getattr(args, "init_lp_sm", None) or "random"
            seed = getattr(args, "seed", None)
            if seed is not None and init_lp_sm != "random":
                print(f"⚠️  --seed {seed} is ignored with --init-lp-sm {init_lp_sm}")

            empty_router_ids = getattr(args, "empty", None)

            layer_grouping_stage = LayerGroupingStage(workspace_manager, workspace_name)
            grouped_graph = layer_grouping_stage.run(
                input_graph, hardware_config, seed=seed, empty_router_ids=empty_router_ids,
                init_lp_sm=init_lp_sm,
            )

            print(f"✓ Grouped graph: {len(grouped_graph.nodes)} nodes")
            _print_init_lp_sm(workspace_manager, workspace_name)
            return True

        # Run with pipeline protection
        return run_stage_protected(
            "layer_grouping",
            workspace_manager,
            workspace_name,
            execute_layer_grouping,
            overwrite=getattr(args, "overwrite", False),
            preserve_pass_info=getattr(args, "skip_pass_gen", False),
        )

    except Exception as e:
        print(f"✗ Layer grouping command failed: {e}")
        logging.error("Layer grouping command failed", exc_info=True)
        return 1


# cmd_mapping removed - mapping is now auto-generated after Stage 3


def cmd_simulation(args, workspace_manager: WorkspaceManager) -> int:
    """Execute simulation command with pipeline protection"""
    try:
        workspace_path, workspace_name = resolve_workspace(args, workspace_manager)

        if not workspace_path.exists():
            print(f"Workspace '{workspace_name}' not found")
            return 1

        # Parse layer_groups if specified
        layer_groups = None
        if hasattr(args, "layer_groups") and args.layer_groups:
            layer_groups = [(g.strip()) for g in args.layer_groups.split(",")]

        # Get sim_mode / pass_mode
        sim_mode = getattr(args, "sim_mode", "tlm")
        pass_mode = getattr(args, "pass_mode", "external")

        # If using workspace-path (DSE mode), skip protection and run directly
        if hasattr(args, "workspace_path") and args.workspace_path:
            # Direct execution for DSE workspaces
            simulation_stage = SimulationStage(
                workspace_manager, str(workspace_path), sim_mode=sim_mode, pass_mode=pass_mode
            )
            result = simulation_stage.execute(
                layer_groups=layer_groups,
                pass_mode=pass_mode,
                skip_pass_info_generation=getattr(args, "skip_pass_gen", False),
                generate_lid_pass_info=getattr(args, "gen_lid_pass_info", False),
            )

            if not result.success:
                logging.error(f"Simulation failed: {result.message}")
                return 1

            # metrics = result.data
            # print(f"✓ Simulation completed: {metrics.get('total_simulation_time', 'N/A')}ms")
            return 0

        # Define stage executor for regular workspaces
        def execute_simulation():
            simulation_stage = SimulationStage(
                workspace_manager, workspace_name, sim_mode=sim_mode, pass_mode=pass_mode
            )
            result = simulation_stage.execute(
                layer_groups=layer_groups,
                pass_mode=pass_mode,
                skip_pass_info_generation=getattr(args, "skip_pass_gen", False),
                generate_lid_pass_info=getattr(args, "gen_lid_pass_info", False),
            )

            if not result.success:
                raise RuntimeError(result.message)

            # metrics = result.data
            # print(f"✓ Simulation completed: {metrics.get('total_simulation_time', 'N/A')}ms")
            return True

        # Run with pipeline protection for regular workspaces
        return run_stage_protected(
            "simulation",
            workspace_manager,
            workspace_name,
            execute_simulation,
            overwrite=getattr(args, "overwrite", False),
            preserve_pass_info=getattr(args, "skip_pass_gen", False),
            no_plot=getattr(args, "no_plot", False),
        )

    except Exception as e:
        print(f"✗ Simulation command failed: {e}")
        logging.error("Simulation command failed", exc_info=True)
        return 1


def cmd_all(args, workspace_manager: WorkspaceManager) -> int:
    """Execute complete pipeline: setup -> filter_graph -> layer_grouping -> simulation"""
    try:
        print("🚀 Starting complete manual pipeline...")
        print(f"   Workspace: {args.workspace}")
        print(f"   Model: {args.model}")
        print(f"   Hardware: {args.hardware}")
        print("")

        total_stages = 4
        current_stage = 0

        # Stage 1: Setup
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] 🔧 Stage 1: Setup...")
        setup_args = SimpleNamespace(
            workspace=args.workspace,
            model=args.model,
            hardware=args.hardware,
            overwrite=getattr(args, "overwrite", False),
            input_shape=getattr(args, "input_shape", None),
            model_class=getattr(args, "model_class", None),
            viz_format=getattr(args, "viz_format", "svg"),
            skip_pass_gen=getattr(args, "skip_pass_gen", False),
        )
        result = cmd_setup(setup_args, workspace_manager)
        if result != 0:
            print(f"✗ Setup failed with code {result}")
            return result
        print("✓ Setup completed successfully\n")

        # Stage 2: Filter Graph
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] 🔍 Stage 2: Filter Graph...")
        filter_args = SimpleNamespace(
            workspace=args.workspace,
            keep_operations=getattr(args, "keep_operations", None),
            skip_pass_gen=getattr(args, "skip_pass_gen", False),
        )
        result = cmd_filter_graph(filter_args, workspace_manager)
        if result != 0:
            print(f"✗ Filter Graph failed with code {result}")
            return result
        print("✓ Filter Graph completed successfully\n")

        # Stage 3: Layer Grouping
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] 📦 Stage 3: Layer Grouping...")
        grouping_args = SimpleNamespace(
            workspace=args.workspace,
            num_groups=getattr(args, "num_groups", None),
            strategy=getattr(args, "strategy", None),
            generate_subgraphs=getattr(args, "generate_subgraphs", False),
            seed=getattr(args, "seed", None),
            init_lp_sm=getattr(args, "init_lp_sm", None),
            skip_pass_gen=getattr(args, "skip_pass_gen", False),
            empty=getattr(args, "empty", None),
        )
        result = cmd_layer_grouping(grouping_args, workspace_manager)
        if result != 0:
            print(f"✗ Layer Grouping failed with code {result}")
            return result
        print("✓ Layer Grouping completed successfully\n")

        # Stage 4: Simulation (config auto-generated after Stage 3)
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] 🎯 Stage 4: Simulation...")
        # For 'all --overwrite' we must ensure pass_info is regenerated (don't preserve it even if --skip-pass-gen was passed)
        skip_pass_gen_for_sim = False if getattr(args, "overwrite", False) else getattr(args, "skip_pass_gen", False)

        simulation_args = SimpleNamespace(
            workspace=args.workspace,
            workspace_path=None,
            overwrite=getattr(args, "overwrite", False),
            scheduler_mode=getattr(args, "scheduler_mode", "fast"),
            layer_groups=getattr(args, "layer_groups", None),
            save_raw_transfers=getattr(args, "save_raw_transfers", False),
            sim_mode=getattr(args, "sim_mode", "tlm"),
            pass_mode=getattr(args, "pass_mode", "external"),
            skip_pass_gen=skip_pass_gen_for_sim,
            gen_lid_pass_info=getattr(args, "gen_lid_pass_info", False),
        )
        result = cmd_simulation(simulation_args, workspace_manager)
        if result != 0:
            print(f"✗ Simulation failed with code {result}")
            return result
        print("✓ Simulation completed successfully\n")

        # Success message
        print("🎉 Complete pipeline executed successfully!")
        print(f"   All {total_stages} stages completed for workspace '{args.workspace}'")
        print(f"   Results available in: workspaces/manual/{args.workspace}/")
        print("")
        print("📊 To view results:")
        print(f"   ./run_manual.sh status --workspace {args.workspace}")
        print(f"   cat workspaces/manual/{args.workspace}/stage_4_simulation/stage_result.json")

        return 0

    except Exception as e:
        print(f"✗ Pipeline execution failed: {e}")
        logging.error("Pipeline execution failed", exc_info=True)
        return 1


def cmd_status(args, workspace_manager: WorkspaceManager) -> int:
    """Show workspace status"""
    try:
        if args.workspace:
            # Show specific workspace status
            if not workspace_manager.get_workspace_path(args.workspace).exists():
                print(f"Workspace '{args.workspace}' not found")
                return 1

            workspace_config = workspace_manager.load_workspace(args.workspace)
            progress = workspace_config.get_progress_summary()

            print(f"Workspace: {progress['workspace']}")
            print(f"Model: {progress['model']}")
            print(f"Hardware: {progress['hardware']}")
            print(
                f"Progress: {progress['completed_stages']}/{progress['total_stages']} stages ({progress['progress_percentage']:.1f}%)"
            )
            print(f"Current Stage: {progress['current_stage']}")
            print(f"Next Stage: {progress['next_stage'] or 'All completed'}")

            if progress["completed_stage_names"]:
                print(f"Completed Stages: {', '.join(progress['completed_stage_names'])}")

        else:
            # Show all workspaces
            workspaces = workspace_manager.list_workspaces()
            if not workspaces:
                print("No workspaces found")
                return 0

            print(f"Found {len(workspaces)} workspace(s):")
            print()

            for ws in workspaces:
                print(f"• {ws['workspace']} - {ws['model']} on {ws['hardware']}")
                print(
                    f"  Progress: {ws['completed_stages']}/{ws['total_stages']} stages ({ws['progress_percentage']:.1f}%)"
                )
                print(f"  Next: {ws['next_stage'] or 'Completed'}")
                print()

        return 0

    except Exception as e:
        print(f"✗ Status command failed: {e}")
        logging.error("Status command failed", exc_info=True)
        return 1


def cmd_list(args, workspace_manager: WorkspaceManager) -> int:
    """List all workspaces"""
    try:
        workspaces = workspace_manager.list_workspaces()

        if not workspaces:
            print("No workspaces found")
            return 0

        print(f"Available workspaces ({len(workspaces)}):")
        for ws in workspaces:
            status = "✓" if ws["progress_percentage"] == 100 else "○"
            print(
                f"  {status} {ws['workspace']} - {ws['model']} on {ws['hardware']} ({ws['progress_percentage']:.0f}%)"
            )

        return 0

    except Exception as e:
        print(f"✗ List command failed: {e}")
        logging.error("List command failed", exc_info=True)
        return 1


def cmd_clean(args, workspace_manager: WorkspaceManager) -> int:
    """Clean workspace"""
    try:
        if not workspace_manager.get_workspace_path(args.workspace).exists():
            print(f"Workspace '{args.workspace}' not found")
            return 1

        from_stage = getattr(args, "from_stage", None)
        workspace_manager.clean_workspace(args.workspace, from_stage)

        stage_msg = f" from stage '{from_stage}'" if from_stage else ""
        print(f"✓ Cleaned workspace '{args.workspace}'{stage_msg}")
        return 0

    except Exception as e:
        print(f"✗ Clean command failed: {e}")
        logging.error("Clean command failed", exc_info=True)
        return 1


def cmd_delete(args, workspace_manager: WorkspaceManager) -> int:
    """Delete workspace"""
    try:
        if not args.confirm:
            print(
                f"Are you sure you want to delete workspace '{args.workspace}'? Use --confirm to proceed"
            )
            return 1

        success = workspace_manager.delete_workspace(args.workspace, confirm=True)

        if success:
            print(f"✓ Deleted workspace '{args.workspace}'")
            return 0
        else:
            print(f"✗ Failed to delete workspace '{args.workspace}'")
            return 1

    except Exception as e:
        print(f"✗ Delete command failed: {e}")
        logging.error("Delete command failed", exc_info=True)
        return 1


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser"""
    parser = argparse.ArgumentParser(
        description="Manual Mode DSE Framework - Step-by-step execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create workspace and run setup
  %(prog)s setup --model bert-block --hardware 16pe_4dram --workspace my_experiment

  # Run complete pipeline automatically (recommended)
  %(prog)s all --model bert-block --hardware 16pe_4dram --workspace my_auto_test

  # Run individual stages manually
  %(prog)s filter_graph --workspace my_experiment
  %(prog)s layer_grouping --workspace my_experiment
  %(prog)s mapping --workspace my_experiment
  %(prog)s simulation --workspace my_experiment

  # Check workspace status
  %(prog)s status --workspace my_experiment

  # List all workspaces
  %(prog)s list

  # Clean workspace from specific stage
  %(prog)s clean --workspace my_experiment --from-stage filter_graph

  # Delete workspace (with confirmation)
  %(prog)s delete --workspace my_experiment --confirm
""",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Setup command
    setup_parser = subparsers.add_parser("setup", help="Initialize workspace and generate graph")
    setup_parser.add_argument("--model", required=True, help="Model name (e.g., bert-block)")
    setup_parser.add_argument(
        "--hardware", required=True, help="Hardware configuration (e.g., 16pe_4dram)"
    )
    setup_parser.add_argument("--workspace", required=True, help="Workspace name")
    setup_parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing workspace"
    )
    setup_parser.add_argument(
        "--input-shape", type=int, nargs="+", help="Input shape (e.g., 4 128 768)"
    )
    setup_parser.add_argument("--model-class", help="Model class name for custom models")
    setup_parser.add_argument(
        "--viz-format",
        choices=["svg", "pdf", "png"],
        default="svg",
        help="Graph visualization format (default: svg)",
    )

    # All command - complete pipeline (4 stages)
    all_parser = subparsers.add_parser(
        "all",
        help="Execute complete pipeline: setup → filter_graph → layer_grouping → simulation",
    )
    all_parser.add_argument("--model", required=True, help="Model name (e.g., bert-block)")
    all_parser.add_argument(
        "--hardware", required=True, help="Hardware configuration (e.g., 16pe_4dram)"
    )
    all_parser.add_argument("--workspace", required=True, help="Workspace name")
    all_parser.add_argument("--overwrite", action="store_true", help="Overwrite existing workspace")
    all_parser.add_argument(
        "--input-shape", type=int, nargs="+", help="Input shape (e.g., 4 128 768)"
    )
    all_parser.add_argument("--model-class", help="Model class name for custom models")
    all_parser.add_argument(
        "--viz-format",
        choices=["svg", "pdf", "png"],
        default="svg",
        help="Graph visualization format (default: svg)",
    )
    all_parser.add_argument(
        "--keep-operations",
        nargs="+",
        help="Operations to keep in filter_graph stage (e.g., LINEAR MATMUL ADD)",
    )
    all_parser.add_argument(
        "--num-groups", type=int, help="Number of groups for layer_grouping stage"
    )
    all_parser.add_argument(
        "--strategy",
        choices=["output_size_balanced", "level_based", "custom"],
        help="Grouping strategy for layer_grouping stage",
    )
    all_parser.add_argument(
        "--generate-subgraphs",
        action="store_true",
        help="Generate subgraph files for each group in layer_grouping stage",
    )
    all_parser.add_argument(
        "--scheduler-mode",
        choices=["fast", "full"],
        default="fast",
        help="Scheduler mode for simulation stage: fast (single pass) or full (all passes). Default: fast",
    )
    all_parser.add_argument(
        "--layer-groups", type=str, help="Comma-separated layer groups to simulate (e.g., 0,1,2)"
    )
    all_parser.add_argument(
        "--save-raw-transfers",
        action="store_true",
        help="Save raw transfer data to separate JSON file for debugging in simulation stage",
    )
    all_parser.add_argument(
        "--sim-mode",
        choices=["tlm", "analytical", "mixed"],
        default="tlm",
        help="Simulation mode: tlm (full simulation), analytical (fast estimation), mixed (analytical + TLM validation). Default: tlm",
    )
    all_parser.add_argument(
        "--pass-mode",
        choices=["internal", "external", "compare", "i", "e", "c"],
        default="external",
        help="pass_info handling: internal/i (generate in C++), external/e (use pass_info.json only), compare/c (use pass_info.json and compare against generated). Default: external",
    )
    all_parser.add_argument(
        "--skip-pass-gen",
        action="store_true",
        help="Skip running the Stage4 pass_info generator during the simulation stage (use existing pass_info.json if present)",
    )
    all_parser.add_argument(
        "--gen-lid-pass-info",
        action="store_true",
        help="Also write stage_4_simulation/pass_info_lid.json (LID-keyed traffic; not used by tlm_sim). Off by default",
    )
    all_parser.add_argument(
        "--init-lp-sm",
        choices=INIT_LP_SM_CHOICES,
        default="random",
        help=(
            "How Stage 4 builds the initial LP-SM.json. "
            "random (default): roofline core counts, random partition_dims and core/DRAM placement "
            "from --seed; "
            "reference: the LP-SM of the NetTLMSim manual example (2025 generator, seed 42)"
        ),
    )
    all_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed for --init-lp-sm random. Default: a new seed each run. "
            "The seed used is saved in LP-SM.json (_meta.seed); pass it again to reproduce the LP-SM"
        ),
    )
    all_parser.add_argument(
        "--empty",
        choices=["c", "t", "a"],
        default=None,
        help=(
            "Set router_ids to [-1] in the generated LP-SM.json: "
            "c = compute nodes only, t = tensor nodes only, a = all nodes"
        ),
    )

    # Filter graph command
    filter_parser = subparsers.add_parser("filter_graph", help="Filter and simplify graph")
    filter_parser.add_argument("--workspace", required=True, help="Workspace name")
    filter_parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing results"
    )
    filter_parser.add_argument(
        "--keep-operations", nargs="+", help="Operations to keep (e.g., LINEAR MATMUL ADD)"
    )

    # Layer grouping command
    layer_grouping_parser = subparsers.add_parser(
        "layer_grouping", help="Group compute nodes into layers"
    )
    layer_grouping_parser.add_argument("--workspace", required=True, help="Workspace name")
    layer_grouping_parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing results"
    )
    layer_grouping_parser.add_argument("--num-groups", type=int, help="Number of groups to create")
    layer_grouping_parser.add_argument(
        "--strategy",
        choices=["output_size_balanced", "level_based", "custom"],
        help="Grouping strategy",
    )
    layer_grouping_parser.add_argument(
        "--generate-subgraphs", action="store_true", help="Generate subgraph files for each group"
    )
    layer_grouping_parser.add_argument(
        "--init-lp-sm",
        choices=INIT_LP_SM_CHOICES,
        default="random",
        help=(
            "How Stage 4 builds the initial LP-SM.json. "
            "random (default): roofline core counts, random partition_dims and core/DRAM placement "
            "from --seed; "
            "reference: the LP-SM of the NetTLMSim manual example (2025 generator, seed 42)"
        ),
    )
    layer_grouping_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed for --init-lp-sm random. Default: a new seed each run. "
            "The seed used is saved in LP-SM.json (_meta.seed); pass it again to reproduce the LP-SM"
        ),
    )
    layer_grouping_parser.add_argument(
        "--empty",
        choices=["c", "t", "a"],
        default=None,
        help=(
            "Set router_ids to [-1] in the generated LP-SM.json: "
            "c = compute nodes only, t = tensor nodes only, a = all nodes"
        ),
    )

    # Mapping command removed - config auto-generated after Stage 3

    # Simulation command (Stage 4)
    simulation_parser = subparsers.add_parser(
        "simulation", help="Generate schedules and run TLM simulation"
    )
    workspace_group = simulation_parser.add_mutually_exclusive_group(required=True)
    workspace_group.add_argument("--workspace", help="Workspace name (looks in workspaces/manual/)")
    workspace_group.add_argument("--workspace-path", help="Direct path to workspace")
    simulation_parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing results"
    )
    simulation_parser.add_argument(
        "--scheduler-mode",
        choices=["fast", "full"],
        default="fast",
        help="Scheduler mode: fast (single pass) or full (all passes). Default: fast",
    )
    simulation_parser.add_argument(
        "--layer-groups", type=str, help="Comma-separated layer groups to simulate (e.g., 0,1,2)"
    )
    simulation_parser.add_argument(
        "--save-raw-transfers",
        action="store_true",
        help="Save raw transfer data to separate JSON file for debugging",
    )
    simulation_parser.add_argument(
        "--sim-mode",
        choices=["tlm", "analytical", "mixed"],
        default="tlm",
        help="Simulation mode: tlm (full simulation), analytical (fast estimation), mixed (analytical + TLM validation). Default: tlm",
    )
    simulation_parser.add_argument(
        "--pass-mode",
        choices=["internal", "external", "compare", "i", "e", "c"],
        default="external",
        help="pass_info handling: internal/i (generate in C++), external/e (use pass_info.json only), compare/c (use pass_info.json and compare against generated). Default: external",
    )
    simulation_parser.add_argument(
        "--skip-pass-gen",
        action="store_true",
        help="Skip running the Stage4 pass_info generator; use existing pass_info.json if present (useful to avoid regenerate)",
    )
    simulation_parser.add_argument(
        "--gen-lid-pass-info",
        action="store_true",
        help="Also write stage_4_simulation/pass_info_lid.json (LID-keyed traffic; not used by tlm_sim). Off by default",
    )
    simulation_parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip post-simulation plot generation",
    )

    # Status command
    status_parser = subparsers.add_parser("status", help="Show workspace status")
    status_parser.add_argument(
        "--workspace", help="Workspace name (optional, shows all if omitted)"
    )

    # List command
    subparsers.add_parser("list", help="List all workspaces")

    # Clean command
    clean_parser = subparsers.add_parser("clean", help="Clean workspace")
    clean_parser.add_argument("--workspace", required=True, help="Workspace name")
    clean_parser.add_argument("--from-stage", help="Clean from this stage onwards")

    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete workspace")
    delete_parser.add_argument("--workspace", required=True, help="Workspace name")
    delete_parser.add_argument("--confirm", action="store_true", help="Confirm deletion")

    return parser


def main() -> int:
    """Main entry point"""
    parser = create_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Setup logging
    setup_logging(args.log_level)

    # Create WorkspaceManager once and reuse across commands
    workspace_manager = WorkspaceManager()

    # Execute command
    if args.command == "setup":
        return cmd_setup(args, workspace_manager)
    elif args.command == "all":
        return cmd_all(args, workspace_manager)
    elif args.command == "filter_graph":
        return cmd_filter_graph(args, workspace_manager)
    elif args.command == "layer_grouping":
        return cmd_layer_grouping(args, workspace_manager)
    elif args.command == "simulation":
        return cmd_simulation(args, workspace_manager)
    elif args.command == "status":
        return cmd_status(args, workspace_manager)
    elif args.command == "list":
        return cmd_list(args, workspace_manager)
    elif args.command == "clean":
        return cmd_clean(args, workspace_manager)
    elif args.command == "delete":
        return cmd_delete(args, workspace_manager)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
