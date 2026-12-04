"""
TLM Simulator Interface - C++ SystemC Simulator Integration

Cross-cutting technical service used by both Pipeline and DSE layers.
Handles execution of C++ TLM simulator and result parsing.

This module is part of the Core layer, providing technical services
without creating circular dependencies between application layers.
"""

import logging
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional


logger = logging.getLogger(__name__)

# Simulation configuration constants
SIMULATION_TIMEOUT_SECONDS = 300  # 5 minutes; override with NETTLM_SIM_TIMEOUT
SIMULATOR_PATH = "build/bin/tlm_sim"             # default: non-interleaving store
SIMULATOR_PATH_INTLV = "build/bin/tlm_sim_intlv"  # interleaving (round-robin) store variant


def simulation_timeout_seconds() -> Optional[float]:
    """Wall-clock limit for one tlm_sim run; NETTLM_SIM_TIMEOUT=<seconds> overrides it (0 = no limit)."""
    raw = os.environ.get("NETTLM_SIM_TIMEOUT", "").strip()
    if not raw:
        return SIMULATION_TIMEOUT_SECONDS
    value = float(raw)
    return value if value > 0 else None


def _resolve_simulator_path() -> str:
    """Resolve the TLM simulator binary path.

    Selection priority:
      1. DSE_TLM_BINARY      explicit path override, if set
      2. DSE_TLM_INTERLEAVING in {1,true,yes,on} -> interleaving variant
      3. default                                  -> non-interleaving build/bin/tlm_sim
    """
    explicit = os.environ.get("DSE_TLM_BINARY", "").strip()
    if explicit:
        return explicit
    flag = os.environ.get("DSE_TLM_INTERLEAVING", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return SIMULATOR_PATH_INTLV
    return SIMULATOR_PATH


def _normalize_pass_mode(pass_mode: str) -> str:
    normalized = (pass_mode or "external").lower()
    if normalized == "i":
        normalized = "internal"
    elif normalized == "e":
        normalized = "external"
    elif normalized == "c":
        normalized = "compare"
    if normalized not in {"internal", "external", "compare"}:
        raise ValueError(f"Invalid pass_mode: {pass_mode}")
    return normalized


def _find_systemc_lib() -> Optional[Path]:
    """
    Find SystemC library directory (platform-independent).

    Returns:
        Path to SystemC lib directory, or None if not found
    """
    systemc_home = Path.home() / ".dse_framework" / "systemc-2.3.3"
    if not systemc_home.exists():
        return None

    # Check platform-specific library directories
    system = platform.system().lower()
    if system == "linux":
        lib_candidates = ["lib-linux64", "lib64", "lib-linux", "lib"]
    elif system == "darwin":  # macOS
        lib_candidates = ["lib-macosx64", "lib64", "lib-macosx", "lib"]
    else:
        lib_candidates = ["lib64", "lib"]

    # Find first existing lib directory with SystemC libraries
    for lib_dir in lib_candidates:
        candidate = systemc_home / lib_dir
        if candidate.exists() and list(candidate.glob("libsystemc*")):
            return candidate

    return None


class TLMSimulator:
    """
    Execute TLM simulator and parse results.

    This class provides the interface to the C++ SystemC TLM simulator.
    It is a cross-cutting technical service used by:
    - Pipeline Layer: SimulationStage
    - DSE Layer: SimulationEngine

    Implements SimulatorInterface protocol from simulator_interface.py.
    """

    def __init__(self, workspace_manager, workspace_name: str, sim_mode: str = "tlm"):
        """
        Initialize TLM simulator.

        Args:
            workspace_manager: Workspace manager instance
            workspace_name: Name of the workspace
            sim_mode: Simulation mode ("tlm" or "analytical")
        """
        self.workspace_manager = workspace_manager
        self.workspace_name = workspace_name

        # Validate simulation mode
        if sim_mode not in ["tlm", "analytical"]:
            logger.warning(f"Invalid sim_mode: {sim_mode}, using 'tlm'")
            self.simulation_mode = "tlm"
        else:
            self.simulation_mode = sim_mode

        # Find SystemC library directory once at initialization
        self._systemc_lib = _find_systemc_lib()
        if self._systemc_lib:
            logger.debug(f"SystemC library found: {self._systemc_lib}")
        else:
            logger.warning("SystemC library not found - simulator may fail")

    def run_simulation(self, schedule_file: Path, group_id: str) -> Dict[str, Any]:
        """
        Execute TLM simulator on schedule file.

        Fail-fast: Any simulation failure immediately raises an exception.

        Args:
            schedule_file: Path to group_X_schedule.json
            group_id: Group ID (for logging)

        Returns:
            {
                "execution_time": float,  # ns
                "energy": float,          # mJ
                "area": float,            # mm²
                "success": bool
            }

        Raises:
            RuntimeError: If simulation fails, times out, or returns invalid results
        """
        logger.info(
            f"Running {'ANALYTICAL' if self.simulation_mode == 'analytical' else 'TLM'} simulation for {group_id}..."
        )

        # Find simulator binary
        simulator_path = self._find_simulator()

        # Build command with optional mode flag
        cmd = [str(simulator_path), str(schedule_file)]
        if self.simulation_mode == "analytical":
            cmd.append("--mode=analytical")
            logger.info("  Using ANALYTICAL mode for faster estimation")

        # Execute simulator with LD_LIBRARY_PATH for SystemC
        env = os.environ.copy()
        if self._systemc_lib:
            current_ld_path = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = (
                f"{self._systemc_lib}:{current_ld_path}"
                if current_ld_path
                else str(self._systemc_lib)
            )

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=simulation_timeout_seconds(),
                cwd=Path.cwd(),
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            logger.error(f"❌ Simulation timeout for {group_id} (>{e.timeout:.0f} s)")
            raise RuntimeError(
                f"Simulation timeout for {group_id}. "
                f"The simulation took longer than {e.timeout:.0f} s. On a slow machine raise the limit "
                f"with NETTLM_SIM_TIMEOUT=<seconds> (0 = no limit); otherwise this indicates "
                f"a problem with the schedule or simulator configuration."
            ) from e

        # Check return code (fail-fast)
        if result.returncode != 0:
            logger.error(f"❌ Simulation failed for {group_id}")
            logger.error(f"Return code: {result.returncode}")
            logger.error(f"stderr: {result.stderr}")
            logger.error(f"stdout: {result.stdout}")
            raise RuntimeError(
                f"Simulation failed for {group_id} with return code {result.returncode}.\n"
                f"stderr: {result.stderr}\n"
                f"This indicates an error in the C++ TLM simulator. "
                f"Check the schedule file: {schedule_file}"
            )

        # Parse output
        metrics = self._parse_simulator_output(result.stdout, group_id)
        metrics["success"] = True

        logger.info(f"✅ Simulation complete for {group_id}: {metrics['execution_time']:.2f} ns")

        return metrics

    def run_simulation_with_config(
        self,
        group_file: Path,
        config_file: Path,
        group_id: str,
        hardware_file: Path = None,
        log_dir: Path = None,
        pass_mode: str = "external",
        skip_pass_generation: bool = False,
        stats_window_ns: float = None,
    ) -> Dict[str, Any]:
        """
        Execute TLM simulator with group.json, LP-SM.json, and hardware.json.

        When sim_mode is "analytical", uses a pure Python analytical model
        instead of the C++ binary (no SystemC dependency needed).

        Fail-fast: Any simulation failure immediately raises an exception.

        Args:
            group_file: Path to group_X.json
            config_file: Path to LP-SM.json (partitions only)
            group_id: Group ID (for logging)
            hardware_file: Path to hardware.json (if None, derives from config_file)
            log_dir: Directory for log files (if None, uses simulator default)
            pass_mode: pass_info handling ("internal", "external", "compare")
            stats_window_ns: Time window (ns) for per-router port stats CSV (None = simulator default 1000, 0 = disabled)

        Returns:
            {
                "execution_time": float,  # ns
                "energy": float,          # mJ
                "area": float,            # mm²
                "cost": float,            # USD
                "success": bool
            }

        Raises:
            RuntimeError: If simulation fails, times out, or returns invalid results
        """
        logger.info(
            f"Running {'ANALYTICAL (Python)' if self.simulation_mode == 'analytical' else 'TLM'} simulation for {group_id}..."
        )
        logger.info(f"  Group file: {group_file}")
        logger.info(f"  Partition placement file: {config_file}")
        pass_mode = _normalize_pass_mode(pass_mode)
        logger.info(f"  pass_mode: {pass_mode}")
        needs_layer_inputs = pass_mode in {"internal", "compare"}
        needs_pass_info = pass_mode in {"external", "compare"}

        # Validate input files exist
        if needs_layer_inputs and not group_file.exists():
            raise FileNotFoundError(f"Group file not found: {group_file}")
        if needs_layer_inputs and not config_file.exists():
            raise FileNotFoundError(f"Partition placement file not found: {config_file}")

        # Find hardware.json (default: workspace root)
        if hardware_file is None:
            # config_file is at stage_4_simulation/LP-SM.json
            # hardware.json is at workspace root
            hardware_file = config_file.parent.parent / "hardware.json"

        if not hardware_file.exists():
            raise FileNotFoundError(f"Hardware file not found: {hardware_file}")

        logger.info(f"  Hardware file: {hardware_file}")

        # Ensure pass_info.json exists (needed for both Python analytical and C++ external mode)
        pass_info_file = config_file.parent / "pass_info.json"
        if needs_pass_info and not pass_info_file.exists():
            if not skip_pass_generation:
                try:
                    from nettlm_dse.pipeline.stages.components.stage4_pass_info_generator import (
                        Stage4PassInfoGenerator,
                    )

                    pass_info_gen = Stage4PassInfoGenerator(
                        self.workspace_manager, self.workspace_name
                    )
                    pass_info_file = pass_info_gen.generate()

                    from nettlm_dse.pipeline.stages.components.stage4_partition_info_generator import (
                        Stage4PartitionInfoGenerator,
                    )

                    partition_info_gen = Stage4PartitionInfoGenerator(
                        self.workspace_manager, self.workspace_name
                    )
                    partition_info_gen.generate()
                except Exception as exc:
                    logger.warning("pass_info generation skipped by generator: %s", exc)
            else:
                logger.info("Skipping pass_info generation as requested (pass_info.json not present)")

        # ---- Python analytical mode: bypass C++ binary entirely ----
        if self.simulation_mode == "analytical":
            return self._run_python_analytical(
                pass_info_file, hardware_file, group_id
            )

        # ---- TLM mode: run C++ binary ----
        # Find simulator binary
        simulator_path = self._find_simulator()

        # Build command: simulator <group.json> <LP-SM.json> <hardware.json> <group_id> [--pass_info=<path>] [--pass-mode=<...>] [--mode=analytical] [--log-dir=<path>]
        cmd = [str(simulator_path), str(group_file), str(config_file), str(hardware_file), group_id]
        cmd.append(f"--pass-mode={pass_mode}")

        if needs_pass_info:
            if not pass_info_file.exists():
                raise FileNotFoundError(f"pass_info.json not found: {pass_info_file}")
            cmd.append(f"--pass_info={pass_info_file}")
            logger.info(f"  pass_info file: {pass_info_file}")
        if log_dir is not None:
            cmd.append(f"--log-dir={log_dir}")
            logger.info(f"  Log directory: {log_dir}")
        if stats_window_ns is not None:
            cmd.append(f"--stats-window={stats_window_ns}")

        # Execute simulator with LD_LIBRARY_PATH for SystemC
        env = os.environ.copy()
        if self._systemc_lib:
            current_ld_path = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = (
                f"{self._systemc_lib}:{current_ld_path}"
                if current_ld_path
                else str(self._systemc_lib)
            )

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=simulation_timeout_seconds(),
                cwd=Path.cwd(),
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            logger.error(f"❌ Simulation timeout for {group_id} (>{e.timeout:.0f} s)")
            raise RuntimeError(
                f"Simulation timeout for {group_id}. "
                f"The simulation took longer than {e.timeout:.0f} s. On a slow machine raise the limit "
                f"with NETTLM_SIM_TIMEOUT=<seconds> (0 = no limit); otherwise this indicates "
                f"a problem with the group/config files or simulator configuration."
            ) from e

        # Check return code (fail-fast)
        if result.returncode != 0:
            logger.error(f"❌ Simulation failed for {group_id}")
            logger.error(f"Return code: {result.returncode}")
            logger.error(f"stderr: {result.stderr}")
            logger.error(f"stdout: {result.stdout}")
            raise RuntimeError(
                f"Simulation failed for {group_id} with return code {result.returncode}.\n"
                f"stderr: {result.stderr}\n"
                f"This indicates an error in the C++ TLM simulator. "
                f"Check the files:\n"
                f"  Group: {group_file}\n"
                f"  Partition placement: {config_file}\n"
                f"  Hardware: {hardware_file}"
            )

        # Parse output
        metrics = self._parse_simulator_output(result.stdout, group_id)
        metrics["success"] = True

        logger.info(f"✅ Simulation complete for {group_id}: {metrics['execution_time']:.2f} ns")

        return metrics

    def _run_python_analytical(
        self,
        pass_info_file: Path,
        hardware_file: Path,
        group_id: str,
    ) -> Dict[str, Any]:
        """
        Run pure Python analytical model (no C++ binary needed).

        Args:
            pass_info_file: Path to pass_info.json
            hardware_file: Path to hardware.json
            group_id: Group identifier (e.g., "layer_group_0")

        Returns:
            Metrics dict matching TLM output format
        """
        from nettlm_dse.core.evaluation.analytical_model import run_analytical_simulation

        logger.info(f"  Using Python analytical model (no C++ binary)")
        logger.info(f"  pass_info file: {pass_info_file}")

        if not pass_info_file.exists():
            raise FileNotFoundError(f"pass_info.json not found: {pass_info_file}")

        metrics = run_analytical_simulation(pass_info_file, hardware_file, group_id)

        logger.info(
            f"✅ Analytical simulation complete for {group_id}: "
            f"{metrics['execution_time']:.2f} ns"
        )

        return metrics

    def _find_simulator(self) -> Path:
        """Find TLM simulator binary (honors DSE_TLM_INTERLEAVING / DSE_TLM_BINARY)."""
        resolved = _resolve_simulator_path()
        simulator_path = Path(resolved)

        if not simulator_path.exists():
            hint = (
                " Build it with `make intlv`."
                if resolved == SIMULATOR_PATH_INTLV
                else " Please run ./build.sh first."
            )
            raise FileNotFoundError(
                f"TLM simulator not found at {resolved}.{hint}"
            )

        return simulator_path

    def _parse_simulator_output(self, output: str, group_id: str) -> Dict[str, float]:
        """
        Parse simulator stdout for metrics.

        Fail-fast: Missing or invalid metrics raise an exception.

        Expected format:
            Total simulation time: X ns
            Total energy consumption: X mJ
            Total area: X mm2

        Args:
            output: Simulator stdout
            group_id: Group ID (for error messages)

        Returns:
            {
                "execution_time": float,
                "energy": float,
                "area": float
            }

        Raises:
            RuntimeError: If required metrics are missing or invalid
        """
        metrics = {
            "execution_time": None,
            "throughput": None,
            "energy": None,
            "area": None,
            "cost": None,
            "power_efficiency": None,
        }

        for line in output.split("\n"):
            line = line.strip()

            if "simulation time:" in line.lower():
                try:
                    # Format: "Total simulation time: 111910 ns"
                    parts = line.split(":")
                    if len(parts) >= 2:
                        value_str = parts[1].strip().split()[0]
                        metrics["execution_time"] = float(value_str)
                except (ValueError, IndexError) as e:
                    raise RuntimeError(
                        f"Failed to parse execution time from simulator output for {group_id}.\n"
                        f"Line: {line}\n"
                        f"Error: {e}"
                    ) from e

            if "throughput:" in line.lower():
                try:
                    # Format: "Total simulation time: 111910 ns"
                    parts = line.split(":")
                    if len(parts) >= 2:
                        value_str = parts[1].strip().split()[0]
                        metrics["throughput"] = float(value_str)
                except (ValueError, IndexError) as e:
                    raise RuntimeError(
                        f"Failed to parse throughput from simulator output for {group_id}.\n"
                        f"Line: {line}\n"
                        f"Error: {e}"
                    ) from e
                
            elif "energy consumption:" in line.lower():
                try:
                    # Format: "Total energy consumption: 1 mJ"
                    parts = line.split(":")
                    if len(parts) >= 2:
                        value_str = parts[1].strip().split()[0]
                        metrics["energy"] = float(value_str)
                except (ValueError, IndexError) as e:
                    raise RuntimeError(
                        f"Failed to parse energy from simulator output for {group_id}.\n"
                        f"Line: {line}\n"
                        f"Error: {e}"
                    ) from e

            elif "total area:" in line.lower():
                try:
                    # Format: "Total area: 1 mm2"
                    parts = line.split(":")
                    if len(parts) >= 2:
                        value_str = parts[1].strip().split()[0]
                        metrics["area"] = float(value_str)
                except (ValueError, IndexError) as e:
                    raise RuntimeError(
                        f"Failed to parse area from simulator output for {group_id}.\n"
                        f"Line: {line}\n"
                        f"Error: {e}"
                    ) from e

            elif "monetary cost:" in line.lower():
                try:
                    # Format: "Total monetary cost: 1 USD"
                    parts = line.split(":")
                    if len(parts) >= 2:
                        value_str = parts[1].strip().split()[0]
                        metrics["cost"] = float(value_str)
                except (ValueError, IndexError) as e:
                    raise RuntimeError(
                        f"Failed to parse cost from simulator output for {group_id}.\n"
                        f"Line: {line}\n"
                        f"Error: {e}"
                    ) from e

            elif "power efficiency:" in line.lower():
                try:
                    # Format: "Power efficiency: 1 mJ/ns" or similar numeric value
                    parts = line.split(":")
                    if len(parts) >= 2:
                        value_str = parts[1].strip().split()[0]
                        metrics["power_efficiency"] = float(value_str)
                except (ValueError, IndexError) as e:
                    raise RuntimeError(
                        f"Failed to parse power efficiency from simulator output for {group_id}.\n"
                        f"Line: {line}\n"
                        f"Error: {e}"
                    ) from e

        # Validate all required metrics were found
        missing = [key for key, value in metrics.items() if value is None]
        if missing:
            raise RuntimeError(
                f"Missing required metrics from simulator output for {group_id}: {missing}\n"
                f"Simulator output:\n{output}\n\n"
                f"Expected format:\n"
                f"  Total simulation time: X ns\n"
                f"  Total throughput: X OPS\n"
                f"  Total energy consumption: X mJ\n"
                f"  Total area: X mm2\n"
                f"  Total monetary cost: X USD"
            )

        return metrics
