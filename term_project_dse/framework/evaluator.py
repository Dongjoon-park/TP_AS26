"""One LP-SM -> pass_info (Python generator) -> tlm_sim (external pass mode) -> result + logs.

This is the same path as run_manual.sh stage 4, so a result here equals the run_manual result
of the same LP-SM.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

from nettlm_dse.pipeline.stages.components.simulation_runner import (
    _find_systemc_lib, simulation_timeout_seconds)
from nettlm_dse.pipeline.stages.components.stage4_pass_info_generator import (
    LPSMPlacementError, Stage4PassInfoGenerator)

from .validator import InvalidLPSM, check_conservation, check_structure
from .workspace import Workspace

REPO = Path(__file__).resolve().parents[2]
SIMULATOR = REPO / "build" / "bin" / "tlm_sim"

# The log files handed to sa_operators.py (ctx.logs), keyed by their path inside the log dir.
LOG_FILES = ("execution_time.csv", "allocation.csv", "flowID.csv", "link_load.csv",
             "dram_access.csv", "sa_fail.csv", "sa_fail_by_port.csv")
PORT_STATS_DIR = "router/port_stats"

logging.getLogger("nettlm_dse").setLevel(logging.CRITICAL)  # R6 replaces the generator's own traffic log


class SimulationError(Exception):
    pass


class _WorkspaceView:
    """Duck-typed WorkspaceManager for Stage4PassInfoGenerator: stage 3 read-only, own stage 4 dir."""

    def __init__(self, stage3: Path, work: Path):
        self.stage3, self.work = stage3, work

    def get_stage_path(self, name, stage):
        return self.stage3 if stage == "layer_grouping" else self.work / "stage_4_simulation"

    def get_workspace_path(self, name):
        return self.work


def _number(v: str):
    if v in ("", "NA"):
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def read_logs(log_dir: Path) -> Dict[str, list]:
    """Every handed-over CSV as a list of row dicts (numbers converted), key = file path in log_dir."""
    logs: Dict[str, list] = {}
    files = [log_dir / f for f in LOG_FILES]
    files += sorted((log_dir / PORT_STATS_DIR).glob("*.csv"),
                    key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    for path in files:
        if not path.exists():
            continue
        with open(path, newline="") as fh:
            logs[str(path.relative_to(log_dir))] = [{k: _number(v) for k, v in row.items()}
                                                   for row in csv.DictReader(fh)]
    return logs


_RX = {
    "latency_ns": re.compile(r"Total simulation time:\s*([0-9.eE+-]+)\s*ns"),
    "energy_mj": re.compile(r"Total energy consumption:\s*([0-9.eE+-]+)\s*mJ"),
    "sram": re.compile(r"^\s*SRAM:\s*\S+.*\[rd=([0-9.eE+-]+) @([0-9.eE+-]+), wr=([0-9.eE+-]+) @([0-9.eE+-]+)\]", re.M),
    "sram_split": re.compile(r"SRAM compute:\s*rd=([0-9.eE+-]+), wr=([0-9.eE+-]+)"),
    "dram": re.compile(r"^\s*DRAM:\s*\S+.*\[rd=([0-9.eE+-]+) @([0-9.eE+-]+), wr=([0-9.eE+-]+) @([0-9.eE+-]+)\]", re.M),
    "noc": re.compile(r"noc_hops=([0-9.eE+-]+) @([0-9.eE+-]+), nop_hops=([0-9.eE+-]+) @([0-9.eE+-]+)"),
    "mac": re.compile(r"\[cnt=([0-9.eE+-]+) @([0-9.eE+-]+)\]"),
}


def parse_stdout(text: str) -> dict:
    def grab(key):
        m = _RX[key].search(text)
        if not m:
            raise SimulationError(f"tlm_sim output has no '{key}' line")
        return [float(x) for x in m.groups()]

    latency, = grab("latency_ns")
    energy, = grab("energy_mj")
    s_rd, e_rd, s_wr, e_wr = grab("sram")
    m = _RX["sram_split"].search(text)
    c_rd, c_wr = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    d_rd, e_drd, d_wr, e_dwr = grab("dram")
    noc, e_noc, nop, e_nop = grab("noc")
    mac, e_mac = grab("mac")
    bd = {
        "sram_compute_pj": c_rd * e_rd + c_wr * e_wr,
        "sram_transfer_pj": (s_rd - c_rd) * e_rd + (s_wr - c_wr) * e_wr,
        "dram_pj": d_rd * e_drd + d_wr * e_dwr,
        "noc_pj": noc * e_noc,
        "nop_pj": nop * e_nop,
        "mac_pj": mac * e_mac,
        "sram_compute_reads": c_rd, "sram_compute_writes": c_wr,
        "sram_transfer_reads": s_rd - c_rd, "sram_transfer_writes": s_wr - c_wr,
        "dram_reads": d_rd, "dram_writes": d_wr,
        "noc_hops": noc, "nop_hops": nop, "macs": mac,
    }
    return {"latency_ns": latency, "energy_mj": energy, "edp": latency * energy, "energy_breakdown": bd}


class Evaluator:
    """Evaluates LP-SMs in its own work dir (one Evaluator per process)."""

    def __init__(self, ws: Workspace, work: Path):
        self.ws = ws
        self.work = Path(work)
        self.stage4 = self.work / "stage_4_simulation"
        self.stage4.mkdir(parents=True, exist_ok=True)
        shutil.copy(ws.hardware_file, self.work / "hardware.json")
        self.log_dir = self.stage4 / "logs" / ws.group_id
        self.env = dict(os.environ, SDL_LOG_SILENT="1", SDL_BUF_LOG="0")
        lib = _find_systemc_lib()
        if lib:
            self.env["LD_LIBRARY_PATH"] = f"{lib}:{self.env.get('LD_LIBRARY_PATH', '')}"
        if not SIMULATOR.exists():
            raise SimulationError(f"tlm_sim not found at {SIMULATOR}")

    def evaluate(self, lpsm_full: dict, keep_logs: Optional[Path] = None) -> dict:
        """Validate, simulate and return {"result", "logs", "check", "sim_s"}; raises InvalidLPSM / SimulationError."""
        check_structure(self.ws, lpsm_full)
        lpsm_path = self.stage4 / "LP-SM.json"
        lpsm_path.write_text(json.dumps(lpsm_full, indent=1))
        try:
            Stage4PassInfoGenerator(_WorkspaceView(self.ws.stage3_dir, self.work), "tp_as26").generate()
        except LPSMPlacementError as exc:
            raise InvalidLPSM("R6", str(exc)) from None
        pass_group = json.loads((self.stage4 / "pass_info.json").read_text())[self.ws.group_id]
        check = check_conservation(self.ws, self.ws.group_lpsm(lpsm_full), pass_group)

        if self.log_dir.exists():
            shutil.rmtree(self.log_dir)
        self.log_dir.mkdir(parents=True)
        cmd = [str(SIMULATOR), str(self.ws.lg_file), str(lpsm_path), str(self.work / "hardware.json"),
               self.ws.group_id, "--pass-mode=external", f"--pass_info={self.stage4 / 'pass_info.json'}",
               f"--log-dir={self.log_dir}/"]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=self.env,
                                  timeout=simulation_timeout_seconds(), cwd=self.work)
        except subprocess.TimeoutExpired as exc:
            raise SimulationError(f"tlm_sim timed out after {exc.timeout:.0f} s "
                                  "(raise the limit with NETTLM_SIM_TIMEOUT=<seconds>)") from None
        sim_s = time.perf_counter() - t0
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:])
            raise SimulationError(f"tlm_sim exited with {proc.returncode}:\n{tail}")
        result = parse_stdout(proc.stdout)
        logs = read_logs(self.log_dir)
        if keep_logs is not None:
            if keep_logs.exists():
                shutil.rmtree(keep_logs)
            shutil.copytree(self.log_dir, keep_logs)
        return {"result": result, "logs": logs, "check": check, "sim_s": sim_s}
