"""Simulated annealing on one layer group.

Acceptance: delta = ln(f(candidate) / f(current)); accept if delta <= 0, else with probability
exp(-delta / T_k) = (f(current) / f(candidate)) ** (1 / T_k).
T_k = T_start * (T_end / T_start) ** ((k - 1) / (N - 1)), k = 1 .. N.

T_start and T_end are constants per objective (framework/temperatures.json), the same for every DSE;
they were measured once with framework/calibrate.py on the course workspace.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

from .context import build_context, freeze, static_info
from .evaluator import Evaluator, SimulationError
from .operators import OPERATOR_NAMES, OPERATORS, StepError, applicable, propose
from .validator import InvalidLPSM
from .workspace import WORKSPACE_SEED, load_workspace, start_lpsm

TEMPERATURES_FILE = Path(__file__).resolve().parent / "temperatures.json"

HISTORY_COLUMNS = ["iteration", "temperature", "applicable", "operator", "choices", "latency_ns", "energy_mj", "edp",
                   "objective", "delta", "accept_prob", "accepted", "current_objective", "best_objective",
                   "sram_compute_pj", "sram_transfer_pj", "dram_pj", "noc_pj", "nop_pj", "mac_pj",
                   "overfetch", "step_time_s", "sim_s"]


class RunFailure(Exception):
    """A run stopped: invalid LP-SM, step-function error or simulator failure (message is the report)."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code

    def __reduce__(self):
        return RunFailure, (str(self), self.code)


def objective_of(result: dict, objective: str) -> float:
    return {"edp": result["edp"], "latency": result["latency_ns"], "energy": result["energy_mj"]}[objective]


def temperature(k: int, n: int, t_start: float, t_end: float) -> float:
    return t_start if n <= 1 else t_start * (t_end / t_start) ** ((k - 1) / (n - 1))


def quantile(xs: List[float], q: float) -> float:
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def load_policy(path: Path, name: str = "sa_operators"):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----- fixed temperatures ------------------------------------------------------------------
def fixed_temperatures(objective: str) -> dict:
    """(T_start, T_end) of `objective` from framework/temperatures.json (the same for every DSE)."""
    doc = json.loads(TEMPERATURES_FILE.read_text())
    t = doc["objectives"][objective]
    return {"t_start": float(t["t_start"]), "t_end": float(t["t_end"]), "source": TEMPERATURES_FILE.name,
            "calibration": doc.get("calibration", {})}


# ----- one SA run ----------------------------------------------------------------------------
def _jsonable(v):
    return list(v) if isinstance(v, tuple) else v


def _record_choices(choices: Dict[str, object]) -> Dict[str, object]:
    return {k: _jsonable(v) for k, v in choices.items()}


def run_one(task) -> dict:
    (run_idx, seed, ws_path, objective, n_iters, temp, init_record, init_logs_dir, out_dir, policy_path,
     save_lpsm, save_profiles) = task
    t_wall = time.time()
    ws = load_workspace(Path(ws_path))
    static = static_info(ws)
    policy = load_policy(Path(policy_path))
    run_dir = Path(out_dir) / f"run_{run_idx:02d}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(ws, run_dir / "work")
    tag = f"[run {run_idx} seed {seed}]"

    # initial LP-SM: seed 0 = the workspace LP-SM (already simulated by run_dse.py),
    # any other seed = a random LP-SM drawn with the seed (simulated here)
    start = start_lpsm(ws, seed)
    (run_dir / "initial_LP-SM.json").write_text(json.dumps(start, indent=1))
    if seed == WORKSPACE_SEED:
        init_result, init_logs = init_record["result"], init_record["logs"]
    else:
        try:
            res = ev.evaluate(start)
        except InvalidLPSM as exc:
            raise RunFailure(f"{tag} the random initial LP-SM is invalid (rule {exc.rule}): {exc.detail}\n"
                             f"  saved: {run_dir / 'initial_LP-SM.json'}", 2) from None
        except SimulationError as exc:
            raise RunFailure(f"{tag} simulation of the random initial LP-SM failed: {exc}", 4) from None
        init_result, init_logs = res["result"], res["logs"]
        init_logs_dir = ev.log_dir
    if (run_dir / "initial_logs").exists():
        shutil.rmtree(run_dir / "initial_logs")
    shutil.copytree(init_logs_dir, run_dir / "initial_logs")
    print(f"{tag} initial ({'workspace' if seed == WORKSPACE_SEED else 'random'} LP-SM): "
          f"lat={init_result['latency_ns']:.0f}ns E={init_result['energy_mj']:.6f}mJ "
          f"{objective}={objective_of(init_result, objective):.6g}", flush=True)

    lpsm_dir = run_dir / "lpsm"           # --save-lp-sm: iter_0000 = initial, iter_k = candidate of iteration k
    width = max(4, len(str(n_iters)))
    if save_lpsm:
        lpsm_dir.mkdir(exist_ok=True)
        (lpsm_dir / f"iter_{0:0{width}d}.json").write_text(json.dumps(start, indent=1))
    prof_dir = run_dir / "profiles"       # --save-profiles: tlm_sim logs, same numbering as lpsm/
    if save_profiles:
        prof_dir.mkdir(exist_ok=True)
        shutil.copytree(init_logs_dir, prof_dir / f"iter_{0:0{width}d}", dirs_exist_ok=True)
    op_rng = random.Random(f"op:{seed}")
    acc_rng = random.Random(f"accept:{seed}")

    cur_g = ws.group_lpsm(start)
    cur = {"result": init_result, "logs": freeze(init_logs)}
    f_cur = objective_of(cur["result"], objective)
    initial = dict(init_result, objective=f_cur)
    (run_dir / "initial_result.json").write_text(
        json.dumps(dict(initial, start="workspace" if seed == WORKSPACE_SEED else "random"), indent=1))
    best = {"iteration": 0, "objective": f_cur, "latency_ns": initial["latency_ns"],
            "energy_mj": initial["energy_mj"], "edp": initial["edp"]}
    (run_dir / "best_LP-SM.json").write_text(json.dumps(start, indent=1))
    (run_dir / "best_result.json").write_text(json.dumps(dict(best, result=initial), indent=1))
    if (run_dir / "best_logs").exists():
        shutil.rmtree(run_dir / "best_logs")
    shutil.copytree(init_logs_dir, run_dir / "best_logs")

    history: List[dict] = []
    last = None
    accepted_n = 0
    step_total = 0.0
    with open(run_dir / "history.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for k in range(1, n_iters + 1):
            T = temperature(k, n_iters, temp["t_start"], temp["t_end"])
            ctx = build_context(static, iteration=k, n_iters=n_iters, temperature=T, objective=objective,
                                lpsm=cur_g, current=dict(cur["result"], objective=f_cur), logs=cur["logs"],
                                last_candidate=last, history=tuple(history), best=best, initial=initial)
            ok = applicable(ws, cur_g)
            # a new step rng every iteration (seeded by run seed + iteration): reproducible, and no state
            # can be carried from one iteration to the next through the rng object
            step_rng = random.Random(f"step:{seed}:{k}")
            try:
                op, choices, cand_g, step_s = propose(ws, cur_g, policy, ctx, op_rng, step_rng)
            except StepError as exc:
                (run_dir / "error.txt").write_text(f"iteration {k}\n{exc}\n")
                raise RunFailure(f"{tag} iteration {k}: {exc}", 2) from None
            step_total += step_s
            cand_full = ws.full_lpsm(cand_g)
            if save_lpsm:
                (lpsm_dir / f"iter_{k:0{width}d}.json").write_text(json.dumps(cand_full, indent=1))
            try:
                res = ev.evaluate(cand_full)
            except InvalidLPSM as exc:
                (run_dir / "invalid_LP-SM.json").write_text(json.dumps(cand_full, indent=1))
                msg = (f"{tag} iteration {k}: INVALID LP-SM (rule {exc.rule})\n  {exc.detail}\n"
                       f"  operator {op} ({OPERATOR_NAMES[op]}), choices {_record_choices(choices)}\n"
                       f"  saved: {run_dir / 'invalid_LP-SM.json'}")
                (run_dir / "error.txt").write_text(msg + "\n")
                raise RunFailure(msg, 2) from None
            except SimulationError as exc:
                (run_dir / "failed_LP-SM.json").write_text(json.dumps(cand_full, indent=1))
                msg = f"{tag} iteration {k}: simulation failed ({op}): {exc}"
                (run_dir / "error.txt").write_text(msg + "\n")
                raise RunFailure(msg, 4) from None
            if save_profiles:
                shutil.copytree(ev.log_dir, prof_dir / f"iter_{k:0{width}d}", dirs_exist_ok=True)
            res["logs"] = freeze(res["logs"])
            r = res["result"]
            f_new = objective_of(r, objective)
            delta = math.log(f_new / f_cur)
            p_acc = 1.0 if delta <= 0 else math.exp(-delta / T)
            accepted = acc_rng.random() < p_acc
            if accepted:
                cur_g, cur, f_cur = cand_g, res, f_new
                accepted_n += 1
            if f_new < best["objective"]:
                best = {"iteration": k, "objective": f_new, "latency_ns": r["latency_ns"],
                        "energy_mj": r["energy_mj"], "edp": r["edp"]}
                (run_dir / "best_LP-SM.json").write_text(json.dumps(cand_full, indent=1))
                (run_dir / "best_result.json").write_text(json.dumps(dict(best, result=r), indent=1))
                shutil.rmtree(run_dir / "best_logs")
                shutil.copytree(ev.log_dir, run_dir / "best_logs")
            bd = r["energy_breakdown"]
            row = {"iteration": k, "temperature": T, "applicable": ";".join(o for o in OPERATORS if ok[o]),
                   "operator": op, "choices": _record_choices(choices),
                   "latency_ns": r["latency_ns"], "energy_mj": r["energy_mj"], "edp": r["edp"],
                   "objective": f_new, "delta": delta, "accept_prob": p_acc, "accepted": accepted,
                   "current_objective": f_cur, "best_objective": best["objective"],
                   "sram_compute_pj": bd["sram_compute_pj"], "sram_transfer_pj": bd["sram_transfer_pj"],
                   "dram_pj": bd["dram_pj"], "noc_pj": bd["noc_pj"], "nop_pj": bd["nop_pj"],
                   "mac_pj": bd["mac_pj"], "overfetch": res["check"]["overfetch"],
                   "step_time_s": step_s, "sim_s": res["sim_s"]}
            history.append(freeze(row))
            writer.writerow(dict(row, choices=json.dumps(row["choices"])))
            fh.flush()
            last = freeze({"iteration": k, "operator": op, "choices": row["choices"], "lpsm": cand_g, "result": r,
                           "logs": res["logs"], "objective": f_new, "delta": delta, "accepted": accepted})
            print(f"{tag} {k:4d}/{n_iters} {op} T={T:.2e} lat={r['latency_ns']:.0f}ns E={r['energy_mj']:.6f}mJ "
                  f"d={delta:+.4f} {'acc' if accepted else 'rej'} best={best['objective']:.6g}", flush=True)
    shutil.rmtree(ev.work, ignore_errors=True)
    f0 = initial["objective"]
    f_ws = objective_of(init_record["result"], objective)
    return {"run": run_idx, "seed": seed, "start": "workspace" if seed == WORKSPACE_SEED else "random",
            "initial_objective": f0, "best_objective": best["objective"],
            "improvement_pct": 100.0 * (f0 - best["objective"]) / f0,
            "vs_workspace_pct": 100.0 * (f_ws - best["objective"]) / f_ws, "best_iteration": best["iteration"],
            "best_latency_ns": best["latency_ns"], "best_energy_mj": best["energy_mj"], "best_edp": best["edp"],
            "accepted": accepted_n, "iterations": n_iters, "step_time_s": round(step_total, 3),
            "wall_s": round(time.time() - t_wall, 1), "dir": str(run_dir)}
