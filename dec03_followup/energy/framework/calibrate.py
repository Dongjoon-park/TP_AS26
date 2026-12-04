"""Maintainer tool: measure the fixed SA temperatures of framework/temperatures.json.

The DSE uses one constant (T_start, T_end) pair per objective for every run (README "SA").
This tool measures them on a workspace: it applies the baseline operators (every step
`rng.choice`, framework/baseline_sa_operators.py) to the initial LP-SM `--samples` times with fixed
seeds, simulates each neighbour and takes the uphill deltas delta+ = ln(f(neighbour) / f(initial)) > 0:

    T_start = median(delta+) / ln(1 / CHI_START)   a typical uphill move is accepted 50 % at the start
    T_end   = q10(delta+)    / ln(1 / CHI_END)     a small uphill move is accepted 1 % at the end

    cd term_project_dse
    python3 -m framework.calibrate --workspace ../workspaces/manual/TP_AS26 --samples 200 --jobs 16           # print only
    python3 -m framework.calibrate --workspace ../workspaces/manual/TP_AS26 --samples 200 --jobs 16 --write   # + store

--write replaces framework/temperatures.json and refreshes framework/manifest.json. The values can also be
edited by hand in temperatures.json (then run `python3 check_fixed_regions.py --write-manifest`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import List

_REPO = str(Path(__file__).resolve().parents[2])   # nettlm_dse lives in the repository root
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from .annealing import (TEMPERATURES_FILE, RunFailure, _jsonable, load_policy, objective_of,  # noqa: E402
                        quantile)
from .context import build_context, static_info  # noqa: E402
from .evaluator import SIMULATOR, Evaluator, SimulationError  # noqa: E402
from .operators import propose  # noqa: E402
from .validator import InvalidLPSM  # noqa: E402
from .workspace import load_workspace  # noqa: E402

PROBE_SEED = 20261124
CHI_START = 0.5
CHI_END = 0.01
END_QUANTILE = 0.10
MIN_UPHILL = 5
OBJECTIVES = ("edp", "latency", "energy")


def _probe_one(task) -> dict:
    import random
    ws_path, init_record, index, work_root, baseline_path = task
    ws = load_workspace(Path(ws_path))
    policy = load_policy(Path(baseline_path), "baseline_sa_operators")
    g0 = ws.group_lpsm(ws.init_lpsm)
    ctx = build_context(static_info(ws), iteration=0, n_iters=0, temperature=0.0, objective="edp", lpsm=g0,
                        current=init_record["result"], logs=init_record["logs"], last_candidate=None,
                        history=(), best={}, initial=init_record["result"])
    op, choices, cand, _ = propose(ws, g0, policy, ctx, random.Random(f"probe-op:{PROBE_SEED}:{index}"),
                                   random.Random(f"probe-step:{PROBE_SEED}:{index}"))
    ev = Evaluator(ws, Path(work_root) / f"sample_{index:03d}")
    try:
        res = ev.evaluate(ws.full_lpsm(cand))
    except (InvalidLPSM, SimulationError) as exc:
        raise RunFailure(f"calibration sample {index} ({op} {choices}) failed: {exc}", 4) from None
    finally:
        shutil.rmtree(ev.work, ignore_errors=True)
    r = res["result"]
    return {"index": index, "operator": op, "choices": {k: _jsonable(v) for k, v in choices.items()},
            "latency_ns": r["latency_ns"], "energy_mj": r["energy_mj"], "edp": r["edp"]}


def temperatures_from_samples(samples: List[dict], init_result: dict, objective: str) -> dict:
    f0 = objective_of(init_result, objective)
    up = sorted(d for d in (math.log(objective_of(s, objective) / f0) for s in samples) if d > 0)
    if len(up) < MIN_UPHILL:
        raise RunFailure(f"only {len(up)} of {len(samples)} samples are uphill for '{objective}' "
                         f"(need {MIN_UPHILL})", 1)
    med, q10 = statistics.median(up), quantile(up, END_QUANTILE)
    return {"t_start": med / math.log(1 / CHI_START), "t_end": q10 / math.log(1 / CHI_END),
            "uphill": len(up), "median_uphill_delta": med, "q10_uphill_delta": q10}


def main(argv=None) -> int:
    from . import integrity
    ap = argparse.ArgumentParser(description="Measure the fixed SA temperatures (maintainer tool).")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--write", action="store_true", help="store the result in framework/temperatures.json")
    ap.add_argument("--samples-out", help="also save the raw samples (JSON) here")
    a = ap.parse_args(argv)
    ws = load_workspace(Path(a.workspace))
    work = Path(tempfile.mkdtemp(prefix="tp_as26_calib_"))
    try:
        ev = Evaluator(ws, work / "initial")
        init = ev.evaluate(ws.init_lpsm)
        print(f"initial: latency {init['result']['latency_ns']:.0f} ns, energy {init['result']['energy_mj']:.6f} mJ, "
              f"EDP {init['result']['edp']:.6g}; {a.samples} baseline neighbours ...", flush=True)
        tasks = [(str(ws.root), init, i, str(work / "probe"), str(integrity.BASELINE)) for i in range(a.samples)]
        with mp.get_context("spawn").Pool(processes=a.jobs) as pool:
            samples = sorted(pool.map(_probe_one, tasks), key=lambda s: s["index"])
    except RunFailure as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.code
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result = {}
    for obj in OBJECTIVES:
        t = temperatures_from_samples(samples, init["result"], obj)
        result[obj] = {"t_start": t["t_start"], "t_end": t["t_end"]}
        print(f"{obj:8s} T_start {t['t_start']:.6g}  T_end {t['t_end']:.6g}  (uphill {t['uphill']}/{len(samples)}, "
              f"median delta+ {t['median_uphill_delta']:.4g} = {100 * math.expm1(t['median_uphill_delta']):.2f} % worse, "
              f"q10 {t['q10_uphill_delta']:.4g})")
    if a.samples_out:
        Path(a.samples_out).write_text(json.dumps({"initial": init["result"], "samples": samples}, indent=1))
    if a.write:
        doc = {
            "_doc": "Fixed SA temperatures per objective, used by every DSE run (README 2). "
                    "Measured with `python3 -m framework.calibrate`; edit only together with check_fixed_regions.py --write-manifest.",
            "objectives": result,
            "rule": {"t_start": "median(delta+) / ln(1/0.5)", "t_end": "q10(delta+) / ln(1/0.01)",
                     "delta+": "ln(f(neighbour)/f(initial)) > 0 over baseline-operator neighbours of the initial LP-SM"},
            "calibration": {"workspace": ws.root.name, "group_id": ws.group_id, "samples": len(samples),
                            "seed": PROBE_SEED, "initial_result": {k: init["result"][k] for k in ("latency_ns", "energy_mj", "edp")},
                            "tlm_sim_sha256": hashlib.sha256(SIMULATOR.read_bytes()).hexdigest(),
                            "date": time.strftime("%Y-%m-%d")},
        }
        TEMPERATURES_FILE.write_text(json.dumps(doc, indent=1) + "\n")
        integrity.write_manifest()
        print(f"wrote {TEMPERATURES_FILE} and refreshed the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
