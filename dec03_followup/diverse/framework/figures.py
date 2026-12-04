"""Figures of a finished DSE (PNG, written to <out>/figures/).

run_dse.py draws them at the end of a DSE. To draw them again:
    cd term_project_dse && python3 -m framework.figures <out dir>

  convergence.png          best-so-far objective (relative to the workspace LP-SM) per iteration,
                           from each run's initial LP-SM at iteration 0 (seed 0 = workspace LP-SM,
                           other seeds = random LP-SM): mean and min-max band over the runs, and the best run
  operator_selection.png   share of iterations per operator, with the expected share (uniform
                           over the operators applicable at each iteration)
  operator_acceptance.png  per operator: accepted with delta <= 0, accepted uphill (delta > 0), rejected
  operator_improvement.png per operator: mean objective improvement of an accepted move
                           (all accepted moves, and accepted moves with delta < 0)
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import textwrap
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .operators import OPERATOR_NAMES, OPERATORS  # noqa: E402

# colors (reference categorical palette, light surface)
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
CONTEXT = "#bdbcb6"      # individual runs (context lines), rejected moves
BLUE = "#2a78d6"         # primary series
ORANGE = "#eb6834"       # highlighted series / uphill moves
OBJ_LABEL = {"edp": "EDP (ns x mJ)", "latency": "latency (ns)", "energy": "energy (mJ)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def _num(v):
    if v in ("", None):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def load(out: Path) -> dict:
    config = json.loads((out / "config.json").read_text())
    runs = []
    for d in sorted(out.glob("run_*_seed*")):
        f = d / "history.csv"
        if not f.exists():
            continue
        with open(f) as fh:
            rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(fh)]
        if rows:
            run_no = int(d.name.split("_")[1])
            seed = int(d.name.split("seed")[1])
            init = d / "initial_result.json"
            f_init = json.loads(init.read_text())["objective"] if init.exists() else None
            runs.append({"run": run_no, "seed": seed, "rows": rows, "initial_objective": f_init})
    return {"config": config, "runs": runs}


def _improvement_pct(delta: float) -> float:
    """Objective improvement (%) of a move relative to the current LP-SM: delta = ln(f_new / f_cur)."""
    return (1.0 - math.exp(delta)) * 100.0


def _op_ticks(ax, ops):
    ax.set_xticks(range(len(ops)))
    ax.set_xticklabels([f"{op}\n" + textwrap.fill(OPERATOR_NAMES[op], 16) for op in ops])
    ax.grid(axis="x", visible=False)


def convergence(data: dict, path: Path) -> None:
    cfg, runs = data["config"], data["runs"]
    f0 = _workspace_objective(cfg)
    n_iters = max(len(r["rows"]) for r in runs)
    best_run = min(runs, key=lambda r: r["rows"][-1]["best_objective"])
    ks = list(range(n_iters + 1))

    def best_so_far(r):
        start = r["initial_objective"] if r["initial_objective"] is not None else f0
        vals = [start / f0] + [row["best_objective"] / f0 for row in r["rows"]]
        return vals + [vals[-1]] * (n_iters + 1 - len(vals))

    series = {id(r): best_so_far(r) for r in runs}
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=0)
    handles = []
    if len(runs) > 1:
        cols = list(zip(*series.values()))
        lo, hi = [min(c) for c in cols], [max(c) for c in cols]
        mean = [statistics.fmean(c) for c in cols]
        ax.fill_between(ks, lo, hi, step="post", color=BLUE, alpha=0.18, lw=0, zorder=1)
        ax.plot(ks, mean, color=BLUE, lw=2.0, drawstyle="steps-post", zorder=3)
        handles.append(matplotlib.patches.Patch(color=BLUE, alpha=0.18, lw=0, label=f"min-max of {len(runs)} runs"))
        handles.append(plt.Line2D([], [], color=BLUE, lw=2.0, label=f"mean of {len(runs)} runs"))
    final = series[id(best_run)][-1]
    ax.plot(ks, series[id(best_run)], color=ORANGE, lw=1.6, drawstyle="steps-post", zorder=4)
    handles.append(plt.Line2D([], [], color=ORANGE, lw=1.6,
                              label=f"best run: run {best_run['run']} (seed {best_run['seed']}), "
                                    f"{abs(1 - final) * 100:.1f} % {'better' if final <= 1 else 'worse'} "
                                    f"than the workspace LP-SM"))
    ax.legend(handles=handles, loc="upper right")
    obj = OBJ_LABEL.get(cfg["objective"], cfg["objective"])
    ax.set_ylabel(f"best so far / workspace LP-SM\n{obj}")
    ax.set_xlabel("iteration")
    ax.set_xlim(0, n_iters)
    ax.set_title(f"Convergence: {cfg['objective']}, {len(runs)} run(s) x {n_iters} iterations "
                 f"(workspace LP-SM {f0:.6g})", loc="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _workspace_objective(cfg: dict) -> float:
    r = cfg.get("workspace_result") or cfg["initial_result"]   # initial_result: outputs before 2026-11-26
    return {"edp": r["edp"], "latency": r["latency_ns"], "energy": r["energy_mj"]}[cfg["objective"]]


def _all_rows(data: dict) -> List[dict]:
    return [row for r in data["runs"] for row in r["rows"]]


def operator_selection(data: dict, path: Path) -> None:
    rows = _all_rows(data)
    n = len(rows)
    count = {op: sum(1 for r in rows if r["operator"] == op) for op in OPERATORS}
    expected = None
    if rows and isinstance(rows[0].get("applicable"), str):
        expected = {op: 0.0 for op in OPERATORS}
        for r in rows:
            ok = [op for op in r["applicable"].split(";") if op]
            for op in ok:
                expected[op] += 1.0 / len(ok)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
    x = range(len(OPERATORS))
    share = [100.0 * count[op] / n for op in OPERATORS]
    ax.bar(x, share, width=0.6, color=BLUE, edgecolor=SURFACE, linewidth=1)
    exp = [100.0 * expected[op] / n for op in OPERATORS] if expected is not None else share
    if expected is not None:
        ax.scatter(list(x), exp, marker="_", s=900, linewidths=2, color=INK, zorder=3,
                   label="expected: uniform over the applicable operators")
        ax.legend(loc="upper right")
    for i, op in enumerate(OPERATORS):
        ax.annotate(f"{share[i]:.1f} % (n={count[op]})", (i, max(share[i], exp[i])), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", color=INK2, fontsize=8)
    _op_ticks(ax, OPERATORS)
    ax.set_ylim(0, max(share + exp + [1]) * 1.35)
    ax.set_ylabel("share of iterations (%)")
    ax.set_title(f"Operator selection ({n} iterations, {len(data['runs'])} run(s))", loc="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def operator_acceptance(data: dict, path: Path) -> None:
    rows = _all_rows(data)
    parts = {"acc_down": [], "acc_up": [], "rej": [], "n": []}
    for op in OPERATORS:
        rs = [r for r in rows if r["operator"] == op]
        n = len(rs)
        down = sum(1 for r in rs if r["accepted"] and r["delta"] <= 0)
        up = sum(1 for r in rs if r["accepted"] and r["delta"] > 0)
        parts["n"].append(n)
        for k, v in (("acc_down", down), ("acc_up", up), ("rej", n - down - up)):
            parts[k].append(100.0 * v / n if n else 0.0)
    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
    x = list(range(len(OPERATORS)))
    bottom = [0.0] * len(x)
    spec = [("acc_down", BLUE, "accepted, delta <= 0 (not worse)"),
            ("acc_up", ORANGE, "accepted, delta > 0 (uphill)"),
            ("rej", CONTEXT, "rejected")]
    for key, color, label in spec:
        vals = parts[key]
        ax.bar(x, vals, bottom=bottom, width=0.6, color=color, edgecolor=SURFACE, linewidth=1.5, label=label)
        for i, v in enumerate(vals):
            if v >= 7:
                ax.text(i, bottom[i] + v / 2, f"{v:.0f} %", ha="center", va="center", fontsize=8,
                        color=SURFACE if key != "rej" else INK)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, n in enumerate(parts["n"]):
        ax.annotate(f"n={n}", (i, 100), xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", color=INK2, fontsize=8)
    _op_ticks(ax, OPERATORS)
    ax.set_ylim(0, 112)
    ax.set_ylabel("share of the operator's iterations (%)")
    ax.set_title("Accept / reject per operator", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def operator_improvement(data: dict, path: Path) -> None:
    rows = _all_rows(data)
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.2), constrained_layout=True, sharex=True)
    subsets = [("(a) all accepted moves", lambda r: r["accepted"]),
               ("(b) accepted moves with delta < 0 (improving only)", lambda r: r["accepted"] and r["delta"] < 0)]
    for ax, (title, keep) in zip(axes, subsets):
        means, errs, ns = [], [], []
        for op in OPERATORS:
            imp = [_improvement_pct(r["delta"]) for r in rows if r["operator"] == op and keep(r)]
            ns.append(len(imp))
            means.append(statistics.fmean(imp) if imp else 0.0)
            errs.append(statistics.stdev(imp) / math.sqrt(len(imp)) if len(imp) > 1 else 0.0)
        x = list(range(len(OPERATORS)))
        ax.bar(x, means, width=0.6, color=BLUE, edgecolor=SURFACE, linewidth=1)
        ax.errorbar(x, means, yerr=errs, fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
        ax.axhline(0, color=INK2, lw=0.8)
        top = max([m + e for m, e in zip(means, errs)] + [0.1])
        for i in x:
            label = f"{means[i]:+.2f} %\n(n={ns[i]})" if ns[i] else "n=0"
            y = max(means[i] + errs[i], 0)
            ax.annotate(label, (i, y), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", color=INK2, fontsize=8)
        low = min([m - e for m, e in zip(means, errs)] + [0])
        ax.set_ylim(min(low * 1.3, 0), top * 1.45)
        _op_ticks(ax, OPERATORS)
        ax.set_title(title, loc="left")
        ax.set_ylabel("improvement (%), mean +/- SE")
    fig.suptitle("Mean objective improvement of an accepted move: (1 - f_new / f_current) x 100",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


FIGURES = {"convergence.png": convergence, "operator_selection.png": operator_selection,
           "operator_acceptance.png": operator_acceptance, "operator_improvement.png": operator_improvement}


def make_all(out: Path) -> Dict[str, Path]:
    out = Path(out)
    data = load(out)
    if not data["runs"]:
        raise ValueError(f"no run_*/history.csv in {out}")
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    written = {}
    for name, fn in FIGURES.items():
        fn(data, fig_dir / name)
        written[name] = fig_dir / name
    return written


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -m framework.figures <DSE out dir>")
    for p in make_all(Path(sys.argv[1])).values():
        print(p)
