"""Checks that only the edit regions of sa_operators.py changed and that they follow the rules.

Fixed text = sa_operators.py with the inside of every edit region removed (the marker lines
stay), after CRLF -> LF and stripping trailing spaces.  Its hash must equal the hash of the
pristine copy (framework/baseline_sa_operators.py), so the edit regions may grow or shrink freely
while any change outside them, a moved marker or an added marker pair is detected.  The other
framework files are compared whole-file against manifest.json.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from .operators import STEP_FUNCTIONS

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
BASELINE = PKG / "baseline_sa_operators.py"
MANIFEST = PKG / "manifest.json"
FRAMEWORK_FILES = ["run_dse.py", "check_fixed_regions.py", "framework/__init__.py", "framework/annealing.py",
                   "framework/calibrate.py", "framework/context.py", "framework/evaluator.py", "framework/figures.py",
                   "framework/integrity.py", "framework/operators.py", "framework/sandbox.py", "framework/validator.py",
                   "framework/workspace.py", "framework/baseline_sa_operators.py", "framework/temperatures.json"]

HELPERS = "helpers"
LABELS = list(STEP_FUNCTIONS) + [HELPERS]
RESERVED_NAMES = set(STEP_FUNCTIONS.values()) | {"math", "Counter", "defaultdict", "fmean", "mean", "median",
                                                  "pstdev", "quantiles", "stdev"}
MARKER = re.compile(r"^(\s*)# EDIT CODE (BELOW|ABOVE) \[([0-9]-[0-9]|helpers)\]\s*$")
BANNED_CALLS = {"open", "exec", "eval", "compile", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "super"}
# attributes of frames, generators, coroutines, tracebacks and code objects: they lead to the
# framework's own variables (e.g. the simulator runner)
BANNED_ATTR_PREFIXES = ("_", "f_", "gi_", "cr_", "ag_", "tb_", "co_")


def _lines(text: str) -> List[str]:
    return [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]


def regions(text: str) -> Tuple[Dict[str, Tuple[int, int]], List[str]]:
    """label -> (BELOW line, ABOVE line), 1-based; plus marker problems."""
    found: Dict[str, Tuple[int, int]] = {}
    problems: List[str] = []
    open_label, open_line = None, 0
    for no, line in enumerate(_lines(text), 1):
        if not line.lstrip().startswith("# EDIT CODE"):
            continue
        m = MARKER.match(line)
        if not m:
            problems.append(f"line {no}: malformed marker line: {line.strip()!r}")
            continue
        kind, label = m.group(2), m.group(3)
        if kind == "BELOW":
            if open_label:
                problems.append(f"line {no}: [{label}] opens inside [{open_label}] (line {open_line})")
            open_label, open_line = label, no
        else:
            if open_label != label:
                problems.append(f"line {no}: EDIT CODE ABOVE [{label}] without a matching BELOW")
            elif label in found:
                problems.append(f"line {no}: edit region [{label}] appears twice")
            else:
                found[label] = (open_line, no)
            open_label = None
    if open_label:
        problems.append(f"line {open_line}: edit region [{open_label}] is never closed")
    missing = [lab for lab in LABELS if lab not in found]
    if missing:
        problems.append("missing edit regions: " + ", ".join(missing))
    extra = [lab for lab in found if lab not in LABELS]
    if extra:
        problems.append("unknown edit regions: " + ", ".join(extra))
    return found, problems


def fixed_text(text: str) -> str:
    found, _ = regions(text)
    inside = {n for b, a in found.values() for n in range(b + 1, a)}
    lines = [line for no, line in enumerate(_lines(text), 1) if no not in inside]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def sha256(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


def _root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _locals(fn) -> set:
    """Names bound inside fn: arguments, assigned names, nested def/class names."""
    local = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            local.add(sub.id)
        elif isinstance(sub, ast.arg):
            local.add(sub.arg)
        elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)) and sub is not fn:
            local.add(sub.name)
    return local


def _is_constant(node) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant)
    if isinstance(node, ast.Tuple):
        return all(_is_constant(e) for e in node.elts)
    return False


def _check_nodes(fn, lo: int, hi: int, label: str, problems: List[str]) -> None:
    """Edit-region rules for the parts of `fn` on lines lo < line < hi."""
    local = _locals(fn)
    # arguments that hold framework objects: never assign into them (they are read-only anyway)
    protected = ({"ctx", "rng", "candidates"} if label == HELPERS
                 else {a.arg for a in fn.args.args + fn.args.kwonlyargs})
    for sub in ast.walk(fn):
        line = getattr(sub, "lineno", None)
        if line is None or not (lo < line < hi):
            continue
        where = f"line {line} [{label}]"
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            problems.append(f"{where}: import is not allowed")
        elif isinstance(sub, (ast.Global, ast.Nonlocal)):
            problems.append(f"{where}: global/nonlocal is not allowed")
        elif isinstance(sub, ast.Name) and (sub.id in BANNED_CALLS or sub.id.startswith("__")):
            problems.append(f"{where}: name '{sub.id}' is not allowed")
        elif isinstance(sub, ast.Attribute) and sub.attr.startswith(BANNED_ATTR_PREFIXES):
            problems.append(f"{where}: attribute '.{sub.attr}' is not allowed")
        elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            problems.append(f"{where}: assigning to an attribute ('.{sub.attr} = ...') is not allowed "
                            "(ctx and rng are read-only; keep your data in local variables)")
        elif isinstance(sub, ast.Subscript) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            root = _root_name(sub)
            if root in protected:
                problems.append(f"{where}: item assignment into the argument '{root}' is not allowed "
                                "(read-only; copy it into a local variable first, e.g. ctx.mutable(...))")
            elif root is None or root not in local:
                problems.append(f"{where}: item assignment into '{root or 'an expression'}', which is not a "
                                "local variable of the function")


def _check_helper(fn: ast.FunctionDef, b: int, a: int, problems: List[str]) -> None:
    where = f"line {fn.lineno} [{HELPERS}]"
    if fn.name in RESERVED_NAMES or fn.name.startswith("__"):
        problems.append(f"{where}: helper name '{fn.name}' is reserved (step function or import name)")
    if fn.decorator_list:
        problems.append(f"{where}: decorators are not allowed on helper functions")
    defaults = list(fn.args.defaults) + [d for d in fn.args.kw_defaults if d is not None]
    if not all(_is_constant(d) for d in defaults):
        problems.append(f"{where}: default values of '{fn.name}' must be constants "
                        "(number, string, None or a tuple of them)")
    if fn.end_lineno >= a:
        problems.append(f"{where}: helper '{fn.name}' must end before the EDIT CODE ABOVE [{HELPERS}] line")
    _check_nodes(fn, b, a, HELPERS, problems)


def _ast_problems(text: str, found: Dict[str, Tuple[int, int]]) -> List[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: syntax error: {exc.msg}"]
    problems: List[str] = []

    def region_of(lineno):
        for lab, (b, a) in found.items():
            if b < lineno < a:
                return lab
        return None

    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    helper_names = []
    for node in tree.body:
        lab = region_of(node.lineno)
        if lab == HELPERS:
            if isinstance(node, ast.FunctionDef):
                helper_names.append(node.name)
                _check_helper(node, *found[HELPERS], problems)
            elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                      and isinstance(node.value.value, str)):
                problems.append(f"line {node.lineno} [{HELPERS}]: only def statements are allowed here "
                                "(no module-level variables, classes or imports)")
        elif lab:
            problems.append(f"line {node.lineno}: code at module level inside edit region [{lab}] "
                            "(check the indentation: edit-region code must stay inside its function)")
    dup = sorted({n for n in helper_names if helper_names.count(n) > 1})
    if dup:
        problems.append(f"[{HELPERS}]: helper functions defined twice: {', '.join(dup)}")
    for lab in STEP_FUNCTIONS:
        b, a = found[lab]
        fn = funcs.get(STEP_FUNCTIONS[lab])
        if fn is None or not (fn.lineno < b and fn.end_lineno <= a):
            problems.append(f"edit region [{lab}] (lines {b}-{a}) is not inside {STEP_FUNCTIONS[lab]}()")
            continue
        _check_nodes(fn, b, a, lab, problems)
    return problems


def check(path: Path, frameworks: bool = True) -> List[str]:
    """All problems of `path` (empty = OK)."""
    text = Path(path).read_text()
    found, problems = regions(text)
    if problems:
        return problems
    base = fixed_text(BASELINE.read_text())
    mine = fixed_text(text)
    if sha256(mine) != sha256(base):
        diff = list(difflib.unified_diff(base.splitlines(), mine.splitlines(), "baseline (fixed part)",
                                         f"{Path(path).name} (fixed part)", lineterm="", n=1))
        problems.append("code outside the edit regions differs from the baseline "
                        "(python check_fixed_regions.py --repair restores it):\n      "
                        + "\n      ".join(diff[:40]) + ("\n      ..." if len(diff) > 40 else ""))
    problems += _ast_problems(text, found)
    if frameworks and MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        for rel, digest in manifest.get("files", {}).items():
            f = ROOT / rel
            if not f.exists() or sha256(f.read_text()) != digest:
                problems.append(f"framework file {rel} was modified (restore it from the original package)")
        if sha256(base) != manifest.get("baseline_fixed_sha256"):
            problems.append("framework/baseline_sa_operators.py was modified")
    return problems


def repair(path: Path) -> str:
    """Baseline file with the student's edit-region bodies put back (by label)."""
    text = Path(path).read_text()
    found, problems = regions(text)
    if problems:
        raise ValueError("cannot repair, fix the marker lines first:\n  " + "\n  ".join(problems))
    mine = _lines(text)
    out: List[str] = []
    base = _lines(BASELINE.read_text())
    base_found, _ = regions(BASELINE.read_text())
    skip_until = 0
    for no, line in enumerate(base, 1):
        if no < skip_until:
            continue
        out.append(line)
        for lab, (b, a) in base_found.items():
            if no == b:
                sb, sa = found[lab]
                out.extend(mine[sb:sa - 1])
                skip_until = a
    while out and not out[-1]:
        out.pop()
    return "\n".join(out) + "\n"


def write_manifest() -> None:
    files = {rel: sha256((ROOT / rel).read_text()) for rel in FRAMEWORK_FILES}
    MANIFEST.write_text(json.dumps({"baseline_fixed_sha256": sha256(fixed_text(BASELINE.read_text())),
                                    "files": files}, indent=1) + "\n")
