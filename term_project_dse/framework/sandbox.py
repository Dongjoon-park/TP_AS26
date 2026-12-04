"""Runtime limits on the step functions of sa_operators.py (README "편집 규칙").

The static check (integrity.py) already rejects imports, file access and the usual escape
routes. This module adds two runtime limits that also hold if that check is bypassed:

1. `guarded_call`: while a step function runs, a Python audit hook (PEP 578) rejects every
   event that would start a process, open a file, load code or use the network. A step
   function therefore cannot run tlm_sim (or anything else) itself; the attempt fails and
   the run stops with a step error, even if the student code catches the exception.
2. `StepRandom`: the `rng` handed to the step functions offers only the drawing methods of
   random.Random (no seed / getstate / setstate) and takes no new attributes, so it cannot
   carry information from one step to the next.
"""

from __future__ import annotations

import sys
import warnings
from typing import Callable, List, Optional

# audit events (or prefixes) that a step function must not trigger
_BLOCKED_PREFIXES = (
    "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
    "os.kill", "os.killpg", "os.startfile", "pty.", "ctypes.", "socket.", "urllib.", "http.",
    "ftplib.", "smtplib.", "webbrowser.", "open", "os.open", "os.remove", "os.unlink", "os.rename",
    "os.rmdir", "os.mkdir", "os.chdir", "os.chmod", "os.chown", "os.truncate", "os.listdir",
    "os.scandir", "os.symlink", "os.link", "os.utime", "shutil.", "import", "exec", "compile",
    "code.__new__", "function.__new__", "sys._getframe", "sys.settrace", "sys.setprofile",
    "sys.addaudithook", "cpython.", "marshal.", "pickle.", "builtins.input", "glob.",
)


class _Guard:
    active = False
    violations: List[str] = []
    installed = False


def _hook(event: str, args) -> None:
    if not _Guard.active:
        return
    if event.startswith(_BLOCKED_PREFIXES):
        what = event
        if event in ("open", "os.open") and args:
            what = f"{event}({args[0]!r})"
        elif event.startswith("subprocess.") and len(args) > 1:
            what = f"{event}({args[1]!r})"
        _Guard.violations.append(what)
        raise PermissionError(f"'{what}' is not allowed inside a step function")


def _install() -> None:
    if not _Guard.installed:
        sys.addaudithook(_hook)
        _Guard.installed = True


def guarded_call(fn: Callable, *args) -> tuple:
    """fn(*args) with the guard on. Returns (value, violations); exceptions of fn propagate."""
    _install()
    _Guard.violations = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # showing a warning reads source files (blocked)
        _Guard.active = True
        try:
            value = fn(*args)
        finally:
            _Guard.active = False
    return value, list(_Guard.violations)


class StepRandom:
    """The `rng` of the step functions: random.Random's drawing methods only."""

    __slots__ = ("_r",)

    def __init__(self, r):
        self._r = r

    def random(self) -> float:
        return self._r.random()

    def uniform(self, a, b):
        return self._r.uniform(a, b)

    def randint(self, a, b):
        return self._r.randint(a, b)

    def randrange(self, start, stop=None, step=1):
        return self._r.randrange(start, stop, step)

    def choice(self, seq):
        return self._r.choice(seq)

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        return self._r.choices(population, weights, cum_weights=cum_weights, k=k)

    def sample(self, population, k):
        return self._r.sample(population, k)

    def shuffle(self, x) -> None:
        self._r.shuffle(x)

    def gauss(self, mu, sigma):
        return self._r.gauss(mu, sigma)

    def normalvariate(self, mu, sigma):
        return self._r.normalvariate(mu, sigma)

    def expovariate(self, lambd):
        return self._r.expovariate(lambd)

    def triangular(self, low=0.0, high=1.0, mode: Optional[float] = None):
        return self._r.triangular(low, high, mode)

    def betavariate(self, alpha, beta):
        return self._r.betavariate(alpha, beta)

    def lognormvariate(self, mu, sigma):
        return self._r.lognormvariate(mu, sigma)

    def __repr__(self) -> str:
        return "<step rng>"
