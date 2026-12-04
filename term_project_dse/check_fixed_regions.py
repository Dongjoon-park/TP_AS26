#!/usr/bin/env python3
"""Check sa_operators.py (run_dse.py runs the same check before every DSE).

usage: python3 check_fixed_regions.py            check sa_operators.py
       python3 check_fixed_regions.py --repair   restore everything outside the edit regions
                                                 (your edit-region code is kept; old file -> sa_operators.py.bak)
"""

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from framework import integrity  # noqa: E402

TARGET = HERE / "sa_operators.py"


def main():
    if "--write-manifest" in sys.argv:  # package maintainers only
        integrity.write_manifest()
        print(f"wrote {integrity.MANIFEST}")
        return 0
    if "--repair" in sys.argv:
        try:
            text = integrity.repair(TARGET)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return 1
        shutil.copy(TARGET, TARGET.with_suffix(".py.bak"))
        TARGET.write_text(text)
        print(f"restored the fixed part of {TARGET.name} (previous file: {TARGET.name}.bak)")
    problems = integrity.check(TARGET)
    if problems:
        print(f"{TARGET.name}: {len(problems)} problem(s)\n  - " + "\n  - ".join(problems))
        return 3
    print(f"{TARGET.name}: OK (only the edit regions differ from the baseline)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
