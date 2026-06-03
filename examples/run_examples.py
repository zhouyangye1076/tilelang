#!/usr/bin/env python3
"""TileLang Example Runner.

Thin wrapper around ``maint/scripts/regression_all.py``: it discovers every
``examples/**/regression_*.py`` driver, runs each one, and prints a consolidated
performance table.

Unsupported categories (FP8 / FP4 / warp-specialize / minference) are skipped
automatically. Override the skip list with the ``TL_SKIP_CATEGORIES`` env var
(comma-separated), or emit machine-readable results with
``TL_PERF_REGRESSION_FORMAT=json``.

Usage::

    python run_examples.py
"""

import sys
from pathlib import Path

# Make the repo root importable so we can reach ``maint.scripts.*``.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from maint.scripts.regression_all import regression_all


def main() -> None:
    regression_all()


if __name__ == "__main__":
    main()
