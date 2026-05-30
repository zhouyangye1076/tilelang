#!/usr/bin/env python3
"""TileLang Example Runner — runs existing test_*.py and regression_*.py scripts.

Walk ``tilelang/examples/`` subdirectories (folders = categories),
discover existing test / regression scripts, and execute each via subprocess.

Usage::

    python run_examples.py --list                          # dry-run
    python run_examples.py --category gemm                 # run gemm tests
    python run_examples.py --mode correction               # all regression benchmarks
    python run_examples.py --mode both --category gemm     # gemm: test + regression
"""

import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

# Categories excluded because they depend on hardware features
# (FP8 / FP4 MMA) not yet supported on the target GPU.
SKIP_CATEGORIES = {"dequantize_gemm", "gemm_fp8", "warp_specialize", "minference"}

def _resolve_examples_root() -> Path:
    """Return the absolute path to ``tilelang/examples/``."""
    here = Path(__file__).resolve().parent

    # Standard layout: <repo>/run_examples.py  + <repo>/tilelang/examples/
    candidate = here
    if candidate.is_dir():
        return candidate

    # Docker layout
    docker = Path("/home/tilelang-opt/tilelang/examples")
    if docker.is_dir():
        return docker

    raise RuntimeError(
        "Cannot locate tilelang/examples/. Set TILELANG_ROOT env var "
        "or run from the repository root."
    )


def _discover(examples_root: Path) -> Dict[str, Dict[str, List[Path]]]:
    """Walk *examples_root* and collect test/regression files per category.

    Returns::

        {
          "gemm": {"test": [Path(...), ...], "regression": [Path(...), ...]},
          ...
        }
    """
    cats: Dict[str, Dict[str, List[Path]]] = {}
    for entry in sorted(examples_root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name.startswith(".") or entry.name.startswith("__"):
            continue

        test_files = sorted(entry.glob("test_*.py"))
        reg_files = sorted(entry.glob("regression_*.py"))

        if test_files or reg_files:
            cats[entry.name] = {
                "test": test_files,
                "regression": reg_files,
            }
    return cats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TileLang Example Runner — run test_*.py / regression_*.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=["performance", "correction", "both"],
        default="correction",
        help="performance → run test_*.py (correctness); "
             "correction → run regression_*.py (perf); "
             "both → run both  (default: performance)",
    )
    p.add_argument(
        "--category",
        default=None,
        help="Filter by example folder name (e.g. gemm, flash_attention). "
             "Omit to run all.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="Dry-run: print discovered files without executing anything.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print individual subprocess output (stdout/stderr) in real time.",
    )
    return p


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_file(filepath: Path, verbose: bool) -> Tuple[int, str]:
    """Execute a single test/regression script via subprocess.
    Returns (exit_code, label).
    """
    label = f"{filepath.parent.name}/{filepath.name}"

    if verbose:
        print(f"\n{'─' * 70}")
        print(f"▶ {label}")
        print(f"{'─' * 70}")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(filepath)],
        cwd=str(filepath.parent),
        capture_output=not verbose,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    if verbose:
        # stdout / stderr already printed via terminal
        pass
    else:
        # Print only on failure
        if proc.returncode != 0:
            print(f"\n{'─' * 60}")
            print(f"FAIL  {label}  (exit={proc.returncode})")
            if proc.stdout.strip():
                print("--- stdout ---")
                print(proc.stdout.strip()[-2000:])
            if proc.stderr.strip():
                print("--- stderr ---")
                print(proc.stderr.strip()[-2000:])
            print(f"{'─' * 60}")

    status = "PASS" if proc.returncode == 0 else f"FAIL({proc.returncode})"
    print(f"  [{status}]  {label}  ({elapsed:.1f}s)")

    return proc.returncode, label


def main() -> None:
    args = _build_parser().parse_args()

    examples_root = _resolve_examples_root()
    print(f"[runner] examples root: {examples_root}")

    cats = _discover(examples_root)

    # Remove categories that are not yet supported on this GPU
    skipped = {c for c in cats if c in SKIP_CATEGORIES}
    for c in skipped:
        del cats[c]
    if skipped:
        print(f"[runner] skipped {len(skipped)} category(s): {', '.join(sorted(skipped))}")

    # Filter
    if args.category:
        if args.category not in cats:
            print(f"[runner] category '{args.category}' not found.")
            print(f"  available: {', '.join(sorted(cats))}")
            sys.exit(1)
        cats = {args.category: cats[args.category]}

    # Collect files based on mode
    files_to_run: List[Path] = []
    for cat, mapping in sorted(cats.items()):
        if args.mode in ("performance", "both"):
            files_to_run.extend(mapping["test"])
        if args.mode in ("correction", "both"):
            files_to_run.extend(mapping["regression"])

    # Summaries
    n_test = sum(1 for f in files_to_run if f.name.startswith("test_"))
    n_reg = sum(1 for f in files_to_run if f.name.startswith("regression_"))
    n_cat = len({f.parent.name for f in files_to_run})
    print(f"[runner] {n_cat} category(s) → {n_test} test file(s) + {n_reg} regression file(s)")

    if args.list:
        for f in files_to_run:
            print(f"  {f.parent.name}/{f.name}")
        return

    # Execute
    failed = 0
    failed_labels: List[str] = []
    total = len(files_to_run)
    for idx, fp in enumerate(files_to_run, 1):
        print(f"\n[{idx}/{total}]", end="", flush=True)
        rc, label = _run_file(fp, verbose=args.verbose)
        if rc != 0:
            failed += 1
            failed_labels.append(label)

    # Final summary
    passed = total - failed
    print("\n" + "=" * 60)
    print(f"DONE  {passed} passed, {failed} failed, {total} total")
    if failed_labels:
        print("-" * 60)
        print("Failed:")
        for f in failed_labels:
            print(f"  {f}")
    print("=" * 60)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
