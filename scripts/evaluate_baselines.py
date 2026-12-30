#!/usr/bin/env python3
"""Score the shipped character-level and word-level baselines on validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DEFAULT_DATA_DIR  # noqa: E402
from src.experiments import RESULTS_DIR, run_baseline_evaluation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    args = parser.parse_args()

    payload = run_baseline_evaluation(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        benchmark_repeats=args.benchmark_repeats,
    )
    for name, entry in payload["baselines"].items():
        metrics = entry["evaluation"]["metrics"]
        print(f"{name:<18} score={metrics['score']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
