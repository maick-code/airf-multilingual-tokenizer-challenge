#!/usr/bin/env python3
"""Train and evaluate every controlled ablation configuration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR  # noqa: E402
from src.data import DEFAULT_DATA_DIR  # noqa: E402
from src.experiments import RESULTS_DIR, run_ablations  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default=str(CONFIG_DIR))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    payload = run_ablations(
        config_dir=args.config_dir,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        artifacts_dir=args.artifacts_dir,
        benchmark_repeats=args.benchmark_repeats,
        force=args.force,
    )
    print(f"{'ablation':<32}{'score':>12}{'train_s':>10}")
    for name, entry in payload["ablations"].items():
        print(
            f"{name:<32}"
            f"{entry['validation']['metrics']['score']:>12.6f}"
            f"{entry['training']['training_seconds']:>10.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
