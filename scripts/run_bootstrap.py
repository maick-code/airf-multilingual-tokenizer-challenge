#!/usr/bin/env python3
"""Paired bootstrap confidence intervals over the full validation split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR  # noqa: E402
from src.data import DEFAULT_DATA_DIR  # noqa: E402
from src.experiments import RESULTS_DIR, run_bootstrap  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default=str(CONFIG_DIR))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    payload = run_bootstrap(
        config_dir=args.config_dir,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        artifacts_dir=args.artifacts_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    for name in payload["condition_names"]:
        entry = payload["conditions"][name]
        print(
            f"{name:<32}"
            f" point={entry['point_estimate']:.6f}"
            f"  CI=[{entry['ci_low_2.5']:.6f}, {entry['ci_high_97.5']:.6f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
