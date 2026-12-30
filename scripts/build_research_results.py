#!/usr/bin/env python3
"""Write dataset summary and local environment snapshot JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DEFAULT_DATA_DIR  # noqa: E402
from src.experiments import (  # noqa: E402
    RESULTS_DIR,
    run_dataset_summary,
    write_environment_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()

    summary = run_dataset_summary(data_dir=args.data_dir, results_dir=args.results_dir)
    snapshot = write_environment_snapshot(results_dir=args.results_dir)
    print("train rows:", summary["splits"]["train"]["total_rows"])
    print("validation rows:", summary["splits"]["validation"]["total_rows"])
    print("tokenizers:", snapshot["packages"]["tokenizers"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
