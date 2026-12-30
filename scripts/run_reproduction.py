#!/usr/bin/env python3
"""Retrain the submitted tokenizer and verify bytes + validation score."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT  # noqa: E402
from src.data import DEFAULT_DATA_DIR  # noqa: E402
from src.experiments import RESULTS_DIR, run_reproduction  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "submitted_bpe_raw.yaml")
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    result = run_reproduction(
        config_path=args.config,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        artifacts_dir=args.artifacts_dir,
        benchmark_repeats=args.benchmark_repeats,
        force=args.force,
    )
    verification = result["verification"]
    metrics = result["validation"]["metrics"]
    training = result["training"]
    print("Training seconds:", round(training["training_seconds"], 1))
    print("Tokenizer SHA-256:", training["tokenizer_sha256"])
    print("SHA-256 matches expected:", verification["tokenizer_sha256_match"])
    print("Train JSONL SHA-256 matches:", verification["train_jsonl_sha256_match"])
    print("Validation score:", metrics["score"])
    print("Expected score  :", verification["expected_validation_score"])
    print("Score matches    :", verification["validation_score_match_5e-9"])
    print("All gates passed :", verification["all_gates_passed"])
    return 0 if verification["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
