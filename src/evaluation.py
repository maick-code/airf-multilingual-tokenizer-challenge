"""Evaluate tokenizers with the official competition metric.

This module wraps :mod:`competition.validation` and :mod:`competition.metrics`
so every reported number uses the organisers' scoring code rather than a
re-implementation.  It returns JSON-serialisable dictionaries used by the
scripts, notebooks and AIMS report.
"""

from __future__ import annotations

import time
from pathlib import Path

from competition.constants import (
    CONTEXT_FERTILITY_RATIO,
    CONTEXT_LANGUAGES,
    RECONSTRUCTION_PENALTY,
    SCORED_LANGUAGES,
    UNKNOWN_PENALTY,
)
from competition.data import Example
from competition.metrics import competition_score, score_tokenizer
from competition.validation import validate_tokenizer

from .config import LANGUAGES, ROOT
from .data import load_rows


def load_validation_examples(data_dir: str | Path) -> list[Example]:
    """Load all 24,000 official validation rows as ``Example`` objects."""
    return [Example(language, text) for language, text in load_rows(data_dir, "validation")]


def _relative_path(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def evaluate_tokenizer_file(
    path: str | Path,
    examples: list[Example],
    *,
    benchmark_repeats: int = 3,
) -> dict:
    """Validate ``tokenizer.json`` and score it with the official metric."""
    report = validate_tokenizer(path)
    if not report.valid or report.tokenizer is None:
        raise ValueError(
            f"{path} is not a valid submission tokenizer: "
            + "; ".join(report.errors or ["unknown validation error"])
        )

    started = time.perf_counter()
    result = score_tokenizer(
        report.tokenizer, examples, benchmark_repeats=benchmark_repeats
    )
    evaluation_seconds = time.perf_counter() - started

    fertility = result.fertility
    raw_scored_mean = sum(fertility[language] for language in SCORED_LANGUAGES) / len(
        SCORED_LANGUAGES
    )
    guardrail_budget = raw_scored_mean * CONTEXT_FERTILITY_RATIO
    base_score = competition_score(fertility, result.unknown_rate)
    reconstruction_penalty = RECONSTRUCTION_PENALTY * (1.0 - result.reconstruction)

    per_language = {}
    for language in LANGUAGES:
        value = fertility.get(language, 0.0)
        headroom = None
        if language in CONTEXT_LANGUAGES and guardrail_budget:
            headroom = (guardrail_budget - value) / guardrail_budget
        per_language[language] = {
            "tokens": result.token_counts.get(language, 0),
            "words": result.word_counts.get(language, 0),
            "fertility": value,
            "unknown_rate": result.unknown_rate.get(language, 0.0),
            "penalised": result.penalised.get(language, 0.0),
            "is_scored": language in SCORED_LANGUAGES,
            "guardrail_headroom_fraction": headroom,
        }

    return {
        "tokenizer_path": _relative_path(path),
        "vocab_size": report.vocab_size,
        "file_size_bytes": report.file_size_bytes,
        "tokenizers_version": report.tokenizers_version,
        "valid_submission": report.valid,
        "validation_checks": report.checks,
        "validation_errors": report.errors,
        "unknown_tokens": result.unknown_tokens,
        "metrics": {
            "score": result.score,
            "base_score": base_score,
            "scored_mean_fertility": raw_scored_mean,
            "unknown_penalty": base_score - raw_scored_mean,
            "guardrail_budget": guardrail_budget,
            "guardrail_overages": dict(result.guardrail_overages),
            "guardrail_penalty": result.guardrail_penalty,
            "reconstruction": result.reconstruction,
            "reconstruction_penalty": reconstruction_penalty,
            "throughput_chars_per_second": result.throughput,
            "encode_seconds_median": result.elapsed_seconds,
            "benchmark_repeats": benchmark_repeats,
            "n_examples": len(examples),
            "per_language": per_language,
        },
        "timing": {"evaluation_seconds": evaluation_seconds},
    }
