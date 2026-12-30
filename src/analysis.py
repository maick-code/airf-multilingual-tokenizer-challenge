"""Row-level diagnostics and paired bootstrap confidence intervals.

The official metric is a ratio of sums, so its sampling variability over the
24,000-example validation split can be estimated by resampling rows within each
language.  Conditions are compared with the same resampled indices (paired
bootstrap), which isolates the effect of each ablation from validation-set
noise.  Confidence intervals describe validation-row sampling variability, not
variability across training seeds: BPE training used here is deterministic.
"""

from __future__ import annotations

import unicodedata

import numpy as np

from competition.constants import (
    CONTEXT_FERTILITY_RATIO,
    LANGUAGES,
    RECONSTRUCTION_PENALTY,
    SCORED_LANGUAGES,
    UNKNOWN_PENALTY,
)
from competition.metrics import unknown_token_id

from .config import CONTEXT_LANGUAGES


def unicode_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def row_level_stats(tokenizer, examples) -> dict:
    """Return per-row token, word, unknown and reconstruction-loss counts."""
    unknown_id = unknown_token_id(tokenizer)
    n_rows = len(examples)
    tokens = np.zeros(n_rows, dtype=np.int64)
    words = np.zeros(n_rows, dtype=np.int64)
    unknowns = np.zeros(n_rows, dtype=np.int64)
    lossy = np.zeros(n_rows, dtype=np.int64)

    original_texts = [unicode_nfc(item.text) for item in examples]
    encodings = tokenizer.encode_batch(original_texts)
    ids = [list(encoding.ids) for encoding in encodings]
    restored_texts = tokenizer.decode_batch(ids, skip_special_tokens=True)

    for index, (item, encoding, original, restored) in enumerate(
        zip(examples, encodings, original_texts, restored_texts, strict=True)
    ):
        tokens[index] = len(encoding.ids)
        words[index] = len(item.text.split())
        if unknown_id is not None:
            unknowns[index] = sum(1 for value in encoding.ids if value == unknown_id)
        lossy[index] = int(unicode_nfc(restored).strip() != original.strip())
    return {
        "tokens": tokens,
        "words": words,
        "unknowns": unknowns,
        "lossy": lossy,
    }


def _score_from_sums(
    token_sums: dict[str, np.ndarray],
    word_sums: dict[str, np.ndarray],
    unknown_sums: dict[str, np.ndarray],
    lossy_total: np.ndarray,
    n_rows: int,
) -> np.ndarray:
    """Compute the official competition score from pooled counts."""
    target_fertility = {
        language: token_sums[language] / word_sums[language]
        for language in SCORED_LANGUAGES
    }
    target_penalised = {
        language: target_fertility[language]
        + UNKNOWN_PENALTY * unknown_sums[language] / word_sums[language]
        for language in SCORED_LANGUAGES
    }
    raw_scored_mean = sum(
        target_fertility[language] for language in SCORED_LANGUAGES
    ) / len(SCORED_LANGUAGES)
    base_score = sum(
        target_penalised[language] for language in SCORED_LANGUAGES
    ) / len(SCORED_LANGUAGES)
    budget = CONTEXT_FERTILITY_RATIO * raw_scored_mean
    guardrail = np.zeros_like(raw_scored_mean, dtype=float)
    for language in CONTEXT_LANGUAGES:
        fertility = token_sums[language] / word_sums[language]
        guardrail = guardrail + np.maximum(0.0, fertility - budget)
    reconstruction = 1.0 - lossy_total / n_rows
    return base_score + guardrail + RECONSTRUCTION_PENALTY * (1.0 - reconstruction)


def bootstrap_summary(
    examples,
    stats_by_name: dict[str, dict],
    *,
    n_boot: int = 1000,
    seed: int = 2026,
    reference: str | None = None,
) -> dict:
    """Paired bootstrap over validation rows for all condition score arrays."""
    if not stats_by_name:
        raise ValueError("stats_by_name must not be empty")
    names = list(stats_by_name)
    if reference is None:
        reference = names[0]
    if reference not in stats_by_name:
        raise ValueError(f"reference condition {reference!r} is missing")

    n_rows = len(examples)
    language_indices = {
        language: np.array(
            [index for index, item in enumerate(examples) if item.language == language],
            dtype=np.int64,
        )
        for language in LANGUAGES
    }
    for language, indices in language_indices.items():
        if len(indices) == 0:
            raise ValueError(f"no validation rows for language {language!r}")

    rng = np.random.default_rng(seed)
    resample = {
        language: rng.integers(0, len(indices), size=(n_boot, len(indices)))
        for language, indices in language_indices.items()
    }

    replicates: dict[str, np.ndarray] = {}
    point_estimates: dict[str, float] = {}
    for name in names:
        stats = stats_by_name[name]
        token_sums = {}
        word_sums = {}
        unknown_sums = {}
        lossy_total = np.zeros(n_boot, dtype=np.float64)
        for language in LANGUAGES:
            indices = language_indices[language]
            draw = resample[language]
            token_sums[language] = stats["tokens"][indices][draw].sum(axis=1).astype(float)
            word_sums[language] = stats["words"][indices][draw].sum(axis=1).astype(float)
            unknown_sums[language] = (
                stats["unknowns"][indices][draw].sum(axis=1).astype(float)
            )
            lossy_total += stats["lossy"][indices][draw].sum(axis=1)
        replicates[name] = _score_from_sums(
            token_sums, word_sums, unknown_sums, lossy_total, n_rows
        )

        pooled_tokens = {
            language: np.array(
                [stats["tokens"][language_indices[language]].sum()], dtype=float
            )
            for language in LANGUAGES
        }
        pooled_words = {
            language: np.array(
                [stats["words"][language_indices[language]].sum()], dtype=float
            )
            for language in LANGUAGES
        }
        pooled_unknowns = {
            language: np.array(
                [stats["unknowns"][language_indices[language]].sum()], dtype=float
            )
            for language in LANGUAGES
        }
        pooled_lossy = np.array([stats["lossy"].sum()], dtype=float)
        point_estimates[name] = float(
            _score_from_sums(
                pooled_tokens, pooled_words, pooled_unknowns, pooled_lossy, n_rows
            )[0]
        )

    conditions = {}
    for name in names:
        values = replicates[name]
        low, high = np.percentile(values, [2.5, 97.5])
        conditions[name] = {
            "point_estimate": point_estimates[name],
            "bootstrap_mean": float(values.mean()),
            "bootstrap_std": float(values.std(ddof=1)),
            "ci_low_2.5": float(low),
            "ci_high_97.5": float(high),
        }

    comparisons = {}
    reference_values = replicates[reference]
    for name in names:
        if name == reference:
            continue
        difference = replicates[name] - reference_values
        low, high = np.percentile(difference, [2.5, 97.5])
        comparisons[name] = {
            "reference": reference,
            "mean_difference": float(difference.mean()),
            "ci_low_2.5": float(low),
            "ci_high_97.5": float(high),
            "probability_lower_than_reference": float((difference < 0).mean()),
        }

    return {
        "method": (
            "paired bootstrap resampling rows within each language; official "
            "competition score recomputed per replicate"
        ),
        "n_boot": n_boot,
        "seed": seed,
        "n_rows": n_rows,
        "reference": reference,
        "conditions": conditions,
        "comparisons_vs_reference": comparisons,
    }
