"""Lightweight tests for data serialisation, tokenizer training and scoring.

These tests never touch the 240k-row dataset or train a 10k vocabulary; they
use synthetic rows / fixtures so the research layer stays fast in CI.
"""

from pathlib import Path

import pytest

from competition.data import Example
from competition.metrics import competition_score, score_tokenizer
from src.analysis import bootstrap_summary, row_level_stats
from src.config import (
    LANGUAGES,
    SCORED_LANGUAGES,
    DatasetConfig,
    ExperimentConfig,
    PreTokenizerConfig,
    TrainerConfig,
    VerificationConfig,
    WeightsConfig,
)
from src.data import rows_jsonl_sha256, serialize_rows_to_jsonl
from src.evaluation import evaluate_tokenizer_file
from src.tokenizer_training import ROUNDTRIP_CASES, strict_failure_count, train_tokenizer


def tiny_config(*, use_regex: bool = False) -> ExperimentConfig:
    return ExperimentConfig(
        name="tiny_test",
        role="ablation",
        description="tiny synthetic tokenizer for unit tests",
        pre_tokenizer=PreTokenizerConfig(
            type="bytelevel", add_prefix_space=False, use_regex=use_regex
        ),
        trainer=TrainerConfig(vocab_size=320, min_frequency=1, initial_alphabet="bytelevel"),
        weights=WeightsConfig(
            units={language: 1 for language in LANGUAGES}, denominator=1
        ),
        dataset=DatasetConfig(id="synthetic", revision="test"),
        verification=VerificationConfig(),
    )


def tiny_rows():
    samples = {
        "en": ["the quick brown fox jumps over the lazy dog", "hello world hello"],
        "fr": ["le renard brun rapide saute par dessus le chien", "bonjour le monde"],
        "ha": ["sannu da zuwa duniya", "nagode sosai"],
        "sw": ["habari ya dunia", "asante sana"],
        "yo": ["ẹ káàbọ̀ sí ilé", "ẹ ṣé púpọ̀"],
        "am": ["ሰላም ልዑል", "አመሰግናለሁ"],
    }
    return [(language, text) for language, texts in samples.items() for text in texts]


def test_jsonl_serialization_is_canonical(tmp_path):
    rows = [("en", "Hello world"), ("am", "ሰላም")]
    path = tmp_path / "rows.jsonl"
    digest = serialize_rows_to_jsonl(rows, path)
    assert digest == rows_jsonl_sha256(rows)
    content = path.read_bytes()
    assert b"\r\n" not in content
    assert content.endswith(b"\n")
    assert b'["en","Hello world"]\n' in content


@pytest.mark.parametrize("use_regex", [False, True])
def test_tiny_tokenizer_is_lossless_and_evaluable(tmp_path, use_regex):
    config = tiny_config(use_regex=use_regex)
    tokenizer = train_tokenizer(tiny_rows(), config)
    assert tokenizer.get_vocab_size(with_added_tokens=True) <= config.trainer.vocab_size
    assert strict_failure_count(tokenizer, ROUNDTRIP_CASES) == 0

    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path), pretty=True)
    examples = [Example(language, text) for language, text in tiny_rows()]
    payload = evaluate_tokenizer_file(path, examples, benchmark_repeats=1)
    metrics = payload["metrics"]
    assert payload["valid_submission"] is True
    assert metrics["reconstruction"] == pytest.approx(1.0)
    assert metrics["guardrail_penalty"] >= 0.0
    per_language = metrics["per_language"]
    assert set(per_language) == set(LANGUAGES)
    assert all(value["words"] > 0 for value in per_language.values())
    # score equals official metric on the same tokenizer/examples
    official = score_tokenizer(tokenizer, examples, benchmark_repeats=1)
    assert metrics["score"] == pytest.approx(official.score)
    assert metrics["base_score"] == pytest.approx(
        competition_score(official.fertility, official.unknown_rate)
    )


def test_bootstrap_point_estimate_matches_official_score(tmp_path):
    config = tiny_config()
    tokenizer = train_tokenizer(tiny_rows(), config)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path), pretty=True)
    examples = [Example(language, text) for language, text in tiny_rows()]

    stats = row_level_stats(tokenizer, examples)
    assert len(stats["tokens"]) == len(examples)
    assert stats["lossy"].sum() == 0

    summary = bootstrap_summary(
        examples, {"tiny": stats}, n_boot=50, seed=2026, reference="tiny"
    )
    official = score_tokenizer(tokenizer, examples, benchmark_repeats=1)
    assert summary["conditions"]["tiny"]["point_estimate"] == pytest.approx(
        official.score
    )
    assert summary["conditions"]["tiny"]["ci_low_2.5"] <= summary["conditions"]["tiny"]["ci_high_97.5"]
    assert summary["comparisons_vs_reference"] == {}
