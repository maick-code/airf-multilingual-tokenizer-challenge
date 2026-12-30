"""Validate committed research result artifacts and application documents."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

EXPECTED_RESULTS = [
    "dataset_summary.json",
    "environment.json",
    "baseline_metrics.json",
    "submission_reproduction.json",
    "ablation_metrics.json",
    "bootstrap_summary.json",
]


def load(name: str) -> dict:
    path = RESULTS / name
    assert path.is_file(), f"missing {path}; run the experiment scripts"
    return json.loads(path.read_text(encoding="utf-8"))


def test_result_artifacts_are_valid_json_with_protocols():
    for name in EXPECTED_RESULTS:
        payload = load(name)
        assert isinstance(payload, dict)
        assert "protocol" in payload


def test_submission_reproduction_matches_recorded_fingerprints():
    payload = load("submission_reproduction.json")
    verification = payload["verification"]
    assert verification["train_jsonl_sha256_match"] is True
    assert verification["tokenizer_sha256_match"] is True
    assert verification["validation_score_match_5e-9"] is True
    assert verification["all_gates_passed"] is True
    assert (
        payload["training"]["tokenizer_sha256"]
        == "4043a0499c1e4578bbc636a91f580abfe77dbe0ac52af4dbb0335743e973f5ed"
    )
    metrics = payload["validation"]["metrics"]
    assert metrics["score"] == pytest.approx(1.9204967724666027, abs=1e-12)
    assert metrics["reconstruction"] == pytest.approx(1.0)
    assert metrics["guardrail_penalty"] == pytest.approx(0.0)


def test_baselines_and_ablations_are_consistent():
    baselines = load("baseline_metrics.json")["baselines"]
    assert set(baselines) == {"character_level", "word_level"}
    assert baselines["character_level"]["evaluation"]["metrics"]["score"] == pytest.approx(
        5.681532, abs=1e-3
    )

    ablations = load("ablation_metrics.json")["ablations"]
    assert set(ablations) == {
        "ablation_french_weight_1",
        "ablation_uniform_weights",
        "ablation_vocab_2000",
        "ablation_vocab_5000",
        "ablation_word_boundary",
    }
    for entry in ablations.values():
        assert entry["validation"]["valid_submission"] is True
        metrics = entry["validation"]["metrics"]
        assert 0.0 < metrics["score"] < 10.0
        assert metrics["reconstruction"] == pytest.approx(1.0)
        assert metrics["n_examples"] == 24_000


def test_bootstrap_covers_all_conditions():
    payload = load("bootstrap_summary.json")
    expected = {
        "baseline_character_level",
        "baseline_word_level",
        "submitted_bpe_raw",
        "ablation_french_weight_1",
        "ablation_uniform_weights",
        "ablation_vocab_2000",
        "ablation_vocab_5000",
        "ablation_word_boundary",
    }
    assert set(payload["conditions"]) == expected
    assert set(payload["condition_names"]) == expected
    for entry in payload["conditions"].values():
        assert entry["ci_low_2.5"] <= entry["point_estimate"] <= entry["ci_high_97.5"]
    assert payload["comparisons_vs_reference"]


def test_aims_documents_exist():
    for relative in (
        "docs/report.md",
        "docs/statement_of_purpose.md",
        "docs/POSTER.md",
        "results/README.md",
    ):
        path = ROOT / relative
        assert path.is_file(), f"missing {path}"
        assert path.read_text(encoding="utf-8").strip()
