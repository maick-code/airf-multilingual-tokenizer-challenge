from pathlib import Path

import pytest

from src.config import (
    CONFIG_DIR,
    LANGUAGES,
    ablation_config_paths,
    load_all_configs,
    load_config,
    submitted_config,
)
from src.data import weighted_texts

ROOT = Path(__file__).resolve().parents[1]


def test_all_configs_load_and_are_unique():
    configs = load_all_configs(CONFIG_DIR)
    assert len(configs) >= 6
    assert len(configs) == len(set(configs))
    roles = {config.role for config in configs.values()}
    assert roles == {"submitted", "ablation"}


def test_submitted_config_matches_submission_notebook():
    config = submitted_config(CONFIG_DIR)
    assert config.name == "submitted_bpe_raw"
    assert config.pre_tokenizer.use_regex is False
    assert config.pre_tokenizer.add_prefix_space is False
    assert config.trainer.vocab_size == 10_000
    assert config.trainer.min_frequency == 5
    assert config.weights.denominator == 32
    assert config.weights.units == {
        "en": 32,
        "fr": 41,
        "ha": 136,
        "sw": 240,
        "yo": 176,
        "am": 176,
    }
    assert config.weights.weighted_rows() == 1_001_250
    assert (
        config.verification.tokenizer_sha256
        == "4043a0499c1e4578bbc636a91f580abfe77dbe0ac52af4dbb0335743e973f5ed"
    )
    assert config.verification.validation_score == pytest.approx(
        1.9204967724666027, abs=1e-15
    )
    assert (
        config.verification.train_jsonl_sha256
        == "85140695f33ff87ead838dbac449fbc7f13aec72dde4129556d7538ba17cbc4f"
    )


def test_ablation_configs_only_change_documented_axes():
    configs = {path.stem: load_config(path) for path in ablation_config_paths()}
    assert set(configs) == {
        "ablation_french_weight_1",
        "ablation_uniform_weights",
        "ablation_vocab_2000",
        "ablation_vocab_5000",
        "ablation_word_boundary",
    }
    submitted = submitted_config(CONFIG_DIR)
    for config in configs.values():
        assert config.role == "ablation"
        assert set(config.weights.units) == set(LANGUAGES)
        assert config.weights.denominator == submitted.weights.denominator
        assert config.trainer.min_frequency == submitted.trainer.min_frequency
    # Only the word-boundary ablation changes the pre-tokenizer.
    assert configs["ablation_word_boundary"].pre_tokenizer.use_regex is True
    for name in ("ablation_french_weight_1", "ablation_uniform_weights",
                 "ablation_vocab_2000", "ablation_vocab_5000"):
        assert configs[name].pre_tokenizer.use_regex is False


def test_weighted_schedule_covers_every_row():
    config = submitted_config(CONFIG_DIR)
    rows = [(language, f"row-{index}")
            for index in range(40) for language in LANGUAGES]
    weighted = list(weighted_texts(rows, config.weights))
    assert len(weighted) == sum(
        40 * config.weights.units[language] // config.weights.denominator
        for language in LANGUAGES
    )
    # Every original row text appears at least once.
    assert {text for _, text in rows} <= set(weighted)

    uniform = load_config(CONFIG_DIR / "ablation_uniform_weights.yaml")
    uniform_texts = list(weighted_texts(rows, uniform.weights))
    assert len(uniform_texts) == len(rows)


def test_config_validation_rejects_dropped_rows_and_bad_inputs(tmp_path):
    raw = {
        "name": "bad",
        "role": "ablation",
        "description": "invalid",
        "pre_tokenizer": {
            "type": "bytelevel",
            "add_prefix_space": False,
            "use_regex": False,
        },
        "trainer": {"vocab_size": 500, "min_frequency": 5, "initial_alphabet": "bytelevel"},
        "weights": {
            "units": {language: 16 for language in LANGUAGES},
            "denominator": 32,
        },
        "dataset": {"id": "x", "revision": "v1.0.0"},
    }
    import yaml

    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=">= denominator"):
        load_config(path)
