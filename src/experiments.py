"""High-level experiment orchestration shared by scripts and notebooks.

Every function writes lightweight JSON artifacts under ``results/``.  Trained
tokenizers are stored under ``results/artifacts/<experiment>/tokenizer.json``
and ignored by git; they can always be regenerated from the official data.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

from .config import (
    CONFIG_DIR,
    ROOT,
    SCORED_LANGUAGES,
    ablation_config_paths,
    load_config,
)
from .data import (
    DEFAULT_DATA_DIR,
    EXPECTED_TRAIN_JSONL_SHA256,
    dataset_summary,
    load_rows,
    rows_jsonl_sha256,
    sha256_file,
)
from .evaluation import evaluate_tokenizer_file, load_validation_examples
from .tokenizer_training import (
    ROUNDTRIP_CASES,
    save_tokenizer,
    strict_failure_count,
    train_tokenizer,
)

RESULTS_DIR = ROOT / "results"
DEFAULT_ARTIFACTS_DIR = RESULTS_DIR / "artifacts"

BASELINES = {
    "character_level": ROOT / "starter/baselines/character-level/tokenizer.json",
    "word_level": ROOT / "starter/baselines/word-level/tokenizer.json",
}

DATASET_ID = "Similoluwa/african-multilingual-tokenizer-challenge"
DATASET_REVISION = "v1.0.0"


def write_json(path: str | Path, payload) -> None:
    """Write deterministic pretty JSON with LF newlines, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _artifacts_dir(results_dir: str | Path, artifacts_dir: str | Path | None) -> Path:
    if artifacts_dir is not None:
        return Path(artifacts_dir)
    return Path(results_dir) / "artifacts"


def train_or_load_artifact(
    config,
    train_rows,
    artifacts_dir: str | Path,
    *,
    force: bool = False,
) -> tuple[Path, dict]:
    """Train ``config`` into ``artifacts_dir`` or reuse a verified artifact."""
    import tokenizers

    artifact_dir = Path(artifacts_dir) / config.name
    tokenizer_path = artifact_dir / "tokenizer.json"
    receipt_path = artifact_dir / "training_receipt.json"

    if not force and tokenizer_path.is_file() and receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            receipt = None
        if (
            isinstance(receipt, dict)
            and receipt.get("config_name") == config.name
            and receipt.get("tokenizer_sha256") == sha256_file(tokenizer_path)
        ):
            receipt = {**receipt, "reused_existing_artifact": True}
            return tokenizer_path, receipt

    started = time.perf_counter()
    tokenizer = train_tokenizer(train_rows, config)
    training_seconds = time.perf_counter() - started
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    save_tokenizer(tokenizer, tokenizer_path)
    strict_failures = strict_failure_count(tokenizer, ROUNDTRIP_CASES)
    del tokenizer
    if strict_failures:
        raise RuntimeError(
            f"{config.name}: trained tokenizer is lossy on {strict_failures} "
            "strict regression cases"
        )

    receipt = {
        "config_name": config.name,
        "tokenizers_version": tokenizers.__version__,
        "weighted_rows": config.weights.weighted_rows(),
        "vocab_size": vocab_size,
        "training_seconds": training_seconds,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "tokenizer_file_size_bytes": tokenizer_path.stat().st_size,
        "strict_roundtrip_failures": strict_failures,
        "reused_existing_artifact": False,
    }
    write_json(receipt_path, receipt)
    return tokenizer_path, receipt


def _dataset_block(train_jsonl_sha256: str | None = None) -> dict:
    block = {
        "id": DATASET_ID,
        "revision": DATASET_REVISION,
        "source": f"https://huggingface.co/datasets/{DATASET_ID}",
    }
    if train_jsonl_sha256 is not None:
        block["train_jsonl_sha256"] = train_jsonl_sha256
        block["expected_train_jsonl_sha256"] = EXPECTED_TRAIN_JSONL_SHA256
        block["train_jsonl_sha256_match"] = (
            train_jsonl_sha256 == EXPECTED_TRAIN_JSONL_SHA256
        )
    return block


def run_dataset_summary(
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    results_dir: str | Path = RESULTS_DIR,
) -> dict:
    summary = dataset_summary(data_dir)
    train_jsonl_sha256 = rows_jsonl_sha256(load_rows(data_dir, "train"))
    payload = {
        "protocol": "official_dataset_summary",
        "dataset": _dataset_block(train_jsonl_sha256),
        **summary,
    }
    write_json(Path(results_dir) / "dataset_summary.json", payload)
    return payload


def run_reproduction(
    *,
    config_path: str | Path | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    results_dir: str | Path = RESULTS_DIR,
    artifacts_dir: str | Path | None = None,
    benchmark_repeats: int = 3,
    force: bool = False,
) -> dict:
    """Retrain the submitted tokenizer and verify bytes and validation score."""
    config_path = (
        Path(config_path)
        if config_path is not None
        else ROOT / "configs" / "submitted_bpe_raw.yaml"
    )
    config = load_config(config_path)
    if config.role != "submitted":
        raise ValueError(f"{config_path} is not the submitted configuration")

    results_dir = Path(results_dir)
    artifacts = _artifacts_dir(results_dir, artifacts_dir)
    train_rows = load_rows(data_dir, "train")
    train_jsonl_sha256 = rows_jsonl_sha256(train_rows)
    examples = load_validation_examples(data_dir)

    tokenizer_path, receipt = train_or_load_artifact(
        config, train_rows, artifacts, force=force
    )
    evaluation = evaluate_tokenizer_file(
        tokenizer_path, examples, benchmark_repeats=benchmark_repeats
    )
    metrics = evaluation["metrics"]

    expected_sha = config.verification.tokenizer_sha256
    expected_score = config.verification.validation_score
    expected_train_sha = config.verification.train_jsonl_sha256
    tokenizer_sha_match = (
        expected_sha is None or receipt["tokenizer_sha256"] == expected_sha
    )
    train_jsonl_sha_match = (
        expected_train_sha is None or train_jsonl_sha256 == expected_train_sha
    )
    score_absolute_error = (
        None
        if expected_score is None
        else abs(metrics["score"] - expected_score)
    )
    validation_score_match = (
        expected_score is None
        or score_absolute_error is not None
        and score_absolute_error <= 5e-9
    )
    vocab_size_match = receipt["vocab_size"] == config.trainer.vocab_size
    all_gates_passed = bool(
        tokenizer_sha_match
        and train_jsonl_sha_match
        and validation_score_match
        and vocab_size_match
        and receipt["strict_roundtrip_failures"] == 0
        and evaluation["valid_submission"]
    )

    payload = {
        "protocol": "official_submission_reproduction",
        "dataset": _dataset_block(train_jsonl_sha256),
        "config": config.as_dict(),
        "n_train_rows": len(train_rows),
        "n_validation_rows": len(examples),
        "training": {
            "training_seconds": receipt["training_seconds"],
            "weighted_rows": receipt["weighted_rows"],
            "vocab_size": receipt["vocab_size"],
            "tokenizer_file_size_bytes": receipt["tokenizer_file_size_bytes"],
            "tokenizer_sha256": receipt["tokenizer_sha256"],
            "strict_roundtrip_failures": receipt["strict_roundtrip_failures"],
            "tokenizers_version": receipt["tokenizers_version"],
            "reused_existing_artifact": receipt["reused_existing_artifact"],
        },
        "verification": {
            "expected_tokenizer_sha256": expected_sha,
            "tokenizer_sha256_match": tokenizer_sha_match,
            "expected_train_jsonl_sha256": expected_train_sha,
            "train_jsonl_sha256_match": train_jsonl_sha_match,
            "expected_validation_score": expected_score,
            "score_absolute_error": score_absolute_error,
            "validation_score_match_5e-9": validation_score_match,
            "vocab_size_match": vocab_size_match,
            "all_gates_passed": all_gates_passed,
        },
        "validation": evaluation,
    }
    write_json(results_dir / "submission_reproduction.json", payload)
    return payload


def run_baseline_evaluation(
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    results_dir: str | Path = RESULTS_DIR,
    benchmark_repeats: int = 3,
) -> dict:
    examples = load_validation_examples(data_dir)
    baselines = {}
    for name, path in BASELINES.items():
        evaluation = evaluate_tokenizer_file(
            path, examples, benchmark_repeats=benchmark_repeats
        )
        baselines[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "evaluation": evaluation,
        }
    payload = {
        "protocol": "official_baselines_on_full_validation",
        "dataset": _dataset_block(),
        "n_validation_rows": len(examples),
        "baselines": baselines,
    }
    write_json(Path(results_dir) / "baseline_metrics.json", payload)
    return payload


def run_ablation_config(
    config,
    *,
    train_rows,
    examples,
    artifacts_dir: str | Path,
    benchmark_repeats: int = 3,
    force: bool = False,
) -> dict:
    tokenizer_path, receipt = train_or_load_artifact(
        config, train_rows, artifacts_dir, force=force
    )
    evaluation = evaluate_tokenizer_file(
        tokenizer_path, examples, benchmark_repeats=benchmark_repeats
    )
    weights = config.weights
    return {
        "name": config.name,
        "role": config.role,
        "description": config.description,
        "config": config.as_dict(),
        "weight_multipliers": {
            language: weights.units[language] / weights.denominator
            for language in weights.units
        },
        "training": {
            "training_seconds": receipt["training_seconds"],
            "weighted_rows": receipt["weighted_rows"],
            "vocab_size": receipt["vocab_size"],
            "tokenizer_file_size_bytes": receipt["tokenizer_file_size_bytes"],
            "tokenizer_sha256": receipt["tokenizer_sha256"],
            "strict_roundtrip_failures": receipt["strict_roundtrip_failures"],
            "tokenizers_version": receipt["tokenizers_version"],
            "reused_existing_artifact": receipt["reused_existing_artifact"],
        },
        "validation": evaluation,
    }


def run_ablations(
    *,
    config_dir: str | Path = CONFIG_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    results_dir: str | Path = RESULTS_DIR,
    artifacts_dir: str | Path | None = None,
    benchmark_repeats: int = 3,
    force: bool = False,
) -> dict:
    """Train and evaluate every ``role: ablation`` configuration."""
    results_dir = Path(results_dir)
    artifacts = _artifacts_dir(results_dir, artifacts_dir)
    result_path = results_dir / "ablation_metrics.json"
    existing: dict = {}
    if result_path.is_file():
        try:
            existing = json.loads(result_path.read_text(encoding="utf-8")).get(
                "ablations", {}
            )
        except json.JSONDecodeError:
            existing = {}

    train_rows = load_rows(data_dir, "train")
    examples = load_validation_examples(data_dir)
    ablations: dict = {}
    for path in ablation_config_paths(config_dir):
        config = load_config(path)
        reuse_result = (
            not force
            and config.name in existing
            and (artifacts / config.name / "tokenizer.json").is_file()
        )
        if reuse_result:
            ablations[config.name] = existing[config.name]
        else:
            ablations[config.name] = run_ablation_config(
                config,
                train_rows=train_rows,
                examples=examples,
                artifacts_dir=artifacts,
                benchmark_repeats=benchmark_repeats,
                force=force,
            )
        payload = {
            "protocol": "controlled_tokenizer_ablations",
            "dataset": _dataset_block(),
            "n_validation_rows": len(examples),
            "reference_config": "submitted_bpe_raw",
            "ablations": ablations,
        }
        write_json(result_path, payload)

    payload = {
        "protocol": "controlled_tokenizer_ablations",
        "dataset": _dataset_block(),
        "n_validation_rows": len(examples),
        "reference_config": "submitted_bpe_raw",
        "ablations": ablations,
    }
    write_json(result_path, payload)
    return payload


def run_bootstrap(
    *,
    config_dir: str | Path = CONFIG_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    results_dir: str | Path = RESULTS_DIR,
    artifacts_dir: str | Path | None = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """Paired bootstrap CIs for baselines, submission and every ablation."""
    from tokenizers import Tokenizer

    from .analysis import bootstrap_summary, row_level_stats

    results_dir = Path(results_dir)
    artifacts = _artifacts_dir(results_dir, artifacts_dir)
    examples = load_validation_examples(data_dir)

    conditions: dict[str, Path] = {
        "baseline_character_level": BASELINES["character_level"],
        "baseline_word_level": BASELINES["word_level"],
        "submitted_bpe_raw": artifacts / "submitted_bpe_raw" / "tokenizer.json",
    }
    for path in ablation_config_paths(config_dir):
        config = load_config(path)
        conditions[config.name] = artifacts / config.name / "tokenizer.json"

    missing = [name for name, path in conditions.items() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing tokenizer artifacts for: "
            + ", ".join(missing)
            + ". Run reproduction/ablation scripts first."
        )

    stats = {}
    for name, path in conditions.items():
        tokenizer = Tokenizer.from_file(str(path))
        stats[name] = row_level_stats(tokenizer, examples)
        del tokenizer

    summary = bootstrap_summary(
        examples,
        stats,
        n_boot=n_boot,
        seed=seed,
        reference="submitted_bpe_raw",
    )
    payload = {
        "protocol": "paired_bootstrap_on_full_validation",
        "dataset": _dataset_block(),
        "condition_names": list(conditions),
        **summary,
    }
    write_json(results_dir / "bootstrap_summary.json", payload)
    return payload


def write_environment_snapshot(results_dir: str | Path = RESULTS_DIR) -> dict:
    import importlib.metadata as metadata

    packages = {}
    for name in (
        "tokenizers",
        "datasets",
        "huggingface-hub",
        "numpy",
        "pandas",
        "pyarrow",
        "matplotlib",
        "PyYAML",
        "pytest",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    payload = {
        "protocol": "local_environment_snapshot",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
    }
    write_json(Path(results_dir) / "environment.json", payload)
    return payload
