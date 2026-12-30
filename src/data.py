"""Deterministic access to the pinned public competition dataset.

The official data is published on Hugging Face at
``Similoluwa/african-multilingual-tokenizer-challenge`` revision ``v1.0.0``.
``scripts/download_official_data.py`` mirrors the parquet files into the
git-ignored ``data/hub_v1.0.0/`` directory.  This module turns those files into
the exact canonical serialisations used by the submitted tokenizer's notebook:

* ``train``: round-robin interleaving ``en/fr/ha/sw/yo/am`` while keeping each
  language's internal order (JSONL SHA-256
  ``85140695f33ff87ead838dbac449fbc7f13aec72dde4129556d7538ba17cbc4f``);
* ``validation``: every row grouped by language (aggregate metrics are
  invariant to row order).

Heavy optional imports (``pyarrow``, ``huggingface_hub``) are performed lazily
so config and schedule logic can be tested without them.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .config import (
    LANGUAGES,
    ROOT,
    TRAIN_ROWS_PER_LANGUAGE,
    VALIDATION_ROWS_PER_LANGUAGE,
    WeightsConfig,
)

DEFAULT_DATA_DIR = ROOT / "data" / "hub_v1.0.0" / "data"
DEFAULT_SNAPSHOT_DIR = ROOT / "data" / "hub_v1.0.0"

EXPECTED_TRAIN_JSONL_SHA256 = (
    "85140695f33ff87ead838dbac449fbc7f13aec72dde4129556d7538ba17cbc4f"
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_pair(stream, language: str, text: str) -> None:
    """Write one canonical JSONL pair, matching the submission notebook."""
    stream.write(
        json.dumps([language, text], ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def read_parquet_split(data_dir: str | Path, split: str) -> dict[str, list[str]]:
    """Read one official split from per-language parquet files.

    Returns ``{language: [text, ...]}`` preserving the parquet row order.
    """
    if split not in {"train", "validation"}:
        raise ValueError(f"unsupported split {split!r}")
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "pyarrow is required to read the official parquet files; "
            "install the research requirements (requirements-research.txt)"
        ) from error

    directory = Path(data_dir)
    expected = (
        TRAIN_ROWS_PER_LANGUAGE if split == "train" else VALIDATION_ROWS_PER_LANGUAGE
    )
    per_language: dict[str, list[str]] = {}
    for language in LANGUAGES:
        path = directory / f"{split}-{language}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}; run scripts/download_official_data.py first"
            )
        table = pq.read_table(path, columns=["language", "text"])
        languages = table.column("language").to_pylist()
        texts = table.column("text").to_pylist()
        if len(texts) != expected:
            raise ValueError(
                f"{path}: expected {expected} rows, found {len(texts)}"
            )
        for index, (row_language, text) in enumerate(zip(languages, texts, strict=True)):
            if row_language != language:
                raise ValueError(
                    f"{path}: row {index} has language {row_language!r}, expected {language!r}"
                )
            if not isinstance(text, str) or not text.split():
                raise ValueError(f"{path}: row {index} has empty or non-string text")
        per_language[language] = texts
    return per_language


def iter_round_robin(per_language: dict[str, list[str]]) -> Iterator[tuple[str, str]]:
    """Yield training rows in the submission notebook's canonical order."""
    lengths = {language: len(per_language[language]) for language in LANGUAGES}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"languages have different row counts: {lengths}")
    streams = [per_language[language] for language in LANGUAGES]
    for group in zip(*streams, strict=True):
        for language, text in zip(LANGUAGES, group, strict=True):
            yield language, text


def iter_validation_rows(per_language: dict[str, list[str]]) -> Iterator[tuple[str, str]]:
    """Yield validation rows grouped by language (order has no metric effect)."""
    for language in LANGUAGES:
        for text in per_language[language]:
            yield language, text


def load_rows(data_dir: str | Path, split: str) -> list[tuple[str, str]]:
    per_language = read_parquet_split(data_dir, split)
    iterator = (
        iter_round_robin(per_language)
        if split == "train"
        else iter_validation_rows(per_language)
    )
    return list(iterator)


def serialize_rows_to_jsonl(rows: Iterable[tuple[str, str]], destination: str | Path) -> str:
    """Write canonical JSONL with LF newlines and return its SHA-256."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for language, text in rows:
            dump_pair(stream, language, text)
    import os

    os.replace(temporary, destination)
    return sha256_file(destination)


def rows_jsonl_sha256(rows: Iterable[tuple[str, str]]) -> str:
    """Hash the canonical JSONL serialization without writing a file."""
    digest = hashlib.sha256()
    for language, text in rows:
        line = json.dumps(
            [language, text], ensure_ascii=False, separators=(",", ":")
        ) + "\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def write_train_jsonl(data_dir: str | Path, destination: str | Path) -> str:
    """Serialise the train split and verify the recorded SHA-256 fingerprint."""
    rows = load_rows(data_dir, "train")
    digest = serialize_rows_to_jsonl(rows, destination)
    if digest != EXPECTED_TRAIN_JSONL_SHA256:
        raise ValueError(
            "train JSONL serialization does not match the recorded fingerprint "
            f"({digest} != {EXPECTED_TRAIN_JSONL_SHA256})"
        )
    return digest


def read_jsonl_rows(path: str | Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            language, text = json.loads(line)
            rows.append((language, text))
    return rows


def weighted_texts(
    rows: Sequence[tuple[str, str]], weights: WeightsConfig
) -> Iterator[str]:
    """Yield each row ``copies`` times under the deterministic weighted schedule.

    For row index ``i`` (0-based) of language ``l`` with weight units ``u`` and
    denominator ``d``::

        copies = ((i + 1) * u) // d - (i * u) // d

    The schedule guarantees every row appears at least once when ``u >= d``.
    Total yields equal :meth:`WeightsConfig.weighted_rows`.
    """
    for language, unit in weights.units.items():
        if unit < weights.denominator:
            raise ValueError(
                f"weight for {language!r} ({unit}) is smaller than the denominator "
                f"({weights.denominator}); some train rows would be omitted"
            )
    seen: Counter[str] = Counter()
    for language, text in rows:
        if language not in weights.units:
            raise ValueError(f"unknown language {language!r}")
        index = seen[language]
        seen[language] += 1
        unit = weights.units[language]
        denominator = weights.denominator
        copies = (
            ((index + 1) * unit) // denominator - (index * unit) // denominator
        )
        if copies < 1:
            raise ValueError("a train row would be omitted by the weighted schedule")
        for _ in range(copies):
            yield text


def dataset_summary(data_dir: str | Path) -> dict:
    """Compute descriptive statistics for the official train/validation splits."""
    summary: dict = {
        "languages": {},
        "splits": {},
    }
    for split in ("train", "validation"):
        per_language = read_parquet_split(data_dir, split)
        split_stats = {}
        total_rows = 0
        total_chars = 0
        total_words = 0
        for language in LANGUAGES:
            texts = per_language[language]
            characters = sum(len(text) for text in texts)
            words = sum(len(text.split()) for text in texts)
            unique_chars = len({char for text in texts for char in text})
            split_stats[language] = {
                "rows": len(texts),
                "characters": characters,
                "words": words,
                "chars_per_word": characters / words if words else 0.0,
                "unique_characters": unique_chars,
            }
            total_rows += len(texts)
            total_chars += characters
            total_words += words
        summary["splits"][split] = {
            "total_rows": total_rows,
            "total_characters": total_chars,
            "total_words": total_words,
            "by_language": split_stats,
        }
        summary["languages"][split] = {
            language: len(per_language[language]) for language in LANGUAGES
        }
    return summary
