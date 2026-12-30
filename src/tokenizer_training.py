"""Train the submitted byte-level BPE tokenizer and controlled ablations.

The training recipe mirrors ``submissions/maick-dane-nkou/notebook.ipynb``
exactly: 10,000-token BPE, ``min_frequency=5``, a single ``ByteLevel``
pre-tokenizer with no whitespace split (``use_regex=False``), full byte
alphabet, ``ByteLevel`` decoder, no normalizer, post-processor, special tokens
or ``[UNK]`` token, and deterministic language-weighted sampling.

Resulting bytes are deterministic: for the submitted configuration and
``tokenizers==0.22.1`` the output file must hash to
``4043a0499c1e4578bbc636a91f580abfe77dbe0ac52af4dbb0335743e973f5ed``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

# Match the submission notebook's CPU threading before the Rust library starts.
os.environ.setdefault("RAYON_NUM_THREADS", "2")

from .config import ExperimentConfig, LANGUAGES  # noqa: E402
from .data import dump_pair, sha256_file, weighted_texts  # noqa: E402

ROUNDTRIP_CASES = [
    "",
    " ",
    "   ",
    "\t\n\r\n",
    "  Hello  WORLD!\tNext\nline.  ",
    "[UNK] [CLS] [SEP] <0xFF>",
    "é e\u0301 Ì I\u0300",
    "👩🏿\u200d💻 🌍 中文 العربية",
    "a\u00a0b\u2003c\u200bd",
    "\x00\x01\x7f\ufeff\U0010ffff",
    "don't l’amour — … ።",
]


def train_tokenizer(rows: Sequence[tuple[str, str]], config: ExperimentConfig):
    """Train a BPE tokenizer from scratch on official train rows only."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if set(config.weights.units) != set(LANGUAGES):
        raise ValueError("config weights must cover all six languages")

    tokenizer = Tokenizer(models.BPE())
    # ByteLevel without whitespace splitting is the submitted "raw pieces"
    # architecture; use_regex=True is the word-boundary ablation.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=config.pre_tokenizer.add_prefix_space,
        use_regex=config.pre_tokenizer.use_regex,
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=config.trainer.vocab_size,
        min_frequency=config.trainer.min_frequency,
        special_tokens=[],
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    texts = weighted_texts(rows, config.weights)
    tokenizer.train_from_iterator(
        texts,
        trainer=trainer,
        length=config.weights.weighted_rows(),
    )
    return tokenizer


def save_tokenizer(tokenizer, path: str | Path) -> Path:
    """Save with the submission's pretty-printed JSON formatting, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    tokenizer.save(str(temporary), pretty=True)
    os.replace(temporary, path)
    return path


def strict_failure_count(tokenizer, texts: Sequence[str], batch_size: int = 512) -> int:
    """Count rows where decode(encode(text)) differs in either decode mode."""
    texts = list(texts)
    failures = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        ids = [encoding.ids for encoding in encodings]
        decoded = tokenizer.decode_batch(ids, skip_special_tokens=False)
        skipped = tokenizer.decode_batch(ids, skip_special_tokens=True)
        failures += sum(
            original != restored or original != restored_skipped
            for original, restored, restored_skipped in zip(
                batch, decoded, skipped, strict=True
            )
        )
    return failures


def tokenizer_file_sha256(path: str | Path) -> str:
    return sha256_file(path)


def export_train_serialization(rows: Sequence[tuple[str, str]], path: str | Path) -> str:
    """Optional helper writing the canonical JSONL used for fingerprint checks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for language, text in rows:
            dump_pair(stream, language, text)
    os.replace(temporary, path)
    return sha256_file(path)
