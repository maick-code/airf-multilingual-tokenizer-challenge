#!/usr/bin/env python3
"""Mirror the public v1.0.0 dataset parquet files into ``data/hub_v1.0.0``.

The Hugging Face dataset ``Similoluwa/african-multilingual-tokenizer-challenge``
is public (not gated) and pinned to revision ``v1.0.0``.  Downloading it once
makes every experiment offline and byte-reproducible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LANGUAGES as CONFIG_LANGUAGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_DIR = ROOT / "data" / "hub_v1.0.0"
DATASET_ID = "Similoluwa/african-multilingual-tokenizer-challenge"
DATASET_REVISION = "v1.0.0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=str(DEFAULT_SNAPSHOT_DIR))
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    destination = Path(args.destination)
    snapshot_download(
        DATASET_ID,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(destination),
        allow_patterns=["data/*.parquet", "manifest.json", "README.md"],
    )
    data_dir = destination / "data"
    missing = [
        f"{split}-{language}.parquet"
        for split in ("train", "validation")
        for language in CONFIG_LANGUAGES
        if not (data_dir / f"{split}-{language}.parquet").is_file()
    ]
    if missing:
        print("Missing files after download:", ", ".join(missing))
        return 1
    print(f"Dataset ready at {data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
