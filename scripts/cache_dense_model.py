"""Cache the revision-pinned production dense model during deployment builds."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from forecast_vintage_review.dense_retrieval import DENSE_MODEL, DENSE_MODEL_REVISION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    snapshot_download(
        DENSE_MODEL,
        revision=DENSE_MODEL_REVISION,
        cache_dir=args.cache,
        allow_patterns=["onnx/model.onnx", "tokenizer.json"],
    )


if __name__ == "__main__":
    main()
