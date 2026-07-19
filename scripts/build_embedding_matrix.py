"""Create the optional persisted passage-embedding matrix with a locally running Ollama server.

This developer command is deliberately separate from application startup. It writes
only derived vectors for the committed, fixed passage corpus.
"""

from __future__ import annotations

import argparse
import json
import urllib.request

from forecast_vintage_review.config import Settings
from forecast_vintage_review.corpus import Corpus
from forecast_vintage_review.embedding_matrix import MATRIX_PATH


def main() -> None:
    """Embed all committed passages once and persist vectors keyed by stable passage ID."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", help="Optional local Ollama URL; otherwise use OLLAMA_BASE_URL.")
    parser.add_argument("--model", help="Optional embedding model; otherwise use OLLAMA_EMBEDDING_MODEL.")
    parser.add_argument("--batch-size", type=int, default=16, help="Passages per local embedding request (default: 16).")
    args = parser.parse_args()
    settings = Settings.from_environment()
    base_url = args.base_url or settings.ollama_base_url
    model = args.model or settings.ollama_embedding_model
    if not base_url:
        raise SystemExit("Set OLLAMA_BASE_URL or pass --base-url before building optional embeddings.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1.")
    corpus = Corpus()
    texts = [passage.text for passage in corpus.passages]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start : start + args.batch_size]
        payload = json.dumps({"model": model, "input": batch}).encode()
        request = urllib.request.Request(base_url.rstrip("/") + "/api/embed", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - developer supplies a local URL
            batch_vectors = json.loads(response.read().decode())["embeddings"]
        if len(batch_vectors) != len(batch):
            raise SystemExit("Ollama returned a vector count that does not match an embedding batch.")
        vectors.extend(batch_vectors)
        print(f"Embedded {len(vectors)}/{len(texts)} passages.")
    if len(vectors) != len(corpus.passages):
        raise SystemExit("Ollama returned a vector count that does not match the passage corpus.")
    MATRIX_PATH.write_text(
        json.dumps({"model": model, "corpus_version": corpus.version, "embeddings": {passage.citation.id: vector for passage, vector in zip(corpus.passages, vectors, strict=True)}}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(vectors)} passage vectors to {MATRIX_PATH}")


if __name__ == "__main__":
    main()
