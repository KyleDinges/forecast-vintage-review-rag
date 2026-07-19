"""Read the optional, developer-generated local embedding matrix for passage reranking."""

from __future__ import annotations

import json
from pathlib import Path

from .corpus import ROOT


MATRIX_PATH = ROOT / "data" / "corpus" / "embedding_matrix.json"


def load_persisted_embeddings(model: str) -> dict[str, list[float]] | None:
    """Return vectors keyed by passage ID only when the persisted matrix matches the requested model."""
    if not MATRIX_PATH.exists():
        return None
    try:
        payload = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("model") != model:
        return None
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, dict) or not all(isinstance(vector, list) for vector in embeddings.values()):
        return None
    return embeddings
