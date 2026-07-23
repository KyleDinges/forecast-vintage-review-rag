from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str | None
    ollama_embedding_model: str
    dense_model_cache: Path

    @classmethod
    def from_environment(cls) -> "Settings":
        base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or None
        return cls(
            ollama_base_url=base_url,
            ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            dense_model_cache=Path(os.getenv("DENSE_MODEL_CACHE", "artifacts/model-cache/hub")),
        )
