from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str | None
    ollama_chat_model: str
    ollama_embedding_model: str

    @classmethod
    def from_environment(cls) -> "Settings":
        base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or None
        return cls(
            ollama_base_url=base_url,
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b"),
            ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        )
