from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    dense_model_cache: Path
    log_level: str

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv(ROOT / ".env", override=False)
        return cls(
            dense_model_cache=Path(os.getenv("DENSE_MODEL_CACHE", "artifacts/model-cache/hub")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
