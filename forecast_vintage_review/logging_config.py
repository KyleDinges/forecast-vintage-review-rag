"""Operational logging configuration that avoids request and corpus content."""

from __future__ import annotations

import logging


DEFAULT_LOG_LEVEL = "INFO"
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def configure_logging(configured_level: str = DEFAULT_LOG_LEVEL) -> str:
    """Configure the root logger from the supplied non-secret log level."""
    configured_name = configured_level.strip().upper()
    level_name = configured_name if configured_name in VALID_LOG_LEVELS else DEFAULT_LOG_LEVEL
    root = logging.getLogger()
    root.setLevel(getattr(logging, level_name))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        root.addHandler(handler)
    return level_name
