"""Explicit vector-similarity operations used by retrieval components."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


Vector = Sequence[float] | np.ndarray


def normalized_dot_product(left: Vector, right: Vector) -> float:
    """Return cosine similarity for inputs already known to be L2-normalized."""
    left_vector = np.asarray(left, dtype=float)
    right_vector = np.asarray(right, dtype=float)
    return float(left_vector @ right_vector)
