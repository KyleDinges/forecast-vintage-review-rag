import numpy as np
import pytest

from forecast_vintage_review.similarity import cosine_similarity, normalized_dot_product


def test_normalized_dot_product_is_cosine_for_unit_vectors() -> None:
    left = np.array([1.0, 0.0])
    right = np.array([0.6, 0.8])

    assert normalized_dot_product(left, right) == pytest.approx(0.6)
    assert normalized_dot_product(left, right) == pytest.approx(
        cosine_similarity(left, right)
    )


def test_cosine_similarity_normalizes_unknown_vector_magnitudes() -> None:
    assert cosine_similarity([2.0, 0.0], [3.0, 4.0]) == pytest.approx(0.6)


def test_cosine_similarity_returns_zero_for_a_zero_vector() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
