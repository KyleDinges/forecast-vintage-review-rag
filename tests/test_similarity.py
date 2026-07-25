import numpy as np
import pytest

from forecast_vintage_review.similarity import normalized_dot_product


def test_normalized_dot_product_is_cosine_for_unit_vectors() -> None:
    left = np.array([1.0, 0.0])
    right = np.array([0.6, 0.8])

    assert normalized_dot_product(left, right) == pytest.approx(0.6)
