import math

import pytest

from whycite.core.vectors import cosine_similarity


def test_same_direction_is_one() -> None:
    assert cosine_similarity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)


def test_opposite_direction_is_minus_one() -> None:
    assert cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_orthogonal_is_zero() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 5.0]) == 0.0


def test_known_angle() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 1.0]) == pytest.approx(math.sqrt(2) / 2)


def test_zero_vector_gives_zero() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 1.0], [0.0, 0.0]) == 0.0


def test_result_stays_within_bounds() -> None:
    vector = [0.1] * 1000
    assert -1.0 <= cosine_similarity(vector, vector) <= 1.0


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        cosine_similarity([1.0], [1.0, 2.0])
