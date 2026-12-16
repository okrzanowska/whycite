"""Vector helpers in pure Python, so the core needs no numpy."""

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine of the angle between two vectors.

    Args:
        a: First vector.
        b: Second vector, with the same length as `a`.

    Returns:
        A value from -1.0 to 1.0; 1.0 means the vectors point the same way.
        If either vector is all zeros, 0.0 is returned, because the angle is
        undefined and an empty text should not look similar to anything.

    Raises:
        ValueError: If the vectors have different lengths.

    Example:
        >>> cosine_similarity([1.0, 0.0], [2.0, 0.0])
        1.0
        >>> cosine_similarity([1.0, 0.0], [0.0, 3.0])
        0.0
    """
    if len(a) != len(b):
        raise ValueError(f"Vectors must have the same length, got {len(a)} and {len(b)}")
    norm_a = math.sqrt(math.fsum(x * x for x in a))
    norm_b = math.sqrt(math.fsum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    # Rounding can push the result slightly outside [-1, 1]; clamp it back.
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
