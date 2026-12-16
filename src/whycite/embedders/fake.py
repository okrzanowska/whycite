"""A deterministic bag-of-words embedder for tests and examples."""

import re
import zlib
from collections.abc import Sequence

from whycite.embedders.base import registry


class FakeEmbedder:
    """Embedder that counts words, without any model.

    Each lowercase word is hashed into one of `dimensions` positions and counted
    there. Texts that share words get similar vectors, which is enough to test
    attribution logic. The hash is `zlib.crc32`, not the built-in `hash()`,
    because Python randomizes `hash()` for strings on every run.

    Example:
        >>> embedder = FakeEmbedder(dimensions=8)
        >>> a, b = embedder.embed(["Eclipse in April", "april IN eclipse"])
        >>> a == b
        True
    """

    def __init__(self, dimensions: int = 64) -> None:
        """Create a fake embedder.

        Args:
            dimensions: Length of every vector.

        Raises:
            ValueError: If `dimensions` is not positive.
        """
        if dimensions < 1:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return a word-count vector for each text."""
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word.encode("utf-8")) % self.dimensions] += 1.0
            vectors.append(vector)
        return vectors


registry.register("fake", FakeEmbedder)
