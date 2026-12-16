"""The Embedder interface: how texts are turned into vectors."""

from collections.abc import Sequence
from typing import Protocol

from whycite.registry import Registry


class Embedder(Protocol):
    """Anything that turns texts into embedding vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed several texts at once.

        Args:
            texts: The texts to embed.

        Returns:
            One vector per text, in the same order. All vectors have the same length.
        """
        ...


registry: Registry[Embedder] = Registry("embedder")
