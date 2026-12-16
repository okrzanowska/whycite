"""The Segmenter interface: how an answer is split into scored parts."""

from typing import Protocol

from whycite.core.models import Sentence
from whycite.registry import Registry


class Segmenter(Protocol):
    """Anything that splits an answer into sentences (or other claims) with offsets."""

    def split(self, text: str) -> list[Sentence]:
        """Split the text into segments.

        Args:
            text: The answer to split.

        Returns:
            Segments in order, indexed from 0, each with ``text[start:end] == sentence.text``.
        """
        ...


registry: Registry[Segmenter] = Registry("segmenter")
