"""The Scorer interface: how much an answer changed after a perturbation."""

from typing import Protocol

from whycite.core.models import Generation
from whycite.registry import Registry


class Scorer(Protocol):
    """Anything that measures how similar two LLM responses are.

    Methods such as leave-one-out generate the answer again without one source
    and use a scorer to see how much the answer changed.
    """

    def compare(self, original: Generation, perturbed: Generation) -> float:
        """Compare the original response with a response to a perturbed prompt.

        Args:
            original: Response generated with all sources.
            perturbed: Response generated with some sources removed or changed.

        Returns:
            Similarity between 0.0 (completely different) and 1.0 (identical).
        """
        ...


registry: Registry[Scorer] = Registry("scorer")
