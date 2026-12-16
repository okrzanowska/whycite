"""The Method interface: how attribution scores are computed."""

from collections.abc import Sequence
from typing import Protocol

from whycite.backends.base import Backend
from whycite.core.models import Sentence, Source
from whycite.registry import Registry
from whycite.scorers.base import Scorer


class Method(Protocol):
    """An attribution method, e.g. embedding similarity or leave-one-out."""

    def attribute(
        self,
        *,
        query: str,
        sources: Sequence[Source],
        answer: str,
        sentences: Sequence[Sentence],
        backend: Backend,
        scorer: Scorer,
    ) -> list[list[float]]:
        """Score the influence of every source on every answer sentence.

        Methods that do not call an LLM (for example embedding similarity) may
        ignore `backend` and `scorer`.

        Args:
            query: The user question.
            sources: The retrieved sources, in the order the LLM saw them.
            answer: The answer to attribute.
            sentences: Segments of `answer` to score separately.
            backend: The LLM used to generate perturbed answers.
            scorer: Measures how much a perturbed answer differs from the original.

        Returns:
            A matrix with one row per sentence and one column per source, in the
            same shape as `AttributionResult.scores`. Higher means more influence.
        """
        ...


registry: Registry[Method] = Registry("method")
