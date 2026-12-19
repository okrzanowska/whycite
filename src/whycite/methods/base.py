"""The Method interface: how attribution scores are computed."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from whycite.backends.base import Backend
from whycite.core.models import Generation, Sentence, Source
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


def generate_all(
    backend: Backend, prompts: Sequence[str], max_workers: int = 1
) -> list[Generation]:
    """Generate a response for every prompt, optionally in parallel threads.

    Threads help because an LLM call mostly waits for the network or a local
    server, and waiting releases Python's GIL. `ThreadPoolExecutor.map` returns
    results in prompt order, so the output is the same as with a plain loop for
    a deterministic backend. A server that batches simultaneous requests can
    round slightly differently: with Ollama and llama3.2 the answers were the
    same, but yes/no probabilities moved by up to 0.02.
    With more than one worker the backend is called from several threads at
    once, so it must be thread-safe. The built-in Ollama and OpenAI backends
    are; `CachedBackend` is too, as long as the backend it wraps is. If a call
    fails, calls that have not started yet are cancelled, but calls already
    running (at most ``max_workers - 1``) still finish.

    Args:
        backend: The LLM to call.
        prompts: The prompts, independent of each other.
        max_workers: How many calls may run at the same time. 1 (default)
            calls the backend in a plain loop, in order, without threads.

    Returns:
        One generation per prompt, in the order of `prompts`.

    Raises:
        ValueError: If `max_workers` is less than 1.

    Example:
        >>> from whycite.backends import FakeBackend
        >>> backend = FakeBackend(lambda prompt: prompt.upper())
        >>> [g.text for g in generate_all(backend, ["a", "b", "c"], max_workers=2)]
        ['A', 'B', 'C']
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if max_workers == 1 or len(prompts) <= 1:
        return [backend.generate(prompt) for prompt in prompts]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(backend.generate, prompts))
