"""The public entry point: `attribute()`."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from whycite.backends import Backend, BackendError
from whycite.backends import registry as backends
from whycite.cache import CachedBackend
from whycite.core.models import AttributionResult, Generation, Source
from whycite.core.prompt import build_prompt
from whycite.embedders import Embedder
from whycite.embedders import registry as embedders
from whycite.methods import Method
from whycite.methods import registry as methods
from whycite.registry import Registry
from whycite.scorers import Scorer
from whycite.scorers import registry as scorers
from whycite.segmentation import Segmenter
from whycite.segmentation import registry as segmenters

T = TypeVar("T")

# Plugins that are built from another plugin: their factory needs `embedder=`.
_NEEDS_EMBEDDER = {"embedding", "embedding_similarity"}
# Methods that call the LLM many times and accept `max_workers=`.
_PARALLEL_METHODS = {"judge", "loo"}


class _MissingBackend:
    """Placeholder used when no `llm` is given; fails only if a method calls it."""

    def generate(self, prompt: str) -> Generation:
        raise BackendError("This method needs an LLM: pass llm=, e.g. llm='ollama:llama3.2'")


class _LazyScorer:
    """Builds the real scorer on first use, so methods that never score need no embedder."""

    def __init__(self, factory: Callable[[], Scorer]) -> None:
        self._factory = factory
        self._scorer: Scorer | None = None

    def compare(self, original: Generation, perturbed: Generation) -> float:
        if self._scorer is None:
            self._scorer = self._factory()
        return self._scorer.compare(original, perturbed)


def _from_spec(spec: str, registry: Registry[T], **kwargs: Any) -> T:
    """Create a plugin from ``"name"`` or ``"name:model"``.

    Only the first colon separates the name, because model names such as
    ``llama3.2:3b`` contain colons themselves.
    """
    name, _, model = spec.partition(":")
    if model:
        kwargs["model"] = model
    return registry.create(name, **kwargs)


def _to_sources(sources: Sequence[str | Source]) -> tuple[Source, ...]:
    """Wrap plain strings as sources with ids "1", "2", ... ; keep `Source` objects."""
    return tuple(
        source if isinstance(source, Source) else Source(id=str(position), text=source)
        for position, source in enumerate(sources, start=1)
    )


def attribute(
    query: str,
    sources: Sequence[str | Source],
    *,
    answer: str | None = None,
    llm: str | Backend | None = None,
    method: str | Method = "judge",
    scorer: str | Scorer = "embedding_similarity",
    embedder: str | Embedder | None = None,
    segmenter: str | Segmenter = "sentences",
    cache: str | Path | None = None,
    max_workers: int = 1,
) -> AttributionResult:
    """Find out which sources influenced each sentence of an LLM answer.

    Args:
        query: The user question.
        sources: Retrieved chunks, as strings or `Source` objects, in the order
            the LLM saw them.
        answer: The answer to attribute. If missing, it is generated with `llm`
            using the same prompt that leave-one-out uses.
        llm: Backend as ``"name:model"`` (e.g. ``"ollama:llama3.2"``) or an
            object. Needed to generate the answer and by the ``"loo"`` and
            ``"judge"`` methods.
        method: ``"judge"`` (default; support: does the source state it?
            best for finding hallucinations, P(yes) in [0, 1]), ``"loo"``
            (black-box influence: does the model say it because of the
            source?) or ``"embedding"`` (cheap similarity baseline), or a
            `Method` object. The default was ``"loo"`` before version 0.2.0;
            ``"judge"`` did much better in the HotpotQA benchmark.
        scorer: How ``"loo"`` compares answers; ``"embedding_similarity"``
            by default.
        embedder: Embedder as ``"name:model"`` (e.g.
            ``"ollama:nomic-embed-text"``) or an object. Needed by the
            ``"embedding"`` method and by ``"loo"`` with the default
            ``"embedding_similarity"`` scorer; ``"judge"`` needs none.
        segmenter: ``"sentences"`` (default) or ``"whole"`` for one score row
            for the whole answer, or a `Segmenter` object.
        cache: Path of a SQLite file that caches LLM calls across runs.
        max_workers: How many LLM calls ``"judge"`` and ``"loo"`` may run at
            the same time, in threads. Helps most with API backends, which
            spend their time waiting for the network; with a local Ollama
            server, 4 workers made ``"judge"`` about 3x faster. Scores can
            move slightly (up to 0.02 in that test) because the server batches
            requests. 1 (default) makes one call after another. A custom
            `llm` object must then be thread-safe. Other methods ignore it,
            including custom ones registered under their own name. For a
            `Method` object, set it on the object instead, e.g.
            ``JudgeMethod(max_workers=4)``.

    Returns:
        Scores of every source for every answer sentence.

    Raises:
        ValueError: If a needed `llm` or `embedder` is missing, a name is
            unknown, `max_workers` is less than 1, or `max_workers` is given
            together with a `Method` object.
        BackendError: If an LLM call fails.

    Example:
        >>> from whycite.backends import FakeBackend
        >>> result = attribute(
        ...     "When was the eclipse?",
        ...     sources=["The eclipse was in April 2024.", "Cats sleep a lot."],
        ...     answer="It was in April 2024.",
        ...     llm=FakeBackend({"Source: The eclipse": "Yes"}, default="No"),
        ... )
        >>> result.top_sources(0, k=1)[0][0].text
        'The eclipse was in April 2024.'
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if max_workers != 1 and not isinstance(method, str):
        raise ValueError(
            "max_workers= only applies to methods given by name; for a Method object "
            "set it on the object, e.g. JudgeMethod(max_workers=4)"
        )
    source_objects = _to_sources(sources)

    def get_embedder() -> Embedder:
        if embedder is None:
            raise ValueError(
                "This method or scorer needs embeddings: pass embedder=, "
                "e.g. embedder='ollama:nomic-embed-text'"
            )
        return _from_spec(embedder, embedders) if isinstance(embedder, str) else embedder

    def build(spec: str, registry: Registry[T]) -> T:
        if spec.partition(":")[0] in _NEEDS_EMBEDDER:
            return _from_spec(spec, registry, embedder=get_embedder())
        return _from_spec(spec, registry)

    backend: Backend
    if llm is None:
        backend = _MissingBackend()
    else:
        backend = _from_spec(llm, backends) if isinstance(llm, str) else llm
        if cache is not None:
            backend = CachedBackend(backend, path=cache)
        else:
            # In-memory cache for this call only: when the answer is generated here,
            # the leave-one-out baseline uses the same prompt and costs nothing.
            backend = CachedBackend(backend, namespace="whycite.attribute")

    if answer is None and llm is None:
        raise ValueError("No answer given: pass answer=, or llm= to generate one")

    method_object: Method
    if isinstance(method, str) and method.partition(":")[0] in _PARALLEL_METHODS:
        method_object = _from_spec(method, methods, max_workers=max_workers)
    elif isinstance(method, str):
        method_object = build(method, methods)  # e.g. "embedding": no LLM calls to spread
    else:
        method_object = method
    segmenter_object = (
        _from_spec(segmenter, segmenters) if isinstance(segmenter, str) else segmenter
    )
    scorer_object: Scorer
    if isinstance(scorer, str):
        scorer_name = scorer
        scorer_object = _LazyScorer(lambda: build(scorer_name, scorers))
    else:
        scorer_object = scorer

    try:
        if answer is None:
            answer = backend.generate(build_prompt(query, source_objects)).text
        sentences = tuple(segmenter_object.split(answer))
        scores = method_object.attribute(
            query=query,
            sources=source_objects,
            answer=answer,
            sentences=sentences,
            backend=backend,
            scorer=scorer_object,
        )
    finally:
        if isinstance(backend, CachedBackend):
            backend.close()

    return AttributionResult(
        query=query,
        answer=answer,
        sources=source_objects,
        sentences=sentences,
        scores=tuple(tuple(row) for row in scores),
        method=method if isinstance(method, str) else type(method).__name__,
    )
