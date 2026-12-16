"""Core data models shared by backends, methods, scorers and visualizations."""

import importlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Source:
    """A retrieved piece of context (a chunk) that the LLM could use to answer.

    Attributes:
        id: Identifier unique within one attribution run, e.g. a chunk or document id.
        text: The text passed to the LLM as context.
        metadata: Optional extra information, e.g. the document title or URL.
            Values should be JSON-serializable if you plan to call
            `AttributionResult.to_dict()`.
    """

    id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Sentence:
    """A segment of the answer that receives its own attribution scores.

    Character offsets let visualizations highlight the exact span in the answer,
    even when the same sentence text appears more than once.

    Attributes:
        index: Position of the sentence in the answer, starting at 0.
        text: The sentence text, equal to `answer[start:end]`.
        start: Offset of the first character in the answer.
        end: Offset one past the last character in the answer.
    """

    index: int
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Generation:
    """One LLM response returned by a backend.

    Attributes:
        text: The generated text.
        token_logprobs: Log-probability of each generated token, if the backend
            exposes them. ``None`` means the backend does not provide logprobs
            (for example Anthropic models), so logprob-based scorers cannot be used.
        tokens: Text of each generated token, aligned with `token_logprobs`, if
            the backend exposes it. Lets methods find the logprob of a specific
            word, e.g. "yes" in a yes/no answer.
    """

    text: str
    token_logprobs: tuple[float, ...] | None = None
    tokens: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class AttributionResult:
    """Attribution scores of every source for every answer sentence.

    `scores[i][j]` is the influence of `sources[j]` on `sentences[i]`. Higher means
    more influence; the scale depends on the method that produced the result.
    Answer-level attribution is the special case of a single sentence that spans
    the whole answer.

    Attributes:
        query: The user question.
        answer: The LLM answer that was attributed.
        sources: The retrieved sources, in the order the LLM saw them.
        sentences: The answer segments that were scored.
        scores: A matrix with one row per sentence and one column per source.
        method: Name of the attribution method, e.g. ``"loo"``.

    Raises:
        ValueError: If source ids repeat, a sentence does not match its span in the
            answer, or the score matrix shape does not match sentences x sources.
    """

    query: str
    answer: str
    sources: tuple[Source, ...]
    sentences: tuple[Sentence, ...]
    scores: tuple[tuple[float, ...], ...]
    method: str

    def __post_init__(self) -> None:
        """Validate that sources, sentences and scores are consistent."""
        ids = [source.id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Source ids must be unique, got {ids}")

        for position, sentence in enumerate(self.sentences):
            if sentence.index != position:
                raise ValueError(f"Sentence at position {position} has index {sentence.index}")
            if self.answer[sentence.start : sentence.end] != sentence.text:
                raise ValueError(
                    f"Sentence {sentence.index} text does not match "
                    f"answer[{sentence.start}:{sentence.end}]"
                )

        if len(self.scores) != len(self.sentences):
            raise ValueError(
                f"Expected {len(self.sentences)} score rows (one per sentence), "
                f"got {len(self.scores)}"
            )
        for row_index, row in enumerate(self.scores):
            if len(row) != len(self.sources):
                raise ValueError(
                    f"Score row {row_index} has {len(row)} values, "
                    f"expected {len(self.sources)} (one per source)"
                )

    def top_sources(self, sentence_index: int, k: int = 3) -> list[tuple[Source, float]]:
        """Return the `k` most influential sources for one sentence.

        Args:
            sentence_index: Index of the sentence in `sentences`.
            k: Maximum number of sources to return.

        Returns:
            Pairs of (source, score), sorted from the highest score. Ties keep the
            original source order.
        """
        row = self.scores[sentence_index]
        ranked = sorted(zip(self.sources, row, strict=True), key=lambda pair: -pair[1])
        return ranked[:k]

    def support(self, sentence_index: int) -> float:
        """Return how strongly the best source supports one sentence.

        Args:
            sentence_index: Index of the sentence in `sentences`.

        Returns:
            The highest score in the sentence's row, or ``-inf`` if there are no
            sources, so that a sentence without sources is below any threshold.
        """
        return max(self.scores[sentence_index], default=float("-inf"))

    def unsupported(self, threshold: float) -> list[Sentence]:
        """Return answer sentences that no source supports: possible hallucinations.

        A sentence is unsupported when its best source scores below `threshold`.
        There is no default threshold on purpose: score scales differ between
        methods (leave-one-out is near 0 for "no influence", while embedding
        similarity depends on the embedding model). Inspect `support()` values
        to choose one.

        Args:
            threshold: Minimum score of the best source for a sentence to count
                as supported.

        Returns:
            The unsupported sentences, in answer order.
        """
        return [sentence for sentence in self.sentences if self.support(sentence.index) < threshold]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the result.

        Returns:
            A dictionary with plain lists, strings and numbers only, as long as
            source metadata is JSON-serializable.
        """
        return {
            "query": self.query,
            "answer": self.answer,
            "method": self.method,
            "sources": [
                {"id": s.id, "text": s.text, "metadata": dict(s.metadata)} for s in self.sources
            ],
            "sentences": [
                {"index": s.index, "text": s.text, "start": s.start, "end": s.end}
                for s in self.sentences
            ],
            "scores": [list(row) for row in self.scores],
        }

    def to_html(
        self, path: str | os.PathLike[str] | None = None, *, threshold: float | None = None
    ) -> str:
        """Return the result as a self-contained HTML page, optionally saving it.

        Args:
            path: If given, the page is also written to this file (UTF-8).
            threshold: If given, sentences below it are marked as unsupported.

        Returns:
            The HTML document.
        """
        from whycite.viz.html import render_document

        document = render_document(self, threshold=threshold)
        if path is not None:
            Path(path).write_text(document, encoding="utf-8")
        return document

    def show(self, threshold: float | None = None) -> None:
        """Display the result in a Jupyter notebook.

        Args:
            threshold: If given, sentences below it are marked as unsupported.

        Raises:
            ImportError: If IPython is not installed (outside Jupyter); use
                `to_html()` instead.
        """
        from whycite.viz.html import render_fragment

        try:
            display = importlib.import_module("IPython.display")
        except ImportError as error:
            raise ImportError(
                "show() needs IPython, which Jupyter provides. "
                "Outside a notebook use result.to_html('report.html')."
            ) from error
        display.display(display.HTML(render_fragment(self, threshold=threshold)))

    def _repr_html_(self) -> str:
        """Let Jupyter render the result automatically when it is the cell's last value."""
        from whycite.viz.html import render_fragment

        return render_fragment(self)
