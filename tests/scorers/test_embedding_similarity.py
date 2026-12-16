from collections.abc import Sequence

import pytest

from whycite import Generation, Sentence, Source
from whycite.backends import FakeBackend
from whycite.embedders import FakeEmbedder
from whycite.methods import LeaveOneOutMethod
from whycite.scorers import EmbeddingSimilarityScorer, Scorer, registry


class FixedEmbedder:
    """Returns preset vectors and records every call."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors[text] for text in texts]


def test_identical_meaning_is_one_and_unrelated_is_zero() -> None:
    scorer = EmbeddingSimilarityScorer(FixedEmbedder({"a": [1.0, 0.0], "b": [0.0, 1.0]}))
    assert scorer.compare(Generation("a"), Generation("a")) == pytest.approx(1.0)
    assert scorer.compare(Generation("a"), Generation("b")) == 0.0


def test_negative_similarity_is_clamped_to_zero() -> None:
    scorer = EmbeddingSimilarityScorer(FixedEmbedder({"up": [1.0], "down": [-1.0]}))
    assert scorer.compare(Generation("up"), Generation("down")) == 0.0


def test_each_text_is_embedded_only_once() -> None:
    embedder = FixedEmbedder({"s1": [1.0, 0.0], "s2": [0.0, 1.0], "new": [1.0, 1.0]})
    scorer = EmbeddingSimilarityScorer(embedder)

    scorer.compare(Generation("s1"), Generation("new"))
    scorer.compare(Generation("s2"), Generation("new"))
    scorer.compare(Generation("s1"), Generation("new"))

    assert embedder.calls == [["s1", "new"], ["s2"]]


def test_equal_texts_are_sent_once() -> None:
    embedder = FixedEmbedder({"same": [1.0]})
    EmbeddingSimilarityScorer(embedder).compare(Generation("same"), Generation("same"))
    assert embedder.calls == [["same"]]


def test_registered_as_embedding_similarity() -> None:
    scorer: Scorer = registry.create("embedding_similarity", embedder=FakeEmbedder())
    assert isinstance(scorer, EmbeddingSimilarityScorer)


def test_loo_with_embedding_scorer_finds_the_true_sources() -> None:
    """LOO now works end-to-end with built-in parts only (fake LLM and fake embedder)."""
    date = "The eclipse was in April 2024."
    length = "Totality lasted four minutes."
    sources = [
        Source(id="date", text="A total solar eclipse happened in April 2024."),
        Source(id="length", text="Totality lasted about four minutes."),
        Source(id="cats", text="Cats sleep for most of the day."),
    ]

    def fake_llm(prompt: str) -> str:
        parts = [
            part
            for needle, part in (("April 2024", date), ("four minutes", length))
            if needle in prompt
        ]
        return " ".join(parts) or "I don't know."

    backend = FakeBackend(fake_llm)

    scores = LeaveOneOutMethod().attribute(
        query="When was the eclipse and how long was it?",
        sources=sources,
        answer=f"{date} {length}",
        sentences=[
            Sentence(index=0, text=date, start=0, end=30),
            Sentence(index=1, text=length, start=31, end=60),
        ],
        backend=backend,
        scorer=EmbeddingSimilarityScorer(FakeEmbedder()),
    )

    assert scores[0].index(max(scores[0])) == 0
    assert scores[1].index(max(scores[1])) == 1
    assert scores[0][2] == pytest.approx(0.0, abs=1e-9)
    assert scores[1][2] == pytest.approx(0.0, abs=1e-9)
    assert all(-1.0 <= score <= 1.0 for row in scores for score in row)
