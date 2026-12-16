from collections.abc import Sequence

from whycite import AttributionResult, Sentence, Source
from whycite.backends import FakeBackend
from whycite.embedders import FakeEmbedder
from whycite.methods import EmbeddingMethod, Method, registry
from whycite.scorers import Scorer

ANSWER = "The eclipse was in April 2024. Totality lasted four minutes."
SENTENCES = [
    Sentence(index=0, text="The eclipse was in April 2024.", start=0, end=30),
    Sentence(index=1, text="Totality lasted four minutes.", start=31, end=60),
]
SOURCES = [
    Source(id="date", text="A total solar eclipse happened in April 2024."),
    Source(id="length", text="Totality lasted about four minutes in some places."),
    Source(id="cats", text="Cats sleep for most of the day."),
]


class NeverCalledScorer:
    def compare(self, original: object, perturbed: object) -> float:
        raise AssertionError("the embedding method must not use the scorer")


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[Sequence[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(texts)
        return super().embed(texts)


def run(method: Method, backend: FakeBackend | None = None) -> list[list[float]]:
    # Parameters typed as `object` accept any Generation, so this is a valid Scorer.
    scorer: Scorer = NeverCalledScorer()
    return method.attribute(
        query="When was the eclipse and how long was it?",
        sources=SOURCES,
        answer=ANSWER,
        sentences=SENTENCES,
        backend=backend or FakeBackend(),
        scorer=scorer,
    )


def test_each_sentence_is_most_similar_to_its_true_source() -> None:
    scores = run(EmbeddingMethod(FakeEmbedder()))

    assert len(scores) == 2
    assert all(len(row) == 3 for row in scores)
    assert scores[0].index(max(scores[0])) == 0  # date sentence -> "date" source
    assert scores[1].index(max(scores[1])) == 1  # length sentence -> "length" source
    assert all(-1.0 <= score <= 1.0 for row in scores for score in row)


def test_uses_one_embedder_call_and_no_llm_calls() -> None:
    embedder = CountingEmbedder()
    backend = FakeBackend()

    run(EmbeddingMethod(embedder), backend)

    assert len(embedder.calls) == 1
    assert list(embedder.calls[0]) == [s.text for s in SENTENCES] + [s.text for s in SOURCES]
    assert backend.calls == []


def test_no_sentences_gives_empty_matrix_without_embedding() -> None:
    embedder = CountingEmbedder()
    method = EmbeddingMethod(embedder)
    scores = method.attribute(
        query="q",
        sources=SOURCES,
        answer="",
        sentences=[],
        backend=FakeBackend(),
        scorer=NeverCalledScorer(),
    )
    assert scores == []
    assert embedder.calls == []


def test_registered_as_embedding() -> None:
    method: Method = registry.create("embedding", embedder=FakeEmbedder())
    assert isinstance(method, EmbeddingMethod)


def test_end_to_end_result_points_to_the_right_sources() -> None:
    """The first full attribution: method scores go straight into AttributionResult."""
    result = AttributionResult(
        query="When was the eclipse and how long was it?",
        answer=ANSWER,
        sources=tuple(SOURCES),
        sentences=tuple(SENTENCES),
        scores=tuple(tuple(row) for row in run(EmbeddingMethod(FakeEmbedder()))),
        method="embedding",
    )

    assert result.top_sources(0, k=1)[0][0].id == "date"
    assert result.top_sources(1, k=1)[0][0].id == "length"
    # The unrelated source can still share words like "the", but it never wins.
    assert all(row[2] < max(row) for row in result.scores)
