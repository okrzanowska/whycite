import dataclasses
import json

import pytest

from whycite import AttributionResult, Sentence, Source

ANSWER = "The eclipse was in 2024. It lasted four minutes."

SOURCES = (
    Source(id="a", text="A total eclipse happened in April 2024.", metadata={"url": "x.org"}),
    Source(id="b", text="Totality lasted about four minutes."),
    Source(id="c", text="Cats sleep a lot."),
)

SENTENCES = (
    Sentence(index=0, text="The eclipse was in 2024.", start=0, end=24),
    Sentence(index=1, text="It lasted four minutes.", start=25, end=48),
)

SCORES = (
    (0.9, 0.1, 0.0),
    (0.2, 0.8, 0.0),
)


def make_result(**overrides: object) -> AttributionResult:
    fields: dict[str, object] = {
        "query": "When was the eclipse?",
        "answer": ANSWER,
        "sources": SOURCES,
        "sentences": SENTENCES,
        "scores": SCORES,
        "method": "test",
    }
    fields.update(overrides)
    return AttributionResult(**fields)  # type: ignore[arg-type]


def test_valid_result_is_created() -> None:
    result = make_result()
    assert result.scores[1][1] == 0.8


def test_result_is_immutable() -> None:
    result = make_result()
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.method = "other"  # type: ignore[misc]


def test_source_metadata_defaults_to_empty() -> None:
    assert Source(id="x", text="t").metadata == {}


def test_duplicate_source_ids_are_rejected() -> None:
    sources = (Source(id="a", text="one"), Source(id="a", text="two"))
    with pytest.raises(ValueError, match="unique"):
        make_result(sources=sources, scores=((0.0, 0.0), (0.0, 0.0)))


def test_sentence_must_match_its_span_in_answer() -> None:
    wrong = (Sentence(index=0, text="Wrong text.", start=0, end=24), SENTENCES[1])
    with pytest.raises(ValueError, match="does not match"):
        make_result(sentences=wrong)


def test_sentence_indexes_must_follow_positions() -> None:
    shuffled = (SENTENCES[1], SENTENCES[0])
    with pytest.raises(ValueError, match="has index"):
        make_result(sentences=shuffled)


def test_score_rows_must_match_sentences() -> None:
    with pytest.raises(ValueError, match="score rows"):
        make_result(scores=SCORES[:1])


def test_score_columns_must_match_sources() -> None:
    with pytest.raises(ValueError, match="one per source"):
        make_result(scores=((0.9, 0.1), (0.2, 0.8)))


def test_top_sources_are_sorted_and_limited() -> None:
    top = make_result().top_sources(sentence_index=1, k=2)
    assert [(source.id, score) for source, score in top] == [("b", 0.8), ("a", 0.2)]


def test_top_sources_keeps_source_order_on_ties() -> None:
    top = make_result().top_sources(sentence_index=0, k=3)
    assert [source.id for source, _ in top] == ["a", "b", "c"]
    tied = make_result(scores=((0.5, 0.5, 0.5), (0.0, 0.0, 0.0))).top_sources(0)
    assert [source.id for source, _ in tied] == ["a", "b", "c"]


def test_support_is_the_best_source_score() -> None:
    result = make_result()
    assert result.support(0) == 0.9
    assert result.support(1) == 0.8


def test_unsupported_returns_sentences_below_threshold() -> None:
    result = make_result(scores=((0.9, 0.1, 0.0), (0.05, 0.02, 0.0)))
    assert result.unsupported(threshold=0.1) == [SENTENCES[1]]
    assert result.unsupported(threshold=0.95) == list(SENTENCES)
    assert result.unsupported(threshold=0.0) == []


def test_score_equal_to_threshold_counts_as_supported() -> None:
    result = make_result(scores=((0.5, 0.0, 0.0), (0.5, 0.0, 0.0)))
    assert result.unsupported(threshold=0.5) == []


def test_negative_scores_work_with_negative_thresholds() -> None:
    result = make_result(scores=((-0.2, -0.5, -0.9), (-0.01, -0.3, -0.4)))
    assert result.unsupported(threshold=-0.1) == [SENTENCES[0]]


def test_without_sources_every_sentence_is_unsupported() -> None:
    result = make_result(sources=(), scores=((), ()))
    assert result.support(0) == float("-inf")
    assert result.unsupported(threshold=-1e9) == list(SENTENCES)


def test_to_dict_is_json_serializable_and_complete() -> None:
    data = make_result().to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["sources"][0] == {
        "id": "a",
        "text": SOURCES[0].text,
        "metadata": {"url": "x.org"},
    }
    assert data["sentences"][1] == {
        "index": 1,
        "text": "It lasted four minutes.",
        "start": 25,
        "end": 48,
    }
    assert data["scores"] == [[0.9, 0.1, 0.0], [0.2, 0.8, 0.0]]
