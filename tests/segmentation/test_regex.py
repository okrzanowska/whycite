import pytest

from whycite import AttributionResult, Sentence
from whycite.segmentation import (
    RegexSegmenter,
    Segmenter,
    WholeAnswerSegmenter,
    registry,
    split_sentences,
)


def texts(text: str) -> list[str]:
    return [sentence.text for sentence in split_sentences(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("No final punctuation", ["No final punctuation"]),
        ("Wait… what?", ["Wait…", "what?"]),
        ("Pi is 3.14 here. Next.", ["Pi is 3.14 here.", "Next."]),
        ('He said "Stop." Then left.', ['He said "Stop."', "Then left."]),
        ("It ended (finally.) Good.", ["It ended (finally.)", "Good."]),
        ("Use tools, e.g. ruff. Done.", ["Use tools, e.g. ruff.", "Done."]),
        ("Dr. Smith and Mr. Jones met.", ["Dr. Smith and Mr. Jones met."]),
        ("J. R. R. Tolkien wrote it. Yes.", ["J. R. R. Tolkien wrote it.", "Yes."]),
        ("It is in the U.S. now. Ok.", ["It is in the U.S. now.", "Ok."]),
        (
            "Zaćmienie było w 2024 r. w kwietniu. Trwało 4 min.",
            ["Zaćmienie było w 2024 r. w kwietniu.", "Trwało 4 min."],
        ),
    ],
)
def test_sentence_boundaries(text: str, expected: list[str]) -> None:
    assert texts(text) == expected


def test_line_breaks_end_sentences_and_list_markers_are_dropped() -> None:
    answer = "Key facts:\n- The eclipse was in April\n* It lasted 4 minutes\n1. First\n2) Second"
    assert texts(answer) == [
        "Key facts:",
        "The eclipse was in April",
        "It lasted 4 minutes",
        "First",
        "Second",
    ]


def test_blank_lines_and_extra_spaces_are_ignored() -> None:
    assert texts("  First.   Second.  \n\n\n   Third.  ") == ["First.", "Second.", "Third."]


def test_empty_and_whitespace_text() -> None:
    assert split_sentences("") == []
    assert split_sentences(" \n\t ") == []


SAMPLES = [
    "One. Two! Three?",
    "  Spaced   out.  \n\n- bullet one\n- bullet two.  Next one.\n",
    'He said "Stop." Then e.g. Dr. Who left… ok?',
    "Zaćmienie było w 2024 r. Trwało 4 min.\r\nKoniec",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_offsets_always_match_the_text(text: str) -> None:
    sentences = split_sentences(text)
    assert [s.index for s in sentences] == list(range(len(sentences)))
    for sentence in sentences:
        assert text[sentence.start : sentence.end] == sentence.text
        assert sentence.text == sentence.text.strip()


@pytest.mark.parametrize("text", SAMPLES)
def test_output_is_accepted_by_attribution_result(text: str) -> None:
    sentences = tuple(split_sentences(text))
    AttributionResult(
        query="q",
        answer=text,
        sources=(),
        sentences=sentences,
        scores=tuple(() for _ in sentences),
        method="test",
    )


def test_whole_answer_segmenter() -> None:
    assert WholeAnswerSegmenter().split("  One. Two.\n") == [
        Sentence(index=0, text="One. Two.", start=2, end=11)
    ]
    assert WholeAnswerSegmenter().split("   ") == []


def test_registered_segmenters_satisfy_protocol() -> None:
    assert registry.names() == ["sentences", "whole"]
    segmenter: Segmenter = registry.create("sentences")
    assert isinstance(segmenter, RegexSegmenter)
    assert [s.text for s in segmenter.split("One. Two.")] == ["One.", "Two."]
