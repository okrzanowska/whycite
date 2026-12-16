"""Rule-based sentence splitting with the standard library only."""

import re

from whycite.core.models import Sentence
from whycite.segmentation.base import registry

# Sentence-ending punctuation, optionally followed by closing quotes or brackets,
# and then whitespace. "3.14" is never split because no whitespace follows the dot.
_BOUNDARY = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
# List markers such as "- ", "* ", "• ", "1. " or "2) " at the start of a line.
_LIST_MARKER = re.compile(r"(?:[-*•]|\d+[.)])\s+")
# Trailing closing quotes or brackets, removed before checking for an abbreviation.
_CLOSERS = "\"'”’)]"

# Lowercase words after which a dot does not end a sentence.
ABBREVIATIONS = frozenset(
    {
        "a.m.",
        "approx.",
        "dr.",
        "e.g.",
        "etc.",
        "fig.",
        "i.e.",
        "inc.",
        "jr.",
        "ltd.",
        "mr.",
        "mrs.",
        "ms.",
        "no.",
        "p.m.",
        "prof.",
        "sr.",
        "st.",
        "u.k.",
        "u.s.",
        "vs.",
    }
)


def _is_abbreviation(text: str, start: int, dot_end: int) -> bool:
    """Return True if the word ending at `dot_end` is an abbreviation or an initial."""
    word = text[start:dot_end].split()[-1].rstrip(_CLOSERS).lower()
    return word in ABBREVIATIONS or re.fullmatch(r"[a-z]\.", word) is not None


def _span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim whitespace from both ends of text[start:end]; None if nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def split_sentences(text: str) -> list[Sentence]:
    """Split text into sentences, keeping character offsets.

    A sentence ends at ``.``, ``!``, ``?`` or ``…`` followed by whitespace, or at
    a line break. Dots after common abbreviations (``e.g.``, ``Dr.``) and single
    initials (``J. Smith``) do not end a sentence. List markers at the start of a
    line are left out of the sentence text.

    Args:
        text: The text to split.

    Returns:
        Sentences in order with ``text[start:end] == sentence.text``.

    Example:
        >>> [s.text for s in split_sentences("Dr. Smith saw it. It was 3.5 min long!")]
        ['Dr. Smith saw it.', 'It was 3.5 min long!']
    """
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):
        start, line_end = line.start(), line.end()
        while start < line_end and text[start].isspace():
            start += 1
        marker = _LIST_MARKER.match(text, start, line_end)
        if marker:
            start = marker.end()

        for boundary in _BOUNDARY.finditer(text, start, line_end):
            if _is_abbreviation(text, start, boundary.end()):
                continue
            span = _span(text, start, boundary.end())
            if span:
                spans.append(span)
            start = boundary.end()

        span = _span(text, start, line_end)
        if span:
            spans.append(span)

    return [
        Sentence(index=index, text=text[start:end], start=start, end=end)
        for index, (start, end) in enumerate(spans)
    ]


class RegexSegmenter:
    """Default segmenter: rule-based sentence splitting, see `split_sentences`."""

    def split(self, text: str) -> list[Sentence]:
        """Split the text into sentences."""
        return split_sentences(text)


class WholeAnswerSegmenter:
    """Treat the whole answer as one segment, for answer-level attribution."""

    def split(self, text: str) -> list[Sentence]:
        """Return one segment with the answer, without surrounding whitespace."""
        span = _span(text, 0, len(text))
        if span is None:
            return []
        start, end = span
        return [Sentence(index=0, text=text[start:end], start=start, end=end)]


registry.register("sentences", RegexSegmenter)
registry.register("whole", WholeAnswerSegmenter)
