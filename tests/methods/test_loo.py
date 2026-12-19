import re

import pytest

from whycite import Generation, Sentence, Source
from whycite.backends import FakeBackend
from whycite.core.prompt import build_prompt
from whycite.methods import LeaveOneOutMethod, Method, UnreliableAttributionWarning, registry

QUERY = "When was the eclipse and how long was it?"
SOURCES = [
    Source(id="date", text="A total solar eclipse happened in April 2024."),
    Source(id="length", text="Totality lasted about four minutes."),
    Source(id="cats", text="Cats sleep for most of the day."),
]
DATE = "The eclipse was in April 2024."
LENGTH = "Totality lasted four minutes."
ANSWER = f"{DATE} {LENGTH}"
SENTENCES = [
    Sentence(index=0, text=DATE, start=0, end=30),
    Sentence(index=1, text=LENGTH, start=31, end=60),
]


def fake_llm(prompt: str) -> str:
    """Says only what its sources support: the date needs "date", the length needs "length"."""
    parts = []
    if "April 2024" in prompt:
        parts.append(DATE)
    if "four minutes" in prompt:
        parts.append(LENGTH)
    return " ".join(parts) or "I don't know."


class WordOverlapScorer:
    """Share of the original's words that are still in the perturbed text."""

    def compare(self, original: Generation, perturbed: Generation) -> float:
        words = set(re.findall(r"\w+", original.text.lower()))
        kept = set(re.findall(r"\w+", perturbed.text.lower()))
        return len(words & kept) / len(words) if words else 1.0


class JaccardScorer:
    """Shared words over all words: a sentence is never fully similar to a longer answer."""

    def compare(self, original: Generation, perturbed: Generation) -> float:
        a = set(re.findall(r"\w+", original.text.lower()))
        b = set(re.findall(r"\w+", perturbed.text.lower()))
        return len(a & b) / len(a | b) if a | b else 1.0


def run(backend: FakeBackend, method: Method | None = None) -> list[list[float]]:
    return (method or LeaveOneOutMethod()).attribute(
        query=QUERY,
        sources=SOURCES,
        answer=ANSWER,
        sentences=SENTENCES,
        backend=backend,
        scorer=WordOverlapScorer(),
    )


def test_each_sentence_depends_only_on_its_source() -> None:
    scores = run(FakeBackend(fake_llm))

    date_row, length_row = scores
    assert date_row[0] == pytest.approx(1.0)  # without "date", the date sentence is gone
    assert date_row[1] == 0.0  # removing "length" keeps the date sentence
    assert date_row[2] == 0.0  # removing "cats" changes nothing
    assert length_row == pytest.approx([0.0, 1.0, 0.0])  # depends only on "length"


def test_irrelevant_source_scores_zero_with_a_length_sensitive_scorer() -> None:
    """Regression: the original answer is the baseline, so "nothing changed" means 0."""
    scores = LeaveOneOutMethod().attribute(
        query=QUERY,
        sources=SOURCES,
        answer=ANSWER,
        sentences=SENTENCES,
        backend=FakeBackend(fake_llm),
        scorer=JaccardScorer(),
    )
    assert [row[2] for row in scores] == [0.0, 0.0]  # removing "cats" changes nothing
    assert scores[0][0] > scores[0][1]
    assert scores[1][1] > scores[1][0]


def test_one_baseline_call_then_one_call_per_source() -> None:
    backend = FakeBackend(fake_llm)
    run(backend)

    baseline, *perturbed = backend.calls
    assert baseline == build_prompt(QUERY, SOURCES)
    assert len(perturbed) == len(SOURCES)
    for prompt, removed in zip(perturbed, SOURCES, strict=True):
        assert removed.text not in prompt
        assert prompt == build_prompt(QUERY, [s for s in SOURCES if s is not removed])


def test_hallucinated_sentence_scores_zero_for_every_source() -> None:
    """Regression: a sentence no source supports must not look influenced by all of them."""
    moon = "Moon rocks taste like cheese."
    # Jaccard is strict, so the made-up sentence alone lowers agreement below 0.8.
    scores = LeaveOneOutMethod(min_agreement=None).attribute(
        query=QUERY,
        sources=SOURCES,
        answer=f"{DATE} {moon}",
        sentences=[SENTENCES[0], Sentence(index=1, text=moon, start=31, end=60)],
        backend=FakeBackend(fake_llm),  # never says anything about the moon
        scorer=JaccardScorer(),
    )
    assert scores[1] == [0.0, 0.0, 0.0]
    assert scores[0][0] > 0.0


def test_duplicated_sources_hide_each_other() -> None:
    """Known LOO limitation, documented in the class docstring."""
    sources = [SOURCES[0], Source(id="copy", text=SOURCES[0].text)]
    scores = LeaveOneOutMethod().attribute(
        query=QUERY,
        sources=sources,
        answer=DATE,
        sentences=[SENTENCES[0]],
        backend=FakeBackend(fake_llm),
        scorer=WordOverlapScorer(),
    )
    assert scores == [[0.0, 0.0]]


def test_custom_template_is_used() -> None:
    backend = FakeBackend(fake_llm)
    run(backend, LeaveOneOutMethod(template="Q: {query}\n{sources}"))
    assert all(prompt.startswith(f"Q: {QUERY}\n") for prompt in backend.calls)


def test_no_sentences_makes_no_llm_calls() -> None:
    backend = FakeBackend(fake_llm)
    scores = LeaveOneOutMethod().attribute(
        query=QUERY,
        sources=SOURCES,
        answer="",
        sentences=[],
        backend=backend,
        scorer=WordOverlapScorer(),
    )
    assert scores == []
    assert backend.calls == []


def test_registered_as_loo() -> None:
    method: Method = registry.create("loo")
    assert isinstance(method, LeaveOneOutMethod)


def test_warns_when_backend_would_not_give_the_answer() -> None:
    refusing = FakeBackend(default="The sources do not say.")
    # Only "the" is shared with the given answer.
    with pytest.warns(UnreliableAttributionWarning, match=r"agreement 0\.10 < 0\.8"):
        run(refusing)


@pytest.mark.filterwarnings("error::UserWarning")
def test_no_warning_when_backend_gives_the_answer() -> None:
    run(FakeBackend(fake_llm))


@pytest.mark.filterwarnings("error::UserWarning")
def test_min_agreement_none_turns_the_check_off() -> None:
    run(FakeBackend(default="The sources do not say."), LeaveOneOutMethod(min_agreement=None))


def test_parallel_calls_give_the_same_scores() -> None:
    parallel = run(FakeBackend(fake_llm), LeaveOneOutMethod(max_workers=4))
    assert parallel == run(FakeBackend(fake_llm))


def test_zero_workers_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        LeaveOneOutMethod(max_workers=0)


def test_scorer_error_stops_before_the_per_source_calls() -> None:
    """Regression (PR #14 review): a broken scorer must not cost one call per source."""

    class BrokenScorer:
        def compare(self, original: Generation, perturbed: Generation) -> float:
            raise ValueError("no embedder")

    backend = FakeBackend(fake_llm)
    with pytest.raises(ValueError, match="no embedder"):
        LeaveOneOutMethod(max_workers=4).attribute(
            query=QUERY,
            sources=SOURCES,
            answer=ANSWER,
            sentences=SENTENCES,
            backend=backend,
            scorer=BrokenScorer(),
        )
    assert backend.calls == [build_prompt(QUERY, SOURCES)]  # only the baseline call
