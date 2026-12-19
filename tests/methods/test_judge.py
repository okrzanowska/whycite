import math

import pytest

from whycite import Generation, Sentence, Source, attribute
from whycite.backends import FakeBackend
from whycite.methods import JudgeMethod, registry
from whycite.methods.judge import DEFAULT_JUDGE_TEMPLATE, yes_probability

SOURCES = [
    Source(id="date", text="A total solar eclipse happened in April 2024."),
    Source(id="cats", text="Cats sleep for most of the day."),
]
DATE = "The eclipse was in April 2024."
MOON = "Moon rocks taste like cheese."


class LogprobBackend:
    """Says "Yes" (P=0.9) if the source has the eclipse year, otherwise "No" (P=0.8)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(self, prompt: str) -> Generation:
        self.calls.append(prompt)
        source = prompt.split("Source: ")[1].split("\n")[0]
        if "2024" in source and "Claim: The eclipse" in prompt:
            return Generation(
                text="Yes.", token_logprobs=(math.log(0.9), -0.1), tokens=("Yes", ".")
            )
        return Generation(text="No.", token_logprobs=(math.log(0.8), -0.1), tokens=("No", "."))


def run(
    backend: object, sentences: list[Sentence], method: JudgeMethod | None = None
) -> list[list[float]]:
    return (method or JudgeMethod()).attribute(
        query="When was the eclipse?",
        sources=SOURCES,
        answer=" ".join(s.text for s in sentences),
        sentences=sentences,
        backend=backend,  # type: ignore[arg-type]
        scorer=None,  # type: ignore[arg-type]  # the judge does not use a scorer
    )


def test_scores_are_yes_probabilities_per_sentence_and_source() -> None:
    sentences = [Sentence(0, DATE, 0, 30), Sentence(1, MOON, 31, 60)]
    scores = run(LogprobBackend(), sentences)
    assert scores == [pytest.approx([0.9, 0.2]), pytest.approx([0.2, 0.2])]


def test_one_call_per_pair_with_the_template() -> None:
    backend = LogprobBackend()
    run(backend, [Sentence(0, DATE, 0, 30)])
    assert backend.calls == [
        DEFAULT_JUDGE_TEMPLATE.format(source=s.text, sentence=DATE, context="") for s in SOURCES
    ]


def test_default_prompt_without_context_is_unchanged() -> None:
    """Regression: the prompt chosen in the experiment, so existing caches still hit."""
    prompt = DEFAULT_JUDGE_TEMPLATE.format(source="S", sentence="C", context="")
    assert prompt == (
        "Read the source and the claim.\n\nSource: S\nClaim: C\n\n"
        "Does the source state this claim? Reply yes or no."
    )


def test_context_shows_the_previous_sentences() -> None:
    backend = LogprobBackend()
    sentences = [Sentence(0, "A.", 0, 2), Sentence(1, "B.", 3, 5), Sentence(2, "C.", 6, 8)]
    JudgeMethod(context_sentences=1).attribute(
        query="q",
        sources=SOURCES[:1],
        answer="A. B. C.",
        sentences=sentences,
        backend=backend,
        scorer=None,  # type: ignore[arg-type]
    )
    first, second, third = backend.calls
    assert "continues an answer" not in first
    assert 'said: "A." Judge only' in second
    assert 'said: "B." Judge only' in third  # only one previous sentence


def test_negative_context_is_rejected() -> None:
    with pytest.raises(ValueError, match="context_sentences"):
        JudgeMethod(context_sentences=-1)


@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        (Generation(text=" yes", token_logprobs=(math.log(0.7),), tokens=(" yes",)), 0.7),
        (Generation(text="No", token_logprobs=(math.log(0.6),), tokens=("No",)), 0.4),
        # Leading whitespace token, as llama3.2 sometimes emits.
        (Generation(text=" Yes", token_logprobs=(-5.0, math.log(0.5)), tokens=(" ", "Yes")), 0.5),
        (Generation(text="Yes, it does."), 1.0),  # no logprobs: text only
        (Generation(text="no"), 0.0),
        (Generation(text="Maybe."), None),
        # First word is not yes/no: fall back to the text, which is unclear.
        (Generation(text="Well, yes", token_logprobs=(-0.1, -0.2), tokens=("Well", " yes")), None),
    ],
)
def test_yes_probability(generation: Generation, expected: float | None) -> None:
    assert yes_probability(generation) == (pytest.approx(expected) if expected else expected)


def test_unclear_answers_score_zero_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="2 judge answer"):
        scores = run(FakeBackend(default="I cannot tell."), [Sentence(0, DATE, 0, 30)])
    assert scores == [[0.0, 0.0]]


def test_registered_and_usable_through_attribute() -> None:
    assert isinstance(registry.create("judge"), JudgeMethod)
    result = attribute(
        "When was the eclipse?",
        [s.text for s in SOURCES],
        answer=f"{DATE} {MOON}",
        llm=LogprobBackend(),
        method="judge",
    )
    assert result.method == "judge"
    assert [s.text for s in result.unsupported(threshold=0.5)] == [MOON]


def test_parallel_calls_give_the_same_scores() -> None:
    sentences = [Sentence(0, DATE, 0, 30), Sentence(1, MOON, 31, 60)]
    sequential = run(LogprobBackend(), sentences)
    parallel = run(LogprobBackend(), sentences, JudgeMethod(max_workers=4))
    assert parallel == sequential


def test_zero_workers_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        JudgeMethod(max_workers=0)
