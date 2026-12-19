from pathlib import Path

import pytest

from whycite import Generation, Source, attribute
from whycite.backends import BackendError, FakeBackend, OllamaBackend
from whycite.backends import registry as backends
from whycite.core.prompt import build_prompt
from whycite.embedders import FakeEmbedder

QUERY = "When was the eclipse and how long was it?"
SOURCES = [
    "A total solar eclipse happened in April 2024.",
    "Totality lasted about four minutes.",
    "Cats sleep for most of the day.",
]
DATE = "The eclipse was in April 2024."
LENGTH = "Totality lasted four minutes."
MOON = "Moon rocks taste like cheese."


def fake_llm(prompt: str) -> str:
    """Says only what its sources support, and never mentions the moon."""
    facts = (("April 2024", DATE), ("four minutes", LENGTH))
    parts = [part for needle, part in facts if needle in prompt]
    return " ".join(parts) or "I don't know."


class CachedFake:
    """FakeBackend with a cache_key, so CachedBackend needs no namespace."""

    cache_key = "fake-for-cache-test"

    def __init__(self, inner: FakeBackend) -> None:
        self.inner = inner

    def generate(self, prompt: str) -> Generation:
        return self.inner.generate(prompt)


def test_three_line_usage_finds_true_sources_and_hallucination() -> None:
    result = attribute(
        QUERY,
        SOURCES,
        answer=f"{DATE} {LENGTH} {MOON}",
        llm=FakeBackend(fake_llm),
        method="loo",
        embedder="fake",
    )

    assert [s.text for s in result.sentences] == [DATE, LENGTH, MOON]
    assert [s.id for s in result.sources] == ["1", "2", "3"]
    assert result.top_sources(0, k=1)[0][0].id == "1"
    assert result.top_sources(1, k=1)[0][0].id == "2"
    assert [s.text for s in result.unsupported(threshold=0.1)] == [MOON]
    assert result.method == "loo"


def fake_judge(prompt: str) -> str:
    """Says yes when the source and the claim share a fact."""
    source = prompt.split("Source: ")[1].split("\n")[0]
    claim = prompt.split("Claim: ")[1].split("\n")[0]
    facts = ("April 2024", "four minutes")
    return "Yes" if any(f in source and f in claim for f in facts) else "No"


def test_default_method_is_judge_and_needs_no_embedder() -> None:
    result = attribute(
        QUERY, SOURCES, answer=f"{DATE} {LENGTH} {MOON}", llm=FakeBackend(fake_judge)
    )

    assert result.method == "judge"
    assert result.top_sources(0, k=1)[0][0].id == "1"
    assert result.top_sources(1, k=1)[0][0].id == "2"
    assert [s.text for s in result.unsupported(threshold=0.5)] == [MOON]


def test_missing_answer_is_generated_and_reused_as_loo_baseline() -> None:
    backend = FakeBackend(fake_llm)
    result = attribute(QUERY, SOURCES, llm=backend, method="loo", embedder="fake")

    assert result.answer == f"{DATE} {LENGTH}"
    sources = [Source(id=str(i), text=t) for i, t in enumerate(SOURCES, start=1)]
    assert backend.calls[0] == build_prompt(QUERY, sources)
    # One call for the answer (= LOO baseline, served from cache) + one per source.
    assert len(backend.calls) == 1 + len(SOURCES)


def test_embedding_method_needs_no_llm() -> None:
    result = attribute(QUERY, SOURCES, answer=DATE, method="embedding", embedder=FakeEmbedder())
    assert result.method == "embedding"
    assert result.top_sources(0, k=1)[0][0].id == "1"


def test_source_objects_keep_their_ids() -> None:
    sources: list[str | Source] = [Source(id="doc-7", text=SOURCES[0]), "plain text"]
    result = attribute(QUERY, sources, answer=DATE, method="embedding", embedder="fake")
    assert [s.id for s in result.sources] == ["doc-7", "2"]


def test_whole_segmenter_gives_one_row() -> None:
    result = attribute(
        QUERY,
        SOURCES,
        answer=f"{DATE} {LENGTH}",
        llm=FakeBackend(fake_llm),
        method="loo",
        embedder="fake",
        segmenter="whole",
    )
    assert len(result.scores) == 1


def test_scorer_object_is_used_instead_of_a_name() -> None:
    class ConstantScorer:
        def compare(self, original: Generation, perturbed: Generation) -> float:
            return 1.0

    backend = FakeBackend(fake_llm)
    result = attribute(
        QUERY, SOURCES, answer=DATE, llm=backend, method="loo", scorer=ConstantScorer()
    )
    assert result.scores == ((0.0, 0.0, 0.0),)


def test_spec_splits_on_first_colon_only() -> None:
    captured: dict[str, object] = {}

    def factory(**kwargs: object) -> FakeBackend:
        captured.update(kwargs)
        return FakeBackend(fake_llm)

    backends.register("spec-test", factory)
    attribute(
        QUERY, SOURCES, answer=DATE, llm="spec-test:llama3.2:3b", method="loo", embedder="fake"
    )
    assert captured == {"model": "llama3.2:3b"}


def test_ollama_spec_creates_ollama_backend_without_calling_it() -> None:
    assert isinstance(backends.create("ollama", model="qwen3:8b"), OllamaBackend)


def test_no_answer_and_no_llm_is_an_error() -> None:
    with pytest.raises(ValueError, match="pass answer=, or llm="):
        attribute(QUERY, SOURCES, embedder="fake")


@pytest.mark.parametrize("method", ["judge", "loo"])
def test_method_without_llm_explains_what_to_pass(method: str) -> None:
    with pytest.raises(BackendError, match="pass llm="):
        attribute(QUERY, SOURCES, answer=DATE, method=method, embedder="fake")


def test_missing_embedder_explains_what_to_pass() -> None:
    with pytest.raises(ValueError, match="pass embedder="):
        attribute(QUERY, SOURCES, answer=DATE, method="embedding")
    with pytest.raises(ValueError, match="pass embedder="):
        attribute(QUERY, SOURCES, answer=DATE, llm=FakeBackend(fake_llm), method="loo")


def test_unknown_method_lists_available_ones() -> None:
    with pytest.raises(
        ValueError, match="Unknown method 'shapley'. Available: embedding, judge, loo"
    ):
        attribute(QUERY, SOURCES, answer=DATE, method="shapley")


def test_disk_cache_makes_the_second_run_free(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite"
    first, second = FakeBackend(fake_llm), FakeBackend(fake_llm)

    def run(backend: FakeBackend) -> tuple[tuple[float, ...], ...]:
        return attribute(
            QUERY,
            SOURCES,
            answer=DATE,
            llm=CachedFake(backend),
            method="loo",
            embedder="fake",
            cache=path,
        ).scores

    one, two = run(first), run(second)

    assert one == two
    assert (len(first.calls), len(second.calls)) == (1 + len(SOURCES), 0)


@pytest.mark.filterwarnings("ignore:.*neither yes nor no")  # the fake LLM never says yes/no
@pytest.mark.parametrize("method", ["loo", "judge", "embedding"])
def test_max_workers_gives_the_same_result(method: str) -> None:
    def run(max_workers: int) -> tuple[tuple[float, ...], ...]:
        return attribute(
            QUERY,
            SOURCES,
            answer=f"{DATE} {LENGTH} {MOON}",
            llm=FakeBackend(fake_llm),
            method=method,
            embedder="fake",
            max_workers=max_workers,
        ).scores

    assert run(4) == run(1)


def test_max_workers_with_a_method_object_is_an_error() -> None:
    from whycite.methods import JudgeMethod

    with pytest.raises(ValueError, match="set it on the object"):
        attribute(
            QUERY, SOURCES, answer=DATE, llm=FakeBackend(), method=JudgeMethod(), max_workers=4
        )


def test_zero_workers_is_an_error() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        attribute(QUERY, SOURCES, answer=DATE, llm=FakeBackend(), max_workers=0)
