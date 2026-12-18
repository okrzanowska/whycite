from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from whycite import Generation, Sentence, Source
from whycite.backends import Backend, FakeBackend, OllamaBackend
from whycite.cache import CachedBackend
from whycite.embedders import FakeEmbedder
from whycite.methods import LeaveOneOutMethod
from whycite.scorers import EmbeddingSimilarityScorer


class LogprobBackend:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> Generation:
        self.calls += 1
        return Generation(text=prompt.upper(), token_logprobs=(-0.5, -1.25), tokens=("HEL", "LO"))


def test_memory_cache_calls_backend_once_per_prompt() -> None:
    fake = FakeBackend(lambda prompt: prompt[::-1])
    backend = CachedBackend(fake, namespace="fake")

    assert backend.generate("abc").text == "cba"
    assert backend.generate("abc").text == "cba"
    assert backend.generate("xyz").text == "zyx"

    assert fake.calls == ["abc", "xyz"]
    assert (backend.hits, backend.misses) == (1, 2)


def test_disk_cache_survives_a_new_instance(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "llm.sqlite"
    first = LogprobBackend()
    with CachedBackend(first, path=path, namespace="ns") as backend:
        original = backend.generate("hello")

    second = LogprobBackend()
    with CachedBackend(second, path=path, namespace="ns") as backend:
        restored = backend.generate("hello")
        assert backend.hits == 1

    assert restored == original == Generation("HELLO", (-0.5, -1.25), ("HEL", "LO"))
    assert (first.calls, second.calls) == (1, 0)


def test_disk_cache_keeps_missing_logprobs_as_none(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite"
    with CachedBackend(FakeBackend(default="x"), path=path, namespace="ns") as backend:
        backend.generate("p")
    with CachedBackend(FakeBackend(default="other"), path=path, namespace="ns") as backend:
        assert backend.generate("p") == Generation("x", None)


def test_disk_cache_reads_rows_written_before_tokens_were_stored(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite"
    with CachedBackend(FakeBackend(default="x"), path=path, namespace="ns") as backend:
        key = backend._key("p")
        assert backend._db is not None
        with backend._db:
            backend._db.execute(
                "INSERT INTO generations VALUES (?, ?)",
                (key, '{"text": "old", "token_logprobs": [-0.5]}'),
            )
        assert backend.generate("p") == Generation("old", (-0.5,), None)


def test_different_namespaces_do_not_share_responses(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite"
    with CachedBackend(FakeBackend(default="model A"), path=path, namespace="a") as backend:
        backend.generate("p")
    with CachedBackend(FakeBackend(default="model B"), path=path, namespace="b") as backend:
        assert backend.generate("p").text == "model B"


def test_backend_without_cache_key_needs_namespace() -> None:
    with pytest.raises(ValueError, match="namespace"):
        CachedBackend(FakeBackend())


def test_ollama_cache_key_changes_with_settings() -> None:
    key = OllamaBackend("llama3.2").cache_key
    assert CachedBackend(OllamaBackend("llama3.2")).namespace == key
    assert OllamaBackend("llama3.2").cache_key == key
    assert OllamaBackend("qwen3").cache_key != key
    assert OllamaBackend("llama3.2", seed=1).cache_key != key
    assert OllamaBackend("llama3.2", temperature=0.7).cache_key != key


def test_close_is_safe_to_call_twice(tmp_path: Path) -> None:
    backend = CachedBackend(FakeBackend(), path=tmp_path / "c.sqlite", namespace="ns")
    backend.close()
    backend.close()


def test_second_loo_run_makes_no_llm_calls() -> None:
    """The point of the cache: re-running attribution on the same data is free."""
    sources = [Source(id="a", text="The eclipse was in April."), Source(id="b", text="Cats.")]
    sentence = Sentence(index=0, text="It was in April.", start=0, end=16)
    fake = FakeBackend({"April": "It was in April."}, default="No idea.")
    backend: Backend = CachedBackend(fake, namespace="fake")
    scorer = EmbeddingSimilarityScorer(FakeEmbedder())

    runs = [
        LeaveOneOutMethod().attribute(
            query="When?",
            sources=sources,
            answer=sentence.text,
            sentences=[sentence],
            backend=backend,
            scorer=scorer,
        )
        for _ in range(2)
    ]

    assert runs[0] == runs[1]
    assert len(fake.calls) == len(sources) + 1  # baseline + one per source, first run only


def test_disk_cache_can_be_shared_between_threads(tmp_path: Path) -> None:
    fake = FakeBackend(lambda prompt: prompt.upper())
    prompts = [f"prompt {i}" for i in range(20)]
    with CachedBackend(fake, path=tmp_path / "llm.sqlite", namespace="fake") as backend:
        with ThreadPoolExecutor(max_workers=8) as pool:
            first = list(pool.map(lambda p: backend.generate(p).text, prompts))
        with ThreadPoolExecutor(max_workers=8) as pool:
            second = list(pool.map(lambda p: backend.generate(p).text, prompts))

    assert first == second == [p.upper() for p in prompts]
    assert sorted(fake.calls) == sorted(prompts)  # second round came from the cache
    assert (backend.hits, backend.misses) == (20, 20)
