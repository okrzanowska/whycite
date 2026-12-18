import threading
import time

import pytest

from whycite import Generation
from whycite.backends import FakeBackend
from whycite.methods.base import generate_all


class SlowBackend:
    """Sleeps like a network call and records how many calls overlap."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def generate(self, prompt: str) -> Generation:
        with self._lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        time.sleep(self.delay)
        with self._lock:
            self.running -= 1
        return Generation(text=prompt)


def test_results_keep_prompt_order() -> None:
    backend = SlowBackend(delay=0.01)
    prompts = [f"p{i}" for i in range(10)]
    assert [g.text for g in generate_all(backend, prompts, max_workers=4)] == prompts


def test_one_worker_calls_in_order_without_overlap() -> None:
    backend = FakeBackend(lambda prompt: prompt)
    generate_all(backend, ["a", "b", "c"])
    assert backend.calls == ["a", "b", "c"]


def test_several_workers_overlap_calls() -> None:
    backend = SlowBackend(delay=0.05)
    start = time.perf_counter()
    generate_all(backend, [f"p{i}" for i in range(8)], max_workers=4)
    elapsed = time.perf_counter() - start

    assert backend.max_running == 4
    assert elapsed < 8 * 0.05  # sequential would take at least 0.4 s


def test_zero_workers_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        generate_all(FakeBackend(), ["a"], max_workers=0)


def test_no_prompts_gives_no_generations() -> None:
    assert generate_all(FakeBackend(), [], max_workers=4) == []
