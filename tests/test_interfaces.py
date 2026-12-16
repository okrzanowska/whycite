"""Plugins satisfy the protocols structurally: no inheritance from whycite needed.

mypy checks these assignments, so a signature mismatch fails the type check.
"""

from collections.abc import Sequence

from whycite import Generation, Sentence, Source
from whycite.backends import Backend
from whycite.methods import Method
from whycite.scorers import Scorer


class EchoBackend:
    def generate(self, prompt: str) -> Generation:
        return Generation(text=prompt)


class ExactMatchScorer:
    def compare(self, original: Generation, perturbed: Generation) -> float:
        return 1.0 if original.text == perturbed.text else 0.0


class UniformMethod:
    def attribute(
        self,
        *,
        query: str,
        sources: Sequence[Source],
        answer: str,
        sentences: Sequence[Sentence],
        backend: Backend,
        scorer: Scorer,
    ) -> list[list[float]]:
        share = 1.0 / len(sources)
        return [[share] * len(sources) for _ in sentences]


def test_plain_classes_satisfy_the_protocols() -> None:
    backend: Backend = EchoBackend()
    scorer: Scorer = ExactMatchScorer()
    method: Method = UniformMethod()

    original = backend.generate("prompt")
    assert original.token_logprobs is None
    assert scorer.compare(original, backend.generate("prompt")) == 1.0
    assert scorer.compare(original, backend.generate("other")) == 0.0

    scores = method.attribute(
        query="q",
        sources=[Source(id="a", text="x"), Source(id="b", text="y")],
        answer="Answer.",
        sentences=[Sentence(index=0, text="Answer.", start=0, end=7)],
        backend=backend,
        scorer=scorer,
    )
    assert scores == [[0.5, 0.5]]
