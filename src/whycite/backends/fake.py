"""A deterministic backend for tests and examples, without calling any API."""

from collections.abc import Callable, Mapping

from whycite.backends.base import registry
from whycite.core.models import Generation


class FakeBackend:
    """Backend that answers from fixed rules instead of a real LLM.

    With a mapping, each key is a substring to look for in the prompt and the
    value is the answer to return. Rules are checked in insertion order and the
    first match wins; if nothing matches, `default` is returned. This makes it
    easy to simulate an LLM that depends on one source: remove that source from
    the prompt and the answer changes.

    Every prompt is recorded in `calls`, so tests can count LLM calls (for
    example to check caching).

    Example:
        >>> backend = FakeBackend({"April 2024": "The eclipse was in 2024."}, default="No idea.")
        >>> backend.generate("Context: A total eclipse happened in April 2024.").text
        'The eclipse was in 2024.'
        >>> backend.generate("Context: Cats sleep a lot.").text
        'No idea.'
        >>> len(backend.calls)
        2
    """

    def __init__(
        self,
        responses: Mapping[str, str] | Callable[[str], str] | None = None,
        *,
        default: str = "",
    ) -> None:
        """Create a fake backend.

        Args:
            responses: Either a mapping from prompt substrings to answers, or a
                function that takes the prompt and returns the answer.
                ``None`` means no rules, so every prompt gets `default`.
            default: Answer used when no mapping rule matches.
        """
        self._responses = responses if responses is not None else {}
        self._default = default
        self.calls: list[str] = []

    def generate(self, prompt: str) -> Generation:
        """Return the answer for the prompt and record the call.

        Args:
            prompt: The full prompt.

        Returns:
            A generation without token logprobs.
        """
        self.calls.append(prompt)
        if callable(self._responses):
            return Generation(text=self._responses(prompt))
        for needle, answer in self._responses.items():
            if needle in prompt:
                return Generation(text=answer)
        return Generation(text=self._default)


registry.register("fake", FakeBackend)
