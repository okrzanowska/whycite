"""The Backend interface: how whycite calls an LLM."""

from typing import Protocol

from whycite.core.models import Generation
from whycite.registry import Registry


class BackendError(RuntimeError):
    """Raised when a backend cannot get a valid response from its LLM."""


class Backend(Protocol):
    """Anything that can turn a prompt into an LLM response.

    This is a `typing.Protocol`, so a backend does not need to inherit from it:
    any class with a matching `generate` method is a valid backend, and mypy
    checks that structurally (PEP 544).
    """

    def generate(self, prompt: str) -> Generation:
        """Generate a response for the prompt.

        Implementations should be deterministic where the API allows it
        (temperature 0), because attribution compares responses to each other.

        Args:
            prompt: The full prompt, including the query and the sources.

        Returns:
            The generated text and, if available, token logprobs.
        """
        ...


registry: Registry[Backend] = Registry("backend")
