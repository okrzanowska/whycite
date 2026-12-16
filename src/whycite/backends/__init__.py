"""LLM backends: how whycite calls a model."""

from whycite.backends.base import Backend, BackendError, registry
from whycite.backends.fake import FakeBackend
from whycite.backends.ollama import OllamaBackend, OllamaError

__all__ = ["Backend", "BackendError", "FakeBackend", "OllamaBackend", "OllamaError", "registry"]
