"""LLM backends: how whycite calls a model."""

from whycite.backends.base import Backend, registry
from whycite.backends.fake import FakeBackend

__all__ = ["Backend", "FakeBackend", "registry"]
