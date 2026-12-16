"""Embedders: how texts are turned into vectors."""

from whycite.embedders.base import Embedder, registry
from whycite.embedders.fake import FakeEmbedder
from whycite.embedders.ollama import OllamaEmbedder

__all__ = ["Embedder", "FakeEmbedder", "OllamaEmbedder", "registry"]
