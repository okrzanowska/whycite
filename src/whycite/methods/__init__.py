"""Attribution methods: how influence scores are computed."""

from whycite.methods.base import Method, registry
from whycite.methods.embedding import EmbeddingMethod

__all__ = ["EmbeddingMethod", "Method", "registry"]
