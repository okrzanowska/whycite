"""Attribution methods: how influence scores are computed."""

from whycite.methods.base import Method, registry
from whycite.methods.embedding import EmbeddingMethod
from whycite.methods.judge import JudgeMethod
from whycite.methods.loo import LeaveOneOutMethod, UnreliableAttributionWarning

__all__ = [
    "EmbeddingMethod",
    "JudgeMethod",
    "LeaveOneOutMethod",
    "Method",
    "UnreliableAttributionWarning",
    "registry",
]
