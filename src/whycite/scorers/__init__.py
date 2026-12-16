"""Scorers: how much an answer changed after a perturbation."""

from whycite.scorers.base import Scorer, registry
from whycite.scorers.embedding_similarity import EmbeddingSimilarityScorer

__all__ = ["EmbeddingSimilarityScorer", "Scorer", "registry"]
