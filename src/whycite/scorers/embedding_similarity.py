"""Scorer that compares two responses by the cosine similarity of their embeddings."""

from whycite.core.models import Generation
from whycite.core.vectors import cosine_similarity
from whycite.embedders.base import Embedder
from whycite.scorers.base import registry


class EmbeddingSimilarityScorer:
    """Measure how similar two texts are in meaning, using an embedder.

    Works with any backend because it only needs the generated text, not
    logprobs. Negative cosine values are clamped to 0.0 so the result stays in
    the [0, 1] range promised by the `Scorer` interface.

    Vectors are remembered per text for the lifetime of the scorer, because
    leave-one-out compares every answer sentence with every perturbed answer
    and would otherwise embed the same texts many times.

    Example:
        >>> from whycite.embedders import FakeEmbedder
        >>> scorer = EmbeddingSimilarityScorer(FakeEmbedder())
        >>> round(scorer.compare(Generation("the eclipse"), Generation("The eclipse!")), 6)
        1.0
        >>> scorer.compare(Generation("the eclipse"), Generation("cats sleep"))
        0.0
    """

    def __init__(self, embedder: Embedder) -> None:
        """Create the scorer.

        Args:
            embedder: Turns texts into vectors.
        """
        self.embedder = embedder
        self._vectors: dict[str, list[float]] = {}

    def compare(self, original: Generation, perturbed: Generation) -> float:
        """Return the cosine similarity of the two texts, clamped to [0, 1]."""
        missing = [text for text in (original.text, perturbed.text) if text not in self._vectors]
        missing = list(dict.fromkeys(missing))  # drop a duplicate if both texts are equal
        if missing:
            for text, vector in zip(missing, self.embedder.embed(missing), strict=True):
                self._vectors[text] = vector
        similarity = cosine_similarity(self._vectors[original.text], self._vectors[perturbed.text])
        return max(0.0, similarity)


registry.register("embedding_similarity", EmbeddingSimilarityScorer)
