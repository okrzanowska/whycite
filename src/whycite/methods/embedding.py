"""Embedding-similarity attribution: a cheap baseline, not a measure of influence."""

from collections.abc import Sequence

from whycite.backends.base import Backend
from whycite.core.models import Sentence, Source
from whycite.core.vectors import cosine_similarity
from whycite.embedders.base import Embedder
from whycite.methods.base import registry
from whycite.scorers.base import Scorer


class EmbeddingMethod:
    """Score each source by its cosine similarity to each answer sentence.

    This is a baseline. It shows which sources are *similar* to the answer, not
    which ones the LLM actually *used*: a source can be similar and still be
    ignored, or rephrased so much that similarity misses it. Methods that
    perturb the context, such as leave-one-out, measure influence directly.
    The method is not taken from a specific paper; it is the standard
    similarity baseline that embedding-based citation tools rely on.

    It makes one embedder call and no LLM calls, so it is fast and cheap.
    """

    def __init__(self, embedder: Embedder) -> None:
        """Create the method.

        Args:
            embedder: Turns sentences and sources into vectors.
        """
        self.embedder = embedder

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
        """Return cosine similarities between every sentence and every source.

        `query`, `answer`, `backend` and `scorer` are not used: the score depends
        only on the sentence and source texts.

        Returns:
            A sentences x sources matrix with values from -1.0 to 1.0.
        """
        if not sentences:
            return []
        texts = [sentence.text for sentence in sentences] + [source.text for source in sources]
        vectors = self.embedder.embed(texts)
        sentence_vectors = vectors[: len(sentences)]
        source_vectors = vectors[len(sentences) :]
        return [
            [cosine_similarity(sentence_vector, source_vector) for source_vector in source_vectors]
            for sentence_vector in sentence_vectors
        ]


registry.register("embedding", EmbeddingMethod)
