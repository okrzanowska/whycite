"""Leave-one-out (LOO) attribution: a black-box method that works with any LLM API.

References:
    Leave-one-out ablation of the context is used as a baseline in
    B. Cohen-Wang, H. Shah, K. Georgiev, A. Madry, "ContextCite: Attributing
    Model Generation to Context", 2024, arXiv:2409.00729,
    and as one of the scoring functions in
    Y. Wang, W. Zou, R. Geng, J. Jia, "TracLLM: A Generic Framework for
    Attributing Long Context LLMs", USENIX Security 2025, arXiv:2506.04202.
"""

from collections.abc import Sequence

from whycite.backends.base import Backend
from whycite.core.models import Generation, Sentence, Source
from whycite.core.prompt import DEFAULT_TEMPLATE, build_prompt
from whycite.methods.base import registry
from whycite.scorers.base import Scorer


class LeaveOneOutMethod:
    """Remove one source at a time, regenerate the answer, and measure the change.

    For every source j the answer is generated again without j. The influence of
    j on answer sentence i is::

        compare(sentence_i, original_answer) - compare(sentence_i, answer_without_j)

    If the content of sentence i disappears when j is removed, j mattered for i.
    The first term is a baseline: a sentence is never fully similar to a whole
    multi-sentence answer, so without it every source would get a positive score
    even when removing it changes nothing. With a single sentence that spans the
    whole answer this is classic answer-level leave-one-out.

    It needs one LLM call per source and no logprobs, so it works with any
    backend, including APIs that hide logprobs. It can underestimate sources
    that repeat each other: removing one of two copies changes nothing.
    """

    def __init__(self, template: str = DEFAULT_TEMPLATE) -> None:
        """Create the method.

        Args:
            template: Prompt template with ``{sources}`` and ``{query}``
                placeholders. Use the same prompt that produced the original
                answer, otherwise differences in wording count as influence.
        """
        self.template = template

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
        """Return the leave-one-out influence of every source on every sentence.

        `answer` itself is not regenerated; it serves as the baseline that each
        perturbed answer is compared against.

        Returns:
            A sentences x sources matrix. With a scorer that returns similarity
            in [0, 1], values are in [-1, 1]: about 0 means removing the source
            changed nothing, higher means more influence. Small negative values
            are noise (the answer without the source happened to match the
            sentence slightly better).
        """
        scores = [[0.0] * len(sources) for _ in sentences]
        if not sentences:
            return scores
        sentence_generations = [Generation(text=sentence.text) for sentence in sentences]
        original = Generation(text=answer)
        baselines = [scorer.compare(sentence, original) for sentence in sentence_generations]
        for j in range(len(sources)):
            remaining = [source for k, source in enumerate(sources) if k != j]
            perturbed = backend.generate(build_prompt(query, remaining, self.template))
            for i, sentence in enumerate(sentence_generations):
                scores[i][j] = baselines[i] - scorer.compare(sentence, perturbed)
        return scores


registry.register("loo", LeaveOneOutMethod)
