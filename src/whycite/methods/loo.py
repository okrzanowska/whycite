"""Leave-one-out (LOO) attribution: a black-box method that works with any LLM API.

References:
    Leave-one-out ablation of the context is used as a baseline in
    B. Cohen-Wang, H. Shah, K. Georgiev, A. Madry, "ContextCite: Attributing
    Model Generation to Context", 2024, arXiv:2409.00729,
    and as one of the scoring functions in
    Y. Wang, W. Zou, R. Geng, J. Jia, "TracLLM: A Generic Framework for
    Attributing Long Context LLMs", USENIX Security 2025, arXiv:2506.04202.
"""

import warnings
from collections.abc import Sequence

from whycite.backends.base import Backend
from whycite.core.models import Generation, Sentence, Source
from whycite.core.prompt import DEFAULT_TEMPLATE, build_prompt
from whycite.methods.base import generate_all, registry
from whycite.scorers.base import Scorer

DEFAULT_MIN_AGREEMENT = 0.8


class UnreliableAttributionWarning(UserWarning):
    """The backend does not give the attributed answer itself, so LOO scores may mislead."""


class LeaveOneOutMethod:
    """Remove one source at a time, regenerate the answer, and measure the change.

    The answer is generated once with all sources (the baseline) and once
    without each source j. The influence of j on answer sentence i is::

        compare(sentence_i, answer_with_all) - compare(sentence_i, answer_without_j)

    If the content of sentence i disappears when j is removed, j mattered for i.
    The baseline is the backend's own answer with all sources, not the given
    answer: a sentence that no source supports (a hallucination) then looks the
    same with and without every source and gets a score near 0, instead of
    looking influenced by all of them because regenerations never repeat it.
    Subtracting the baseline also cancels the fact that one sentence is never
    fully similar to a whole multi-sentence answer. With a single sentence that
    spans the whole answer this is classic answer-level leave-one-out.

    It needs one LLM call per source plus one for the baseline, and no logprobs,
    so it works with any backend, including APIs that hide logprobs. It can
    underestimate sources that repeat each other: removing one of two copies
    changes nothing.
    """

    def __init__(
        self,
        template: str = DEFAULT_TEMPLATE,
        *,
        min_agreement: float | None = DEFAULT_MIN_AGREEMENT,
        max_workers: int = 1,
    ) -> None:
        """Create the method.

        Args:
            template: Prompt template with ``{sources}`` and ``{query}``
                placeholders. Use the same prompt that produced the original
                answer, otherwise differences in wording count as influence.
            min_agreement: Warn with `UnreliableAttributionWarning` when the
                scorer rates the attributed answer and the backend's own answer
                with all sources as less similar than this. The default 0.8 was
                picked for ``embedding_similarity`` with ``nomic-embed-text``:
                in a small test answers that matched scored 0.89-0.97 and an
                answer the model refused to give scored 0.69. Other scorers
                have other scales. ``None`` turns the check off.
            max_workers: How many LLM calls may run at the same time (see
                `generate_all`). 1 (default) makes one call after another.

        Raises:
            ValueError: If `max_workers` is less than 1.
        """
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.template = template
        self.min_agreement = min_agreement
        self.max_workers = max_workers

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

        `answer` is only used through `sentences`. The scores describe how the
        given `backend` depends on the sources, so use the backend that
        produced the answer. If the answer was generated with the same prompt,
        wrap the backend in `CachedBackend` and the baseline call is free.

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
        # The answer with all sources comes first, alone: scoring it checks the scorer
        # (e.g. a missing embedder) before any of the per-source calls are paid for.
        with_all = backend.generate(build_prompt(query, sources, self.template))
        if self.min_agreement is not None:
            agreement = scorer.compare(Generation(text=answer), with_all)
            if agreement < self.min_agreement:
                warnings.warn(
                    f"The backend's own answer with all sources differs from the attributed "
                    f"answer (agreement {agreement:.2f} < {self.min_agreement}), so it would "
                    "not give this answer itself. Leave-one-out then shows true sentences as "
                    "unsupported. Attribute with the model and prompt that produced the "
                    "answer, or pass min_agreement=None to silence this.",
                    UnreliableAttributionWarning,
                    stacklevel=2,
                )
        baselines = [scorer.compare(sentence, with_all) for sentence in sentence_generations]
        # One prompt without each source; these calls are independent of each other.
        prompts = [
            build_prompt(query, [s for k, s in enumerate(sources) if k != j], self.template)
            for j in range(len(sources))
        ]
        without = generate_all(backend, prompts, self.max_workers)
        for j, perturbed in enumerate(without):
            for i, sentence in enumerate(sentence_generations):
                scores[i][j] = baselines[i] - scorer.compare(sentence, perturbed)
        return scores


registry.register("loo", LeaveOneOutMethod)
