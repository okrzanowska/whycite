"""LLM judge: ask the model whether each source supports each answer sentence.

Unlike leave-one-out, which measures influence (does the model say this
*because of* the source?), the judge checks support (does the source *state*
this?). Support is what hallucination detection needs: a made-up sentence is
supported by no source, however similar it sounds.

The score is the probability of "yes", read from the logprob of the yes/no
token, so it has a natural 0-1 scale and ``unsupported(threshold=0.5)`` means
"the judge leans towards no for every source".

References:
    The question it asks, whether a statement is attributable to an identified
    source, is the AIS framework of H. Rashkin, V. Nikolaev, M. Lamm, L. Aroyo,
    M. Collins, D. Das, S. Petrov, G. S. Tomar, I. Turc, D. Reitter, "Measuring
    Attribution in Natural Language Generation Models", 2021, arXiv:2112.12870,
    where it is answered by human annotators. Automatic checks of this kind
    (NLI and question-answering models) are compared in O. Honovich et al.,
    "TRUE: Re-evaluating Factual Consistency Evaluation", NAACL 2022,
    arXiv:2204.04991. Here an LLM prompted for yes/no plays that role.
"""

import math
import warnings
from collections.abc import Sequence

from whycite.backends.base import Backend
from whycite.core.models import Generation, Sentence, Source
from whycite.methods.base import registry
from whycite.scorers.base import Scorer

# Chosen in a small test with llama3.2 (3B): wordings that mentioned the
# question, or asked whether the statement is "true according to the source",
# made the model answer "no" to almost everything. This one gave 0.74 and 0.99
# for true pairs and at most 0.05 for unrelated pairs and a made-up sentence.
DEFAULT_JUDGE_TEMPLATE = """\
Read the source and the claim.

Source: {source}
Claim: {sentence}

Does the source state this claim? Reply yes or no."""


def yes_probability(generation: Generation) -> float | None:
    """Return the probability that a yes/no answer means "yes".

    With token logprobs, the first token that reads "yes" or "no" gives the
    probability of that word; for "no", P(yes) is taken as 1 - P(no), which
    assumes the model puts almost all probability on the two words. Without
    logprobs the answer text gives 1.0 or 0.0.

    Args:
        generation: The judge's answer.

    Returns:
        P(yes) in [0, 1], or ``None`` if the answer is neither yes nor no.

    Example:
        >>> yes_probability(Generation(text="Yes.", token_logprobs=(-0.1, -0.2),
        ...                            tokens=("Yes", ".")))
        0.904837418035959...
        >>> yes_probability(Generation(text="No, it does not."))
        0.0
    """
    if generation.tokens is not None and generation.token_logprobs is not None:
        for token, logprob in zip(generation.tokens, generation.token_logprobs, strict=False):
            word = token.strip().lower()
            if word in ("yes", "no"):
                probability = math.exp(logprob)
                return probability if word == "yes" else 1.0 - probability
            if word:  # the first real word was something else
                break
    text = generation.text.strip().lower()
    if text.startswith("yes"):
        return 1.0
    if text.startswith("no"):
        return 0.0
    return None


class JudgeMethod:
    """Ask the LLM, for every sentence and source, whether the source states the sentence.

    It needs one short LLM call per (sentence, source) pair. Each sentence is
    judged on its own, so sentences that rely on earlier ones ("It was
    published in 1834.") may be judged as unsupported.
    """

    def __init__(self, template: str = DEFAULT_JUDGE_TEMPLATE) -> None:
        """Create the method.

        Args:
            template: Prompt with ``{source}`` and ``{sentence}`` placeholders
                that asks for a yes/no answer.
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
        """Return P(yes) for every sentence and source; `scorer` is not used.

        Returns:
            A sentences x sources matrix with values in [0, 1]. Answers that
            are neither yes nor no count as 0 and trigger one `UserWarning`.
        """
        unclear = 0
        scores = []
        for sentence in sentences:
            row = []
            for source in sources:
                prompt = self.template.format(source=source.text, sentence=sentence.text)
                probability = yes_probability(backend.generate(prompt))
                if probability is None:
                    unclear += 1
                    probability = 0.0
                row.append(probability)
            scores.append(row)
        if unclear:
            warnings.warn(
                f"{unclear} judge answer(s) were neither yes nor no and were scored 0.",
                UserWarning,
                stacklevel=2,
            )
        return scores


registry.register("judge", JudgeMethod)
