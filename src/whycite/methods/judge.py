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
from whycite.methods.base import generate_all, registry
from whycite.scorers.base import Scorer

# Chosen in a small test with llama3.2 (3B): wordings that mentioned the
# question, or asked whether the statement is "true according to the source",
# made the model answer "no" to almost everything. This one gave 0.74 and 0.99
# for true pairs and at most 0.05 for unrelated pairs and a made-up sentence.
# `{context}` is empty unless `context_sentences` > 0; then it is a line with
# the previous answer sentences. Empty, the prompt is exactly the one tested
# above.
DEFAULT_JUDGE_TEMPLATE = """\
Read the source and the claim.

Source: {source}
Claim: {sentence}
{context}
Does the source state this claim? Reply yes or no."""

# The best of three wordings tried with llama3.2 (3B). Still, no wording beat
# judging sentences on their own: with context the model often judged the
# context too and said "no" to true follow-up sentences (0.99 -> 0.14 with a
# plain "Earlier in the answer:" line), and a claim starting with "It" did not
# improve (0.40 -> 0.42). Hence the default `context_sentences=0`; larger
# models may do better, which is untested.
CONTEXT_LINE = '(The claim continues an answer that said: "{previous}" Judge only the claim.)\n'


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

    It needs one short LLM call per (sentence, source) pair. By default each
    sentence is judged on its own, so sentences that rely on earlier ones
    ("It was published in 1834.") may be judged as unsupported; see
    `context_sentences`.
    """

    def __init__(
        self,
        template: str = DEFAULT_JUDGE_TEMPLATE,
        *,
        context_sentences: int = 0,
        max_workers: int = 1,
    ) -> None:
        """Create the method.

        Args:
            template: Prompt with ``{source}``, ``{sentence}`` and optionally
                ``{context}`` placeholders that asks for a yes/no answer.
            context_sentences: How many previous answer sentences to show as
                context. 0 (default) judges every sentence on its own, which
                worked best with a 3B model; try 1 or 2 with larger models.
            max_workers: How many LLM calls may run at the same time (see
                `generate_all`). 1 (default) makes one call after another.

        Raises:
            ValueError: If `context_sentences` is negative or `max_workers` < 1.
        """
        if context_sentences < 0:
            raise ValueError(f"context_sentences must be >= 0, got {context_sentences}")
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.template = template
        self.context_sentences = context_sentences
        self.max_workers = max_workers

    def _context(self, sentences: Sequence[Sentence], index: int) -> str:
        """Return the context line for sentence `index`, or "" if there is none."""
        start = max(0, index - self.context_sentences)
        previous = " ".join(s.text for s in sentences[start:index])
        return CONTEXT_LINE.format(previous=previous) if previous else ""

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
        prompts = [
            self.template.format(
                source=source.text, sentence=sentence.text, context=self._context(sentences, index)
            )
            for index, sentence in enumerate(sentences)
            for source in sources
        ]
        generations = generate_all(backend, prompts, self.max_workers)
        unclear = 0
        scores = []
        for i in range(len(sentences)):
            row = []
            for j in range(len(sources)):
                probability = yes_probability(generations[i * len(sources) + j])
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
