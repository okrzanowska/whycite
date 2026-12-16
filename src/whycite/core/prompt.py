"""The default RAG prompt used when whycite has to (re)generate an answer."""

from collections.abc import Sequence

from whycite.core.models import Source

# Chosen in a small experiment with llama3.2 (3B) on four questions: an earlier
# wording, "Answer the question using only the sources below.", made the model
# refuse ("the sources do not provide information") even when they did. With
# this wording it answered every question and leave-one-out ranked the right
# source first for every true sentence.
DEFAULT_TEMPLATE = """\
Sources:
{sources}

Based on the sources above, answer the question in one to three sentences.

Question: {query}
Answer:"""


def build_prompt(query: str, sources: Sequence[Source], template: str = DEFAULT_TEMPLATE) -> str:
    """Build a RAG prompt from a question and its sources.

    Sources are labelled with their ids, not their positions, so removing one
    source leaves the labels of all the others unchanged. That keeps a
    leave-one-out prompt identical to the original except for the removed source.

    Args:
        query: The user question.
        sources: The sources to include, in order.
        template: A string with ``{sources}`` and ``{query}`` placeholders.

    Returns:
        The filled-in prompt.

    Example:
        >>> print(build_prompt("Why?", [Source(id="a", text="Because.")]))
        Sources:
        [a] Because.
        <BLANKLINE>
        Based on the sources above, answer the question in one to three sentences.
        <BLANKLINE>
        Question: Why?
        Answer:
    """
    listed = "\n".join(f"[{source.id}] {source.text}" for source in sources)
    return template.format(sources=listed, query=query)
