"""The default RAG prompt used when whycite has to (re)generate an answer."""

from collections.abc import Sequence

from whycite.core.models import Source

DEFAULT_TEMPLATE = """\
Answer the question using only the sources below.

Sources:
{sources}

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
        Answer the question using only the sources below.
        <BLANKLINE>
        Sources:
        [a] Because.
        <BLANKLINE>
        Question: Why?
        Answer:
    """
    listed = "\n".join(f"[{source.id}] {source.text}" for source in sources)
    return template.format(sources=listed, query=query)
