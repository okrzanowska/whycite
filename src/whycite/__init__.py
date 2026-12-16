"""whycite: source attribution for retrieval-augmented generation (RAG).

whycite shows which retrieved sources actually influenced an LLM answer and which
answer sentences have no support in any source.

Example:
    >>> from whycite import attribute
    >>> result = attribute(query, sources, llm="ollama:llama3.2",
    ...                    embedder="ollama:nomic-embed-text")  # doctest: +SKIP
    >>> result.unsupported(threshold=0.1)  # doctest: +SKIP
"""

from importlib.metadata import version

from whycite.api import attribute
from whycite.core import AttributionResult, Generation, Sentence, Source

__version__ = version("whycite")

__all__ = ["AttributionResult", "Generation", "Sentence", "Source", "__version__", "attribute"]
