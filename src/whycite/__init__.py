"""whycite: source attribution for retrieval-augmented generation (RAG).

whycite shows which retrieved sources actually influenced an LLM answer and which
answer sentences have no support in any source.
"""

from importlib.metadata import version

from whycite.core import AttributionResult, Sentence, Source

__version__ = version("whycite")

__all__ = ["AttributionResult", "Sentence", "Source", "__version__"]
