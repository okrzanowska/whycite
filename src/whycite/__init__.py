"""whycite: source attribution for retrieval-augmented generation (RAG).

whycite shows which retrieved sources actually influenced an LLM answer and which
answer sentences have no support in any source.
"""

from importlib.metadata import version

__version__ = version("whycite")

__all__ = ["__version__"]
