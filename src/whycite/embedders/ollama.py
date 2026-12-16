"""Embeddings from a local Ollama server, using only the standard library.

API reference: https://docs.ollama.com/api/embed
"""

import urllib.parse
from collections.abc import Sequence

from whycite.backends.ollama import DEFAULT_BASE_URL, OllamaError, PostJSON, _post_json
from whycite.embedders.base import registry


class OllamaEmbedder:
    """Embed texts with an embedding model served by Ollama.

    Example:
        >>> embedder = OllamaEmbedder("nomic-embed-text")  # doctest: +SKIP
        >>> len(embedder.embed(["hello", "world"]))  # doctest: +SKIP
        2
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 120.0,
        post_json: PostJSON | None = None,
    ) -> None:
        """Create an Ollama embedder.

        Args:
            model: Embedding model name as shown by `ollama list`.
            base_url: Address of the Ollama server.
            timeout: Seconds to wait for a response.
            post_json: Function that sends the HTTP request; tests pass a fake.

        Raises:
            ValueError: If `base_url` is not an http or https URL.
        """
        scheme = urllib.parse.urlparse(base_url).scheme
        if scheme not in ("http", "https"):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._post_json = post_json if post_json is not None else _post_json

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed all texts in a single request to `/api/embed`.

        Args:
            texts: The texts to embed.

        Returns:
            One vector per text, in the same order.

        Raises:
            OllamaError: If the server cannot be reached or returns the wrong
                number of vectors.
        """
        if not texts:
            return []
        payload = {"model": self.model, "input": list(texts)}
        body = self._post_json(f"{self.base_url}/api/embed", payload, self.timeout)

        embeddings = body.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            got = len(embeddings) if isinstance(embeddings, list) else "none"
            raise OllamaError(f"Expected {len(texts)} embeddings from Ollama, got {got}")
        return [[float(value) for value in vector] for vector in embeddings]


registry.register("ollama", OllamaEmbedder)
