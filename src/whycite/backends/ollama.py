"""Backend for a local Ollama server, using only the standard library.

The core of whycite has no dependencies, so this backend talks to the Ollama
REST API with `urllib` instead of an HTTP client library.

API reference: https://docs.ollama.com/api/generate
"""

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from whycite.backends.base import BackendError, registry
from whycite.core.models import Generation

DEFAULT_BASE_URL = "http://localhost:11434"

PostJSON = Callable[[str, dict[str, Any], float], dict[str, Any]]
"""Sends a JSON payload to a URL with a timeout in seconds and returns the JSON reply."""


class OllamaError(BackendError):
    """Raised when the Ollama server is unreachable or returns an invalid response."""


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST a JSON payload and return the decoded JSON object.

    Args:
        url: Full endpoint URL.
        payload: Request body.
        timeout: Timeout in seconds for connecting and reading.

    Returns:
        The decoded response body.

    Raises:
        OllamaError: On HTTP errors, connection errors or a non-object response.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    # HTTPError is a subclass of URLError, so it must be caught first.
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise OllamaError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise OllamaError(
            f"Cannot reach Ollama at {url}: {error.reason}. Is `ollama serve` running?"
        ) from error
    except json.JSONDecodeError as error:
        raise OllamaError(f"Ollama returned invalid JSON: {error}") from error

    if not isinstance(body, dict):
        raise OllamaError(f"Expected a JSON object from Ollama, got {type(body).__name__}")
    return body


class OllamaBackend:
    """Generate answers with a model served by Ollama.

    Output is made as reproducible as possible with temperature 0 and a fixed
    seed. The Ollama docs describe the seed as the way to get reproducible
    output, but do not guarantee identical answers across runs or hardware.

    Example:
        >>> backend = OllamaBackend("llama3.2")  # doctest: +SKIP
        >>> backend.generate("Why is the sky blue?").text  # doctest: +SKIP
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
        seed: int = 0,
        logprobs: bool = True,
        timeout: float = 120.0,
        post_json: PostJSON | None = None,
    ) -> None:
        """Create an Ollama backend.

        Args:
            model: Model name as shown by `ollama list`, e.g. ``"llama3.2"``.
            base_url: Address of the Ollama server.
            temperature: Sampling temperature; 0 makes output as stable as possible.
            seed: Random seed sent to Ollama for reproducible output.
            logprobs: Whether to request token log-probabilities. On by default
                because the ``judge`` method needs them for graded scores; the
                cost is a slightly larger response.
            timeout: Seconds to wait for a response. The first call can be slow
                because Ollama loads the model into memory.
            post_json: Function that sends the HTTP request. Tests pass a fake
                here; by default a standard-library implementation is used.

        Raises:
            ValueError: If `base_url` is not an http or https URL.
        """
        scheme = urllib.parse.urlparse(base_url).scheme
        if scheme not in ("http", "https"):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.logprobs = logprobs
        self.timeout = timeout
        self._post_json = post_json if post_json is not None else _post_json

    @property
    def cache_key(self) -> str:
        """Identify the model and every setting that changes the output, for `CachedBackend`."""
        settings = {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "seed": self.seed,
            "logprobs": self.logprobs,
        }
        return "ollama:" + json.dumps(settings, sort_keys=True)

    def generate(self, prompt: str) -> Generation:
        """Generate a response for the prompt with Ollama's `/api/generate` endpoint.

        Args:
            prompt: The full prompt.

        Returns:
            The generated text, with token logprobs if they were requested and
            the server returned them.

        Raises:
            OllamaError: If the server cannot be reached or the reply has no text.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": self.seed},
        }
        if self.logprobs:
            payload["logprobs"] = True

        body = self._post_json(f"{self.base_url}/api/generate", payload, self.timeout)

        text = body.get("response")
        if not isinstance(text, str):
            raise OllamaError("Ollama reply has no 'response' text")

        token_logprobs = tokens = None
        if self.logprobs and body.get("logprobs"):
            token_logprobs = tuple(float(token["logprob"]) for token in body["logprobs"])
            tokens = tuple(str(token.get("token", "")) for token in body["logprobs"])
        return Generation(text=text, token_logprobs=token_logprobs, tokens=tokens)


registry.register("ollama", OllamaBackend)
