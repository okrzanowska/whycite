"""Backend for the OpenAI Chat Completions API and servers compatible with it.

Uses only the standard library (see `whycite._http`), so no SDK is needed.
Besides OpenAI it works with any server that implements ``POST
/chat/completions``, for example vLLM, LM Studio, OpenRouter, Groq or Ollama's
``/v1`` endpoint: pass its address as `base_url`.

API reference: https://developers.openai.com/api/reference/resources/chat
"""

import functools
import json
import os
import urllib.parse
from collections.abc import Callable, Mapping
from typing import Any

from whycite._http import post_json
from whycite.backends.base import BackendError, registry
from whycite.core.models import Generation

DEFAULT_BASE_URL = "https://api.openai.com/v1"
API_KEY_ENV = "OPENAI_API_KEY"

PostJSONWithHeaders = Callable[[str, dict[str, Any], float, Mapping[str, str]], dict[str, Any]]
"""Sends a JSON payload with headers to a URL with a timeout and returns the JSON reply."""


class OpenAIError(BackendError):
    """Raised when the API is unreachable, rejects the request or returns an invalid response."""


def _post_json(
    url: str,
    payload: dict[str, Any],
    timeout: float,
    headers: Mapping[str, str],
    *,
    retries: int = 0,
) -> dict[str, Any]:
    return post_json(
        url,
        payload,
        timeout,
        headers=headers,
        service="OpenAI API",
        error=OpenAIError,
        retries=retries,
    )


class OpenAIBackend:
    """Generate answers with a chat model through the Chat Completions API.

    The prompt is sent as one user message. The API key is read from the
    ``OPENAI_API_KEY`` environment variable unless given; it is sent only in
    the ``Authorization`` header and never stored in `cache_key`, so it does
    not end up in cache files.

    OpenAI describes ``seed`` as best effort: answers are not guaranteed to
    repeat, so use `CachedBackend` (or ``cache=`` in `attribute`) for
    reproducible attribution.

    Example:
        >>> backend = OpenAIBackend("gpt-4o-mini")  # doctest: +SKIP
        >>> url = "http://localhost:11434/v1"  # any OpenAI-compatible server
        >>> local = OpenAIBackend("llama3.2", base_url=url)  # doctest: +SKIP
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        temperature: float | None = 0.0,
        seed: int | None = 0,
        logprobs: bool = True,
        max_completion_tokens: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        post_json: PostJSONWithHeaders | None = None,
    ) -> None:
        """Create an OpenAI-compatible backend.

        Args:
            model: Model name, e.g. ``"gpt-4o-mini"``.
            base_url: API address; change it for OpenAI-compatible servers.
            api_key: API key. Defaults to the ``OPENAI_API_KEY`` environment
                variable. Never write keys into code; use the variable.
            temperature: Sampling temperature. ``None`` leaves it out of the
                request, for models that accept only their default.
            seed: Seed for best-effort reproducible output; ``None`` leaves it out.
            logprobs: Whether to request token log-probabilities (used by the
                ``judge`` method). Turn off for models or servers that reject
                them. Ollama 0.40's ``/v1`` endpoint returns them, although its
                compatibility docs list logprobs as unsupported.
            max_completion_tokens: Upper limit of generated tokens, or ``None``.
            timeout: Seconds to wait for a response.
            max_retries: How many times to repeat a request after a rate limit
                (HTTP 429) or a temporary server error (500, 502, 503, 504),
                with growing waits and honouring ``Retry-After``. The default
                of 2 is the one the official OpenAI SDK uses; 0 turns retries
                off. Not used when `post_json` is given.
            post_json: Function that sends the HTTP request. Tests pass a fake
                here; by default a standard-library implementation is used.

        Raises:
            ValueError: If `base_url` is not http(s), `max_retries` is
                negative, or no API key is found for the official OpenAI API.
        """
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {max_retries}")
        if api_key is None:
            api_key = os.environ.get(API_KEY_ENV) or None
        if api_key is None and parsed.hostname == "api.openai.com":
            raise ValueError(
                f"No OpenAI API key: set the {API_KEY_ENV} environment variable (or pass api_key=)."
            )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.logprobs = logprobs
        self.max_completion_tokens = max_completion_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._api_key = api_key
        if post_json is None:
            post_json = functools.partial(_post_json, retries=max_retries)
        self._post_json = post_json

    def __repr__(self) -> str:
        """Show the settings, but never the API key."""
        return f"OpenAIBackend(model={self.model!r}, base_url={self.base_url!r})"

    @property
    def cache_key(self) -> str:
        """Identify the model and every setting that changes the output (never the key)."""
        settings = {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "seed": self.seed,
            "logprobs": self.logprobs,
            "max_completion_tokens": self.max_completion_tokens,
        }
        return "openai:" + json.dumps(settings, sort_keys=True)

    def generate(self, prompt: str) -> Generation:
        """Send the prompt as a user message to ``/chat/completions``.

        Args:
            prompt: The full prompt.

        Returns:
            The answer text, with token logprobs and token texts if requested
            and returned.

        Raises:
            OpenAIError: If the request fails or the reply has no text.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.max_completion_tokens is not None:
            payload["max_completion_tokens"] = self.max_completion_tokens
        if self.logprobs:
            payload["logprobs"] = True

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        body = self._post_json(f"{self.base_url}/chat/completions", payload, self.timeout, headers)

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OpenAIError("OpenAI API reply has no choices")
        choice = choices[0]
        message = choice.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise OpenAIError("OpenAI API reply has no message content")

        token_logprobs = tokens = None
        content_logprobs = (choice.get("logprobs") or {}).get("content")
        if self.logprobs and content_logprobs:
            token_logprobs = tuple(float(token["logprob"]) for token in content_logprobs)
            tokens = tuple(str(token.get("token", "")) for token in content_logprobs)
        return Generation(text=text, token_logprobs=token_logprobs, tokens=tokens)


registry.register("openai", OpenAIBackend)
