"""Minimal JSON-over-HTTP client on the standard library, shared by backends.

The core of whycite has no dependencies, so backends talk to REST APIs with
`urllib` instead of an HTTP client library.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from whycite.backends.base import BackendError


def post_json(
    url: str,
    payload: Mapping[str, Any],
    timeout: float,
    *,
    headers: Mapping[str, str] | None = None,
    service: str = "the server",
    error: type[BackendError] = BackendError,
    unreachable_hint: str = "",
) -> dict[str, Any]:
    """POST a JSON payload and return the decoded JSON object.

    Args:
        url: Full endpoint URL.
        payload: Request body.
        timeout: Timeout in seconds for connecting and reading.
        headers: Extra headers, e.g. ``Authorization``. They are never put
            into error messages, because they may contain API keys.
        service: Name used in error messages, e.g. ``"Ollama"``.
        error: Exception class to raise.
        unreachable_hint: Advice appended when the server cannot be reached.

    Returns:
        The decoded response body.

    Raises:
        BackendError: (or `error`) on HTTP errors, connection errors, invalid
            JSON or a response that is not a JSON object.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    # HTTPError is a subclass of URLError, so it must be caught first.
    except urllib.error.HTTPError as http_error:
        detail = http_error.read().decode("utf-8", errors="replace")
        raise error(f"{service} returned HTTP {http_error.code}: {detail}") from http_error
    except urllib.error.URLError as url_error:
        hint = f" {unreachable_hint}" if unreachable_hint else ""
        raise error(f"Cannot reach {service} at {url}: {url_error.reason}.{hint}") from url_error
    except json.JSONDecodeError as json_error:
        raise error(f"{service} returned invalid JSON: {json_error}") from json_error

    if not isinstance(body, dict):
        raise error(f"Expected a JSON object from {service}, got {type(body).__name__}")
    return body
