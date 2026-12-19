"""Minimal JSON-over-HTTP client on the standard library, shared by backends.

The core of whycite has no dependencies, so backends talk to REST APIs with
`urllib` instead of an HTTP client library.
"""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from whycite.backends.base import BackendError

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
"""HTTP statuses that usually pass: rate limits and temporary server errors."""

# Same backoff as the official OpenAI Python SDK (0.5 s doubling up to 8 s).
INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0
# A longer Retry-After than this is not waited for in full.
MAX_RETRY_AFTER = 60.0


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before retry number ``attempt + 1``.

    A ``Retry-After`` header in seconds wins (at most `MAX_RETRY_AFTER`).
    The HTTP-date form of the header is not parsed; then, as for a missing
    or invalid header, the delay grows exponentially: 0.5 s, 1 s, 2 s, ...
    up to `MAX_RETRY_DELAY`.
    """
    if retry_after is not None:
        try:
            seconds = float(retry_after)
        except ValueError:
            pass
        else:
            if seconds >= 0:
                return min(seconds, MAX_RETRY_AFTER)
    # 2**32 is far past the cap already; bounding the exponent keeps a huge
    # attempt number from overflowing the float before `min` applies.
    return min(INITIAL_RETRY_DELAY * 2 ** min(attempt, 32), MAX_RETRY_DELAY)


def post_json(
    url: str,
    payload: Mapping[str, Any],
    timeout: float,
    *,
    headers: Mapping[str, str] | None = None,
    service: str = "the server",
    error: type[BackendError] = BackendError,
    unreachable_hint: str = "",
    retries: int = 0,
    sleep: Callable[[float], None] = time.sleep,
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
        retries: How many times to repeat the request after HTTP 429, 500,
            502, 503 or 504, waiting longer each time (see `_retry_delay`).
            Other errors, such as 400 or 401, are raised at once, because
            sending the same request again would fail again.
        sleep: Function that waits the given number of seconds. Tests pass
            a fake here so that they do not wait.

    Returns:
        The decoded response body.

    Raises:
        ValueError: If `retries` is negative.
        BackendError: (or `error`) on HTTP errors, connection errors, invalid
            JSON or a response that is not a JSON object.
    """
    if retries < 0:
        raise ValueError(f"retries must be 0 or more, got {retries}")
    data = json.dumps(payload).encode("utf-8")
    all_headers = {"Content-Type": "application/json", **(headers or {})}
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=data, headers=all_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.load(response)
            break
        # HTTPError is a subclass of URLError, so it must be caught first.
        except urllib.error.HTTPError as http_error:
            detail = http_error.read().decode("utf-8", errors="replace")
            if http_error.code in RETRY_STATUSES and attempt < retries:
                sleep(_retry_delay(attempt, http_error.headers.get("Retry-After")))
                attempt += 1
                continue
            after = f" (after {attempt} retries)" if attempt else ""
            raise error(
                f"{service} returned HTTP {http_error.code}{after}: {detail}"
            ) from http_error
        except urllib.error.URLError as url_error:
            hint = f" {unreachable_hint}" if unreachable_hint else ""
            raise error(
                f"Cannot reach {service} at {url}: {url_error.reason}.{hint}"
            ) from url_error
        except json.JSONDecodeError as json_error:
            raise error(f"{service} returned invalid JSON: {json_error}") from json_error

    if not isinstance(body, dict):
        raise error(f"Expected a JSON object from {service}, got {type(body).__name__}")
    return body
