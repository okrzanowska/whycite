"""Retries in `whycite._http.post_json`, over real HTTP to a scripted local server."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from whycite._http import MAX_RETRY_AFTER, MAX_RETRY_DELAY, _retry_delay, post_json
from whycite.backends import BackendError, OpenAIBackend, OpenAIError

Reply = tuple[int, dict[str, str], str]
"""Status, extra headers and body of one scripted reply."""

OK: Reply = (200, {}, '{"ok": true}')


class ScriptedServer(HTTPServer):
    """Answers POST requests with the scripted replies, in order; the last one repeats."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)  # port 0: the OS picks a free port
        self.replies: list[Reply] = [OK]
        self.requests = 0


class _Handler(BaseHTTPRequestHandler):
    server: ScriptedServer

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        replies = self.server.replies
        status, headers, body = replies[min(self.server.requests, len(replies) - 1)]
        self.server.requests += 1
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        pass  # keep test output clean


@pytest.fixture
def server() -> Iterator[ScriptedServer]:
    scripted = ScriptedServer()
    # A short poll interval makes shutdown() return quickly after each test.
    thread = threading.Thread(
        target=scripted.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield scripted
    scripted.shutdown()
    scripted.server_close()


def url(server: ScriptedServer) -> str:
    return f"http://127.0.0.1:{server.server_port}/v1"


class FakeSleep:
    """Records the waits instead of waiting."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def error_reply(status: int, headers: dict[str, str] | None = None) -> Reply:
    return (status, headers or {}, json.dumps({"error": f"status {status}"}))


def test_succeeds_after_a_rate_limit(server: ScriptedServer) -> None:
    server.replies = [error_reply(429), OK]
    sleep = FakeSleep()
    assert post_json(url(server), {}, 5.0, retries=2, sleep=sleep) == {"ok": True}
    assert server.requests == 2
    assert sleep.waits == [0.5]


def test_gives_up_after_the_last_retry(server: ScriptedServer) -> None:
    server.replies = [error_reply(503)]
    sleep = FakeSleep()
    with pytest.raises(BackendError, match=r"HTTP 503 \(after 2 retries\): .*status 503"):
        post_json(url(server), {}, 5.0, retries=2, sleep=sleep)
    assert server.requests == 3  # the first try and 2 retries
    assert sleep.waits == [0.5, 1.0]


@pytest.mark.parametrize("status", [500, 502, 504])
def test_server_errors_are_retried(server: ScriptedServer, status: int) -> None:
    server.replies = [error_reply(status), OK]
    assert post_json(url(server), {}, 5.0, retries=1, sleep=FakeSleep()) == {"ok": True}


@pytest.mark.parametrize("status", [400, 401, 404])
def test_client_errors_are_not_retried(server: ScriptedServer, status: int) -> None:
    server.replies = [error_reply(status), OK]
    sleep = FakeSleep()
    with pytest.raises(BackendError, match=f"HTTP {status}: "):
        post_json(url(server), {}, 5.0, retries=2, sleep=sleep)
    assert server.requests == 1
    assert sleep.waits == []


def test_no_retries_by_default(server: ScriptedServer) -> None:
    server.replies = [error_reply(429), OK]
    with pytest.raises(BackendError, match="HTTP 429: "):
        post_json(url(server), {}, 5.0, sleep=FakeSleep())
    assert server.requests == 1


def test_retry_after_header_sets_the_wait(server: ScriptedServer) -> None:
    server.replies = [error_reply(429, {"Retry-After": "3"}), OK]
    sleep = FakeSleep()
    post_json(url(server), {}, 5.0, retries=1, sleep=sleep)
    assert sleep.waits == [3.0]


def test_negative_retries_are_rejected() -> None:
    with pytest.raises(ValueError, match="retries"):
        post_json("http://127.0.0.1:1/", {}, 5.0, retries=-1)


@pytest.mark.parametrize(
    ("attempt", "retry_after", "expected"),
    [
        (0, None, 0.5),
        (1, None, 1.0),
        (3, None, 4.0),
        (10, None, MAX_RETRY_DELAY),  # the exponential backoff is capped
        (5000, None, MAX_RETRY_DELAY),  # no OverflowError for a huge attempt number
        (0, "2.5", 2.5),
        (0, "0", 0.0),
        (0, "100000", MAX_RETRY_AFTER),  # a very long Retry-After is capped
        (1, "-1", 1.0),  # invalid: fall back to the backoff
        (1, "soon", 1.0),
        (1, "Wed, 21 Oct 2015 07:28:00 GMT", 1.0),  # HTTP-date form is not parsed
    ],
)
def test_retry_delay(attempt: int, retry_after: str | None, expected: float) -> None:
    assert _retry_delay(attempt, retry_after) == expected


# --- OpenAIBackend passes max_retries on to post_json ---


def test_openai_backend_retries_by_default(server: ScriptedServer) -> None:
    content = json.dumps({"choices": [{"message": {"content": "Blue."}}]})
    # Retry-After: 0 keeps the test from waiting.
    server.replies = [error_reply(429, {"Retry-After": "0"}), (200, {}, content)]
    backend = OpenAIBackend("m", base_url=url(server), api_key="sk-test")
    assert backend.max_retries == 2
    assert backend.generate("Why is the sky blue?").text == "Blue."
    assert server.requests == 2


def test_openai_backend_retries_can_be_turned_off(server: ScriptedServer) -> None:
    server.replies = [error_reply(429, {"Retry-After": "0"}), OK]
    backend = OpenAIBackend("m", base_url=url(server), api_key="sk-test", max_retries=0)
    with pytest.raises(OpenAIError, match="HTTP 429"):
        backend.generate("hi")
    assert server.requests == 1


def test_openai_backend_rejects_negative_retries() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        OpenAIBackend("m", base_url="http://localhost:1/v1", max_retries=-1)
