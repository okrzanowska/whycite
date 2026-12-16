import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from whycite.backends import Backend, BackendError, OllamaBackend, OllamaError, registry
from whycite.backends.ollama import _post_json


class RecordingPost:
    """Fake `post_json`: records requests and returns a fixed reply."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.requests: list[tuple[str, dict[str, Any], float]] = []

    def __call__(self, url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.requests.append((url, payload, timeout))
        return self.reply


# --- OllamaBackend logic, with a fake transport ---


def test_sends_deterministic_non_streaming_request() -> None:
    post = RecordingPost({"response": "Blue light scatters more."})
    backend = OllamaBackend("llama3.2", seed=7, timeout=5.0, post_json=post)

    generation = backend.generate("Why is the sky blue?")

    assert generation.text == "Blue light scatters more."
    assert generation.token_logprobs is None
    assert post.requests == [
        (
            "http://localhost:11434/api/generate",
            {
                "model": "llama3.2",
                "prompt": "Why is the sky blue?",
                "stream": False,
                "options": {"temperature": 0.0, "seed": 7},
                "logprobs": True,  # on by default, the judge method needs them
            },
            5.0,
        )
    ]


def test_trailing_slash_in_base_url_is_removed() -> None:
    post = RecordingPost({"response": "ok"})
    OllamaBackend("m", base_url="http://gpu-box:11434/", post_json=post).generate("p")
    assert post.requests[0][0] == "http://gpu-box:11434/api/generate"


def test_logprobs_are_requested_and_parsed() -> None:
    reply = {
        "response": "Hi there",
        "logprobs": [{"token": "Hi", "logprob": -0.1}, {"token": " there", "logprob": -0.5}],
    }
    post = RecordingPost(reply)
    generation = OllamaBackend("m", logprobs=True, post_json=post).generate("p")

    assert post.requests[0][1]["logprobs"] is True
    assert generation.token_logprobs == (-0.1, -0.5)
    assert generation.tokens == ("Hi", " there")


def test_logprobs_can_be_turned_off() -> None:
    post = RecordingPost({"response": "ok", "logprobs": [{"token": "ok", "logprob": -0.1}]})
    generation = OllamaBackend("m", logprobs=False, post_json=post).generate("p")
    assert "logprobs" not in post.requests[0][1]
    assert (generation.token_logprobs, generation.tokens) == (None, None)


def test_logprobs_missing_from_reply_give_none() -> None:
    post = RecordingPost({"response": "Hi"})
    assert OllamaBackend("m", logprobs=True, post_json=post).generate("p").token_logprobs is None


def test_reply_without_text_raises() -> None:
    backend = OllamaBackend("m", post_json=RecordingPost({"error": "model not found"}))
    with pytest.raises(OllamaError, match="no 'response'"):
        backend.generate("p")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "localhost:11434", "ftp://host"])
def test_non_http_base_url_is_rejected(url: str) -> None:
    with pytest.raises(ValueError, match="http"):
        OllamaBackend("m", base_url=url)


def test_ollama_error_is_a_backend_error() -> None:
    assert issubclass(OllamaError, BackendError)


def test_registered_as_ollama_and_satisfies_protocol() -> None:
    backend: Backend = registry.create("ollama", model="llama3.2")
    assert isinstance(backend, OllamaBackend)
    assert backend.model == "llama3.2"


# --- _post_json, over real HTTP to a tiny local server ---


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        status, body = {
            "/ok": (200, json.dumps({"echo": request})),
            "/missing": (404, '{"error": "model not found"}'),
            "/not-json": (200, "not json"),
            "/list": (200, "[1, 2]"),
        }[self.path]
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        pass  # keep test output clean


@pytest.fixture
def server_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)  # port 0: the OS picks a free port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_post_json_sends_and_decodes_json(server_url: str) -> None:
    assert _post_json(f"{server_url}/ok", {"a": 1}, 5.0) == {"echo": {"a": 1}}


def test_post_json_http_error_includes_status_and_body(server_url: str) -> None:
    with pytest.raises(OllamaError, match='HTTP 404: {"error": "model not found"}'):
        _post_json(f"{server_url}/missing", {}, 5.0)


def test_post_json_invalid_json(server_url: str) -> None:
    with pytest.raises(OllamaError, match="invalid JSON"):
        _post_json(f"{server_url}/not-json", {}, 5.0)


def test_post_json_non_object_reply(server_url: str) -> None:
    with pytest.raises(OllamaError, match="got list"):
        _post_json(f"{server_url}/list", {}, 5.0)


def test_post_json_unreachable_server_hints_at_ollama_serve() -> None:
    with socket.socket() as probe:  # find a port with nothing listening on it
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(OllamaError, match="ollama serve"):
        _post_json(f"http://127.0.0.1:{port}/api/generate", {}, 5.0)
