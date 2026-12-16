import json
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from whycite.backends import Backend, BackendError, OpenAIBackend, OpenAIError, registry
from whycite.cache import CachedBackend

KEY = "sk-test-not-a-real-key"


class RecordingPost:
    """Fake transport: records requests and returns a fixed reply."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.requests: list[tuple[str, dict[str, Any], float, Mapping[str, str]]] = []

    def __call__(
        self, url: str, payload: dict[str, Any], timeout: float, headers: Mapping[str, str]
    ) -> dict[str, Any]:
        self.requests.append((url, payload, timeout, headers))
        return self.reply


def reply(content: object = "Blue light scatters.", logprobs: object = None) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "logprobs": logprobs}]
    }


@pytest.fixture(autouse=True)
def no_key_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_sends_one_user_message_with_bearer_key() -> None:
    post = RecordingPost(reply())
    backend = OpenAIBackend("gpt-4o-mini", api_key=KEY, timeout=5.0, post_json=post)

    generation = backend.generate("Why is the sky blue?")

    assert generation.text == "Blue light scatters."
    assert post.requests == [
        (
            "https://api.openai.com/v1/chat/completions",
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Why is the sky blue?"}],
                "temperature": 0.0,
                "seed": 0,
                "logprobs": True,
            },
            5.0,
            {"Authorization": f"Bearer {KEY}"},
        )
    ]


def test_key_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    post = RecordingPost(reply())
    OpenAIBackend("m", post_json=post).generate("p")
    assert post.requests[0][3] == {"Authorization": f"Bearer {KEY}"}


def test_official_api_without_key_fails_early() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIBackend("gpt-4o-mini")


def test_compatible_server_works_without_key() -> None:
    post = RecordingPost(reply())
    OpenAIBackend("llama3.2", base_url="http://localhost:11434/v1/", post_json=post).generate("p")
    url, _, _, headers = post.requests[0]
    assert url == "http://localhost:11434/v1/chat/completions"
    assert headers == {}


def test_optional_settings_are_left_out_or_sent() -> None:
    post = RecordingPost(reply())
    OpenAIBackend(
        "o-model",
        api_key=KEY,
        temperature=None,
        seed=None,
        logprobs=False,
        max_completion_tokens=5,
        post_json=post,
    ).generate("p")
    assert post.requests[0][1] == {
        "model": "o-model",
        "messages": [{"role": "user", "content": "p"}],
        "max_completion_tokens": 5,
    }


def test_logprobs_and_tokens_are_parsed() -> None:
    content = [{"token": "Yes", "logprob": -0.1}, {"token": ".", "logprob": -0.5}]
    post = RecordingPost(reply("Yes.", {"content": content}))
    generation = OpenAIBackend("m", api_key=KEY, post_json=post).generate("p")
    assert generation.token_logprobs == (-0.1, -0.5)
    assert generation.tokens == ("Yes", ".")


@pytest.mark.parametrize("logprobs", [None, {}, {"content": None}, {"content": []}])
def test_missing_logprobs_give_none(logprobs: object) -> None:
    post = RecordingPost(reply("ok", logprobs))
    generation = OpenAIBackend("m", api_key=KEY, post_json=post).generate("p")
    assert (generation.token_logprobs, generation.tokens) == (None, None)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({}, "no choices"),
        ({"choices": []}, "no choices"),
        ({"choices": ["x"]}, "no choices"),
        ({"choices": [{"message": None}]}, "no message content"),
        (reply(content=None), "no message content"),
    ],
)
def test_invalid_replies_raise(body: dict[str, Any], message: str) -> None:
    backend = OpenAIBackend("m", api_key=KEY, post_json=RecordingPost(body))
    with pytest.raises(OpenAIError, match=message):
        backend.generate("p")


def test_key_never_appears_in_cache_key_or_repr() -> None:
    backend = OpenAIBackend("m", api_key=KEY)
    assert KEY not in backend.cache_key
    assert KEY not in repr(backend)
    assert CachedBackend(backend).namespace == backend.cache_key


def test_invalid_base_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="http"):
        OpenAIBackend("m", base_url="file:///etc/passwd")


def test_registered_as_openai_and_is_a_backend() -> None:
    backend: Backend = registry.create("openai", model="gpt-4o-mini", api_key=KEY)
    assert isinstance(backend, OpenAIBackend)
    assert issubclass(OpenAIError, BackendError)


# --- over real HTTP to a tiny local server that mimics the API ---


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            status, body = 401, {"error": {"message": "Incorrect API key provided"}}
        else:
            status, body = 200, reply(f"echo: {request['messages'][0]['content']}")
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def test_real_http_sends_the_authorization_header(server_url: str) -> None:
    backend = OpenAIBackend("m", base_url=server_url, api_key=KEY)
    assert backend.generate("hi").text == "echo: hi"


def test_http_error_shows_the_api_message_but_not_the_key(server_url: str) -> None:
    backend = OpenAIBackend("m", base_url=server_url, api_key="sk-wrong-key")
    with pytest.raises(OpenAIError, match="HTTP 401.*Incorrect API key") as error:
        backend.generate("hi")
    assert "sk-wrong-key" not in str(error.value)
