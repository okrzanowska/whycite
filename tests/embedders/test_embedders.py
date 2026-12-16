from typing import Any

import pytest

from whycite.backends import OllamaError
from whycite.embedders import Embedder, FakeEmbedder, OllamaEmbedder, registry

# --- FakeEmbedder ---


def test_fake_vectors_have_requested_length() -> None:
    vectors = FakeEmbedder(dimensions=16).embed(["one two", "three"])
    assert [len(v) for v in vectors] == [16, 16]


def test_fake_counts_words_case_insensitively() -> None:
    a, b = FakeEmbedder().embed(["Eclipse eclipse", "ECLIPSE"])
    assert sum(a) == 2.0
    assert [x / 2 for x in a] == b


def test_fake_is_deterministic_across_instances() -> None:
    assert FakeEmbedder().embed(["same text"]) == FakeEmbedder().embed(["same text"])


def test_fake_empty_text_is_zero_vector() -> None:
    assert FakeEmbedder(dimensions=4).embed([""]) == [[0.0, 0.0, 0.0, 0.0]]


def test_fake_rejects_non_positive_dimensions() -> None:
    with pytest.raises(ValueError, match="positive"):
        FakeEmbedder(dimensions=0)


# --- OllamaEmbedder, with a fake transport ---


class RecordingPost:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.requests: list[tuple[str, dict[str, Any], float]] = []

    def __call__(self, url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.requests.append((url, payload, timeout))
        return self.reply


def test_ollama_embeds_all_texts_in_one_request() -> None:
    post = RecordingPost({"embeddings": [[1, 0], [0.5, 0.5]]})
    embedder = OllamaEmbedder("nomic-embed-text", base_url="http://box:11434/", post_json=post)

    vectors = embedder.embed(["a", "b"])

    assert vectors == [[1.0, 0.0], [0.5, 0.5]]
    assert all(isinstance(x, float) for x in vectors[0])
    assert post.requests == [
        ("http://box:11434/api/embed", {"model": "nomic-embed-text", "input": ["a", "b"]}, 120.0)
    ]


def test_ollama_no_texts_makes_no_request() -> None:
    post = RecordingPost({"embeddings": []})
    assert OllamaEmbedder("m", post_json=post).embed([]) == []
    assert post.requests == []


@pytest.mark.parametrize("reply", [{}, {"embeddings": [[1.0]]}, {"embeddings": "oops"}])
def test_ollama_wrong_reply_raises(reply: dict[str, Any]) -> None:
    with pytest.raises(OllamaError, match="Expected 2 embeddings"):
        OllamaEmbedder("m", post_json=RecordingPost(reply)).embed(["a", "b"])


def test_ollama_rejects_non_http_base_url() -> None:
    with pytest.raises(ValueError, match="http"):
        OllamaEmbedder("m", base_url="file:///tmp")


def test_registered_embedders_satisfy_protocol() -> None:
    assert registry.names() == ["fake", "ollama"]
    embedder: Embedder = registry.create("fake", dimensions=8)
    assert len(embedder.embed(["x"])[0]) == 8
