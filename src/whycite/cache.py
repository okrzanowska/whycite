"""Caching of LLM calls, so repeated attribution runs cost nothing.

`CachedBackend` wraps any backend and is itself a backend, so attribution
methods use it without knowing that a cache exists.
"""

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from types import TracebackType

from whycite.backends.base import Backend
from whycite.core.models import Generation


class CachedBackend:
    """Backend wrapper that remembers responses by prompt.

    The cache key is a SHA-256 hash of a namespace and the prompt. The namespace
    must identify the model and its settings, otherwise a response from one
    model could be returned for another. It is taken from the wrapped backend's
    ``cache_key`` attribute (for example `OllamaBackend.cache_key`) or given
    explicitly.

    With ``path=None`` responses are kept in memory for the lifetime of the
    object. With a path they are stored in a SQLite file and reused across runs.
    Caching also freezes one sample when temperature is above 0, which makes
    attribution results reproducible.

    It is safe to share between threads: cache reads and writes are guarded by
    a lock, while the wrapped backend is called outside it, so calls for
    different prompts still run in parallel. Two threads that miss the same
    prompt at the same time may both call the backend; the second response
    overwrites the first.

    Example:
        >>> from whycite.backends import FakeBackend
        >>> fake = FakeBackend(default="hi")
        >>> backend = CachedBackend(fake, namespace="fake")
        >>> backend.generate("p").text, backend.generate("p").text
        ('hi', 'hi')
        >>> len(fake.calls), backend.hits, backend.misses
        (1, 1, 1)
    """

    def __init__(
        self,
        backend: Backend,
        *,
        path: str | Path | None = None,
        namespace: str | None = None,
    ) -> None:
        """Wrap a backend with a cache.

        Args:
            backend: The backend that makes the real LLM calls.
            path: SQLite file for a persistent cache, e.g.
                ``".whycite_cache/llm.sqlite"``. Parent folders are created.
                ``None`` keeps the cache in memory only.
            namespace: Identifies the model and settings. Defaults to the
                backend's ``cache_key`` attribute.

        Raises:
            ValueError: If no namespace is given and the backend has no
                ``cache_key`` attribute.
        """
        if namespace is None:
            namespace = getattr(backend, "cache_key", None)
        if not isinstance(namespace, str):
            raise ValueError(
                f"{type(backend).__name__} has no cache_key; pass namespace= that identifies "
                "the model and its settings"
            )
        self.backend = backend
        self.namespace = namespace
        self.hits = 0
        self.misses = 0
        self._memory: dict[str, Generation] = {}
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            # Other threads may use the connection too; `_lock` makes sure only one at a time.
            self._db = sqlite3.connect(path, check_same_thread=False)
            with self._db:
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS generations (key TEXT PRIMARY KEY, value TEXT)"
                )

    def _key(self, prompt: str) -> str:
        """Return a fixed-length key for the namespace and prompt."""
        raw = json.dumps([self.namespace, prompt], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def generate(self, prompt: str) -> Generation:
        """Return a cached response, or call the wrapped backend and store its response."""
        key = self._key(prompt)
        with self._lock:
            cached = self._load(key)
            if cached is not None:
                self.hits += 1
                return cached
            self.misses += 1
        generation = self.backend.generate(prompt)  # outside the lock, so calls overlap
        with self._lock:
            self._store(key, generation)
        return generation

    def _load(self, key: str) -> Generation | None:
        if self._db is None:
            return self._memory.get(key)
        row = self._db.execute("SELECT value FROM generations WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        logprobs = data["token_logprobs"]
        tokens = data.get("tokens")  # missing in files written before tokens were stored
        return Generation(
            text=data["text"],
            token_logprobs=tuple(logprobs) if logprobs is not None else None,
            tokens=tuple(tokens) if tokens is not None else None,
        )

    def _store(self, key: str, generation: Generation) -> None:
        if self._db is None:
            self._memory[key] = generation
            return
        logprobs, tokens = generation.token_logprobs, generation.tokens
        value = json.dumps(
            {
                "text": generation.text,
                "token_logprobs": list(logprobs) if logprobs is not None else None,
                "tokens": list(tokens) if tokens is not None else None,
            }
        )
        with self._db:  # commits the transaction, or rolls it back on error
            self._db.execute(
                "INSERT OR REPLACE INTO generations (key, value) VALUES (?, ?)", (key, value)
            )

    def close(self) -> None:
        """Close the SQLite file, if one is open.

        Call it after all calls have finished: a response that arrives after
        closing is kept in memory only, not in the file.
        """
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def __enter__(self) -> "CachedBackend":
        """Allow ``with CachedBackend(...) as backend:`` to close the file automatically."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the cache when leaving a ``with`` block."""
        self.close()
