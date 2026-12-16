# Contributing to whycite

Thanks for your interest! whycite is small and built from plugins, so most contributions are one
new module plus its tests: a backend, a method, a scorer, a segmenter or an integration.
Issues labelled [`good first issue`](https://github.com/okrzanowska/whycite/labels/good%20first%20issue)
say which files to touch and when the work is done.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security problems are
reported privately, not as issues: see [SECURITY.md](SECURITY.md).

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs the right Python for you.

```bash
git clone https://github.com/okrzanowska/whycite
cd whycite
uv sync
uv run pytest
```

Before opening a pull request, run everything CI runs:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## How the code is organised

```
src/whycite/
  api.py            attribute(): the public entry point
  core/             data models (Source, Sentence, Generation, AttributionResult), prompts, vectors
  backends/         how to call an LLM: Backend protocol, fake, ollama, openai
  embedders/        how to embed text: Embedder protocol, fake, ollama
  methods/          attribution methods: embedding, loo, judge
  scorers/          how leave-one-out compares answers
  segmentation/     splitting answers into sentences
  viz/              HTML report
  cache.py          CachedBackend (memory or SQLite)
  _http.py          tiny JSON client on the standard library
```

Every plugin kind has a `Protocol` in its `base.py` and a `registry`. A new plugin is a class
that has the protocol's method and one line that registers it by name:

```python
# src/whycite/backends/mybackend.py
from whycite.backends.base import registry
from whycite.core.models import Generation


class MyBackend:
    def __init__(self, model: str) -> None:
        self.model = model

    def generate(self, prompt: str) -> Generation:
        raise NotImplementedError  # call your model here


registry.register("mybackend", MyBackend)
```

Then import it in the package's `__init__.py`, and `attribute(..., llm="mybackend:some-model")`
works.

## Rules of the project

- **No new runtime dependencies in the core.** whycite installs with zero dependencies. Heavy or
  framework-specific code goes into an optional extra (`pip install whycite[langchain]`), and the
  dependency is discussed in an issue first.
- **Tests never call real APIs.** Use `FakeBackend`, `FakeEmbedder` or a fake transport
  (`post_json=`). Coverage is 100% and should stay there.
- **Typed and documented.** `mypy --strict` passes, public functions have Google-style docstrings,
  and examples in docstrings are run as tests (doctests).
- **Cite methods.** A method or idea from a paper is cited in the module docstring and in the README.
  If you adapt someone's code, check its licence and keep the authors' notice.
- **No secrets.** API keys come from environment variables only; never commit them, and never put
  them into cache keys, `repr` or error messages.
- **Measure before claiming.** If a change is meant to improve scores, show the numbers (model,
  examples, before and after) in the pull request.

## Commits and pull requests

- Small pull requests: one feature or fix, with tests.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`.
- Fill in the pull request template; link the issue it closes.

## Questions

Open an issue or a discussion. "I don't understand X" is a good issue too: it usually means the
docs should say X.
