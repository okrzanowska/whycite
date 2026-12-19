# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-20

### Added

- `examples/quickstart.ipynb`: a Colab notebook that runs the quickstart with a free Ollama model
  or an OpenAI key, with an "Open in Colab" badge in the README.
- `max_workers=` in `attribute()`, `JudgeMethod` and `LeaveOneOutMethod`: run independent LLM
  calls in parallel threads (about 3x faster for `judge` with a local Ollama server and 4
  workers). The default, 1, keeps calls sequential. `CachedBackend` can now be shared between
  threads.
- `benchmarks/run.py --max-workers`.
- `OpenAIBackend(max_retries=2)`: requests that fail with HTTP 429, 500, 502, 503 or 504 are
  repeated with exponential backoff (0.5 s doubling up to 8 s), honouring a `Retry-After` header
  of up to 60 s. Other errors, such as 400 or 401, are not retried. `max_retries=0` turns
  retries off.
- `benchmarks/`: a reproducible benchmark on HotpotQA (top-1 source accuracy, AUROC and
  precision/recall of `unsupported()` for every method). Not part of the package.

### Changed

- The default method of `attribute()` is now `"judge"` instead of `"loo"`. In the HotpotQA
  benchmark it ranked the right source first for 0.99 of supported sentences (`loo`: 0.42) and
  separated supported from unsupported sentences with an AUROC of 0.98 (`loo`: 0.62). It also
  needs no embedder. Pass `method="loo"` to keep the old behaviour.

### Fixed

- HTML report: score labels on strongly highlighted sources are now dark, so they stay readable
  (WCAG AA contrast).

## [0.1.0] - 2026-12-17

First public release.

### Added

- `attribute()`: one call from query, sources and answer to an `AttributionResult`.
- Methods: `judge` (P(yes) that a source states a sentence), `loo` (leave-one-out influence) and
  `embedding` (similarity baseline).
- Backends without dependencies: Ollama and any OpenAI-compatible Chat Completions API; `FakeBackend`
  for tests.
- Embedders: Ollama and `FakeEmbedder`; scorer `embedding_similarity`.
- Sentence segmentation, per-sentence scores, `support()` and `unsupported()`.
- `CachedBackend`: in-memory or SQLite cache of LLM calls.
- HTML report: `to_html()`, `show()` and automatic display in Jupyter.
- `UnreliableAttributionWarning` when the model would not give the attributed answer itself.

[Unreleased]: https://github.com/okrzanowska/whycite/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/okrzanowska/whycite/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/okrzanowska/whycite/releases/tag/v0.1.0
