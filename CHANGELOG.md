# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

First public release, planned as 0.1.0.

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
