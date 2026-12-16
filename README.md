# whycite

> Source attribution for RAG: see which retrieved sources actually influenced an LLM answer,
> and which answer sentences have no support in any source.

**Status:** early development, not usable yet.

## Development

```bash
uv sync                 # create .venv and install dev tools
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type check
uv run pytest           # tests with coverage
```

## License

[MIT](LICENSE)
