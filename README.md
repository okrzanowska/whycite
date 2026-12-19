# whycite

**See which retrieved sources an LLM answer really relies on, and which sentences no source supports.**

[![CI](https://github.com/okrzanowska/whycite/actions/workflows/ci.yml/badge.svg)](https://github.com/okrzanowska/whycite/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/okrzanowska/whycite/blob/main/examples/quickstart.ipynb)

![whycite HTML report: clicking each answer sentence highlights the sources that support it; the made-up sentence about Mars is underlined in red and no source supports it](https://raw.githubusercontent.com/okrzanowska/whycite/main/docs/assets/report.gif)

*A real run with `llama3.2` (3B) on Ollama: the first two sentences come from sources [1] and [2], the third was made up and no source supports it.*

RAG pipelines show "sources" next to answers, but a source that was retrieved, or even
cited by the model, is not necessarily a source the answer is based on. whycite answers two
questions for every sentence of an answer:

- **Which sources does it depend on?** Remove a source, regenerate, measure the change (leave-one-out).
- **Is it supported at all?** Ask the model whether a source states the sentence (judge). Sentences
  that no source supports are likely hallucinations.

It works **black-box with models behind an API** (any OpenAI-compatible server, Ollama, or your
own backend), not only with open weights on a GPU, and the core has **no dependencies**.

> **Status: alpha (0.1).** The API may still change. Scores were measured on a
> [50-question benchmark](#what-we-measured) with one small model; see
> [Limitations](#limitations) before relying on thresholds.

## Install

```bash
pip install whycite
```

whycite has no runtime dependencies. For a local, free model install [Ollama](https://ollama.com)
and pull a model: `ollama pull llama3.2`.

## Quickstart

No setup? [Run this example in Colab](https://colab.research.google.com/github/okrzanowska/whycite/blob/main/examples/quickstart.ipynb)
with a free model, or with your OpenAI key.

```python
from whycite import attribute

result = attribute(
    "When was the total solar eclipse and how long did totality last?",
    sources=[
        "A total solar eclipse crossed North America on April 8, 2024.",
        "In some places totality lasted about four minutes.",
        "Cats sleep between 12 and 16 hours a day.",
    ],
    answer="The total solar eclipse crossed North America on April 8, 2024. "
    "In some places totality lasted about four minutes. "
    "The next eclipse will be visible from Mars.",
    llm="ollama:llama3.2",
    method="judge",
)

# Sentences no source supports: [Sentence(index=2, text='The next eclipse ...', ...)]
result.unsupported(threshold=0.5)
# Best source of the first sentence: [(Source(id='1', ...), 0.75)]
result.top_sources(0, k=1)
# The report above; in Jupyter, just display `result`.
result.to_html("report.html")
```

Leave out `answer=` and whycite generates it with the same model first.
Use `llm="openai:gpt-4o-mini"` (with `OPENAI_API_KEY` set) or any OpenAI-compatible server:

```python
from whycite.backends import OpenAIBackend

llm = OpenAIBackend("my-model", base_url="http://localhost:8000/v1")  # vLLM, LM Studio, ...
```

## Methods

| `method=` | Question it answers | LLM calls | Needs |
|---|---|---|---|
| `"judge"` (default) | Does the source **state** the sentence? Score = P(yes) in [0, 1]. Best for finding hallucinations. | sentences × sources, 1–3 tokens each | `llm` (logprobs give graded scores, otherwise 0/1) |
| `"loo"` | Does the model say it **because of** the source? Influence ≈ similarity with all sources − without one. | sources + 1 full answers | `llm`, `embedder` |
| `"embedding"` | Which source is most **similar**? A cheap baseline. | none | `embedder` |

Similarity is not influence: in the example above the embedding baseline gives the made-up Mars
sentence a support of 0.75, because it talks about eclipses like source [1]. The judge gives it 0.04.

Every call can be cached in a SQLite file with `cache="whycite.sqlite"`, so a second run is free.

### What we measured

A [benchmark](benchmarks/) on 50 [HotpotQA](https://hotpotqa.github.io/) questions with known true
sources. Across the 50 answers there are 76 supported sentences, 50 fabricated ones (a swapped
name or year) and 50 true facts that no given source contains. Model: `llama3.2` (3B) through
Ollama, embedder `nomic-embed-text`.

| `method=` | right source ranked first | AUROC: supported vs unsupported | `unsupported()` precision / recall |
|---|---|---|---|
| `"judge"` | 0.99 | 0.98 | 0.86 / 0.98 at 0.5 |
| `"embedding"` | 0.89 | 0.79 (only 0.65 vs fabricated) | 0.70 / 0.90 at 0.92\* |
| `"loo"` | 0.42 | 0.62 | 0.63 / 0.91 at 0.12\* |

AUROC 0.5 means the score cannot tell supported and unsupported sentences apart, 1.0 means it
always can. \* Threshold tuned on the same data, so these numbers are optimistic.

Read these numbers with the caveats: supported sentences are copied word for word from their
source (no paraphrases), the answers are fixed rather than generated (a weak test for `loo`, which
warned in 26 of 50 cases), fabrications are made by rules, and 50 questions give rough numbers.
Details and per-kind results:
[`benchmarks/results/ollama_llama3.2.md`](benchmarks/results/ollama_llama3.2.md).

## Limitations

- **Thresholds depend on the method and the model.** There is no default threshold in
  `unsupported()` on purpose. Use `support()` values to pick one.
- **Small models are noisy judges.** The 3B model missed paraphrased technical sentences and
  sentences that start with a pronoun ("It is 8,849 metres high."), because each sentence is judged
  on its own.
- **Leave-one-out is only as stable as the model.** Removing any source can change a small
  model's whole answer, and the scores reflect that. whycite warns when the model would not give the
  attributed answer itself (`UnreliableAttributionWarning`).
- **Cost.** Every method except `embedding` makes several LLM calls per answer.

## How it compares

| Project | Approach | Difference |
|---|---|---|
| [ContextCite](https://github.com/MadryLab/context-cite) | context ablations + linear surrogate | needs model weights (Hugging Face); whycite works with API models |
| [TracLLM](https://github.com/Wang-Yanting/TracLLM) | Shapley, LOO and more for long contexts | research code; whycite aims at a small, typed library API |
| LlamaIndex `CitationQueryEngine` | the LLM writes citations itself | a model can cite a source it did not use; whycite measures it |
| embedding-based citation tools | similarity between answer and chunks | similarity ≠ influence (see above) |

## Roadmap

LangChain / LlamaIndex callbacks, Anthropic and Hugging Face backends, Shapley sampling,
paraphrased sentences in the benchmark, a terminal view. Contributions welcome:
see [CONTRIBUTING.md](CONTRIBUTING.md) and issues labelled `good first issue`.

## References

whycite implements existing methods; please cite the original work.

- Leave-one-out: B. Cohen-Wang, H. Shah, K. Georgiev, A. Madry, *ContextCite: Attributing Model
  Generation to Context*, 2024, [arXiv:2409.00729](https://arxiv.org/abs/2409.00729) (as a baseline),
  and Y. Wang, W. Zou, R. Geng, J. Jia, *TracLLM: A Generic Framework for Attributing Long Context
  LLMs*, USENIX Security 2025, [arXiv:2506.04202](https://arxiv.org/abs/2506.04202).
- Judge: the attribution question of H. Rashkin et al., *Measuring Attribution in Natural Language
  Generation Models*, 2021, [arXiv:2112.12870](https://arxiv.org/abs/2112.12870); automatic checks of
  this kind are compared in O. Honovich et al., *TRUE: Re-evaluating Factual Consistency
  Evaluation*, NAACL 2022, [arXiv:2204.04991](https://arxiv.org/abs/2204.04991).
- Benchmark data: Z. Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question
  Answering*, EMNLP 2018, [arXiv:1809.09600](https://arxiv.org/abs/1809.09600)
  ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).

## Development

```bash
uv sync                 # create .venv and install dev tools
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type check (strict)
uv run pytest           # tests and doctests with coverage
```

Tests never call a real API: they use `FakeBackend`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
