"""Run every attribution method on the HotpotQA benchmark and report the metrics.

Usage (from the repository root):

    uv run python benchmarks/run.py --llm ollama:llama3.2 --embedder ollama:nomic-embed-text

LLM calls are cached in ``benchmarks/.data/cache.sqlite``, so a second run with the same
model is free. Results go to ``benchmarks/results/<model>.json`` and ``<model>.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run as a script, not a package

import hotpotqa  # noqa: E402
import metrics  # noqa: E402

from whycite import attribute  # noqa: E402
from whycite.methods.loo import UnreliableAttributionWarning  # noqa: E402

HERE = Path(__file__).resolve().parent
UNSUPPORTED = ("fabricated", "outside")
JUDGE_THRESHOLD = 0.5  # P(yes) = 0.5, the judge's natural decision point


def run_method(
    cases: list[hotpotqa.Case], method: str, args: argparse.Namespace
) -> list[dict[str, Any]]:
    """Attribute every case with one method; return one record per answer sentence."""
    records: list[dict[str, Any]] = []
    for number, case in enumerate(cases, 1):
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UnreliableAttributionWarning)
            result = attribute(
                case.question,
                case.sources,
                answer=case.answer,
                llm=args.llm,
                method=method,
                embedder=args.embedder,
                cache=args.cache,
                max_workers=args.max_workers,
            )
        unreliable = any(issubclass(w.category, UnreliableAttributionWarning) for w in caught)
        for truth, sentence in zip(case.sentences, result.sentences, strict=True):
            records.append(
                {
                    "case": case.id,
                    "kind": truth.kind,
                    "source": truth.source,
                    "starts_with_pronoun": truth.starts_with_pronoun,
                    "scores": list(result.scores[sentence.index]),
                    "support": result.support(sentence.index),
                    "unreliable": unreliable,
                }
            )
        print(
            f"  {method}: {number}/{len(cases)} ({time.perf_counter() - start:.1f} s)", flush=True
        )
    return records


def summarize(records: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """Compute the metrics for one method."""
    supported = [r for r in records if r["kind"] == "supported"]
    support = [r["support"] for r in records]
    flags = [r["kind"] in UNSUPPORTED for r in records]
    threshold = JUDGE_THRESHOLD if method == "judge" else metrics.best_threshold(support, flags)
    precision, recall = metrics.precision_recall(support, flags, threshold)

    def separation(kind: str) -> float:  # AUROC of supported vs one kind of unsupported
        return metrics.auroc(
            [r["support"] for r in supported], [r["support"] for r in records if r["kind"] == kind]
        )

    def top1(rows: list[dict[str, Any]]) -> float:
        return metrics.top1_accuracy([r["scores"] for r in rows], [r["source"] for r in rows])

    return {
        "method": method,
        "sentences": len(records),
        "top1": top1(supported),
        "top1_pronoun": top1([r for r in supported if r["starts_with_pronoun"]]),
        "top1_other": top1([r for r in supported if not r["starts_with_pronoun"]]),
        "auroc": metrics.auroc(
            [r["support"] for r in supported],
            [r["support"] for r in records if r["kind"] in UNSUPPORTED],
        ),
        "auroc_fabricated": separation("fabricated"),
        "auroc_outside": separation("outside"),
        "threshold": threshold,
        "threshold_is_tuned": method != "judge",
        "precision": precision,
        "recall": recall,
        "unreliable_cases": len({r["case"] for r in records if r["unreliable"]}),
    }


def markdown(summaries: list[dict[str, Any]], args: argparse.Namespace, n_cases: int) -> str:
    """Render the results as Markdown tables."""

    def f(x: float) -> str:
        return "–" if x != x else f"{x:.2f}"  # nan -> dash

    lines = [
        f"# HotpotQA benchmark: `{args.llm}`",
        "",
        f"{n_cases} cases, seed {args.seed}, embedder `{args.embedder}`.",
        "",
        "## Which source? (supported sentences)",
        "",
        "| method | top-1 accuracy | starts with a pronoun | other sentences |",
        "|---|---|---|---|",
        *(
            f"| `{s['method']}` | {f(s['top1'])} | {f(s['top1_pronoun'])} | {f(s['top1_other'])} |"
            for s in summaries
        ),
        "",
        "## Is it supported? (supported vs unsupported sentences)",
        "",
        "AUROC: 0.5 = cannot tell them apart, 1.0 = always can. Precision and recall of "
        "`unsupported(threshold)`; thresholds marked * were tuned on this data (optimistic).",
        "",
        "| method | AUROC | vs fabricated | vs outside | threshold | precision | recall |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| `{s['method']}` | {f(s['auroc'])} | {f(s['auroc_fabricated'])} "
            f"| {f(s['auroc_outside'])} "
            f"| {f(s['threshold'])}{'*' if s['threshold_is_tuned'] else ''} "
            f"| {f(s['precision'])} | {f(s['recall'])} |"
            for s in summaries
        ),
    ]
    loo = [s for s in summaries if s["method"] == "loo"]
    if loo:
        lines += [
            "",
            f"`loo` warned that the model would not give the attributed answer itself "
            f"in {loo[0]['unreliable_cases']} of {n_cases} cases.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Parse arguments, run the benchmark and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm", default="ollama:llama3.2")
    parser.add_argument("--embedder", default="ollama:nomic-embed-text")
    parser.add_argument("--methods", default="embedding,judge,loo")
    parser.add_argument("-n", type=int, default=50, help="number of cases")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=1, help="parallel LLM calls")
    parser.add_argument("--cache", default=str(HERE / ".data" / "cache.sqlite"))
    args = parser.parse_args()

    cases = hotpotqa.build_cases(hotpotqa.load(), n=args.n, seed=args.seed)
    summaries, raw = [], {}
    for method in args.methods.split(","):
        records = run_method(cases, method, args)
        raw[method] = records
        summaries.append(summarize(records, method))

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    name = re.sub(r"[^\w.-]+", "_", args.llm)
    (out / f"{name}.json").write_text(
        json.dumps(
            {
                "args": {k: v for k, v in vars(args).items() if k != "cache"},
                "summaries": summaries,
                "records": raw,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    report = markdown(summaries, args, len(cases))
    (out / f"{name}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
