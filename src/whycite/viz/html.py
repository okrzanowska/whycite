"""Render an `AttributionResult` as self-contained HTML.

The output needs no internet and no JavaScript libraries: styles are inline,
and the static score table works even where scripts never run (GitHub's
notebook preview, e-mail). A small inline script only adds interactivity:
clicking an answer sentence highlights the sources that influenced it.

All text from the result (query, answer, sources, ids) is escaped, because it
comes from users, documents and LLMs and must never be interpreted as HTML.
"""

import html
import math
import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from whycite.core.models import AttributionResult

_GREEN = "34, 160, 90"

_STYLE = """
.whycite { font-family: system-ui, sans-serif; line-height: 1.5; max-width: 60rem; }
.whycite .wc-meta { color: #777; font-size: 0.85em; margin-bottom: 0.5em; }
.whycite .wc-answer { white-space: pre-wrap; font-size: 1.05em; }
.whycite .wc-s { border-radius: 3px; padding: 1px 2px; cursor: pointer; }
.whycite .wc-s.wc-active { outline: 2px solid rgb(34, 160, 90); }
.whycite .wc-unsupported { background: rgba(220, 50, 50, 0.18) !important;
  text-decoration: underline wavy rgb(220, 50, 50); text-underline-offset: 3px; }
.whycite .wc-legend { color: #777; font-size: 0.85em; }
.whycite .wc-table-wrap { overflow-x: auto; }
.whycite table { border-collapse: collapse; font-size: 0.85em; margin: 0.75em 0; }
.whycite th, .whycite td { border: 1px solid rgba(128, 128, 128, 0.35); padding: 2px 6px; }
.whycite td.wc-num { text-align: right; font-variant-numeric: tabular-nums; }
.whycite .wc-sources li { border-radius: 3px; padding: 1px 4px; margin: 2px 0; }
.whycite .wc-score { font-variant-numeric: tabular-nums; margin-left: 0.5em; color: #555; }
"""

# `__ID__` is replaced by a random hex id, never by user text.
_SCRIPT = """
(function () {
  var root = document.getElementById("__ID__");
  if (!root) { return; }
  var sentences = root.querySelectorAll(".wc-s");
  var sources = root.querySelectorAll(".wc-src");
  sentences.forEach(function (sentence) {
    sentence.addEventListener("click", function () {
      var wasActive = sentence.classList.contains("wc-active");
      sentences.forEach(function (other) { other.classList.remove("wc-active"); });
      var scores = sentence.dataset.scores ? sentence.dataset.scores.split(",").map(Number) : [];
      sources.forEach(function (source, j) {
        var label = source.querySelector(".wc-score");
        if (wasActive) {
          source.style.background = ""; label.textContent = ""; label.style.color = ""; return;
        }
        var value = scores[j];
        source.style.background = "rgba(__GREEN__, " + Math.max(0, Math.min(1, value)) + ")";
        label.textContent = (value >= 0 ? "+" : "") + value.toFixed(2);
        // From 0.4 on the grey label falls below WCAG AA contrast on the green.
        label.style.color = value >= 0.4 ? "#111" : "";
      });
      if (!wasActive) { sentence.classList.add("wc-active"); }
    });
  });
})();
"""


def _strength(score: float) -> float:
    """Map a score to a highlight opacity in [0, 1]; negative or missing means none.

    The scale is absolute on purpose, so results of different methods can be
    compared side by side: a similarity of 0.7 looks strong even if the
    sentence was not actually influenced, which is exactly what users should see.
    """
    if not math.isfinite(score):
        return 0.0
    return min(1.0, max(0.0, score))


def _format(score: float) -> str:
    return f"{score:+.2f}" if math.isfinite(score) else "n/a"


def _green(score: float) -> str:
    return f"background: rgba({_GREEN}, {_strength(score):.2f})"


def render_fragment(result: "AttributionResult", *, threshold: float | None = None) -> str:
    """Return an HTML fragment for embedding in a notebook or another page.

    Args:
        result: The attribution result to render.
        threshold: If given, sentences whose best source scores below it are
            marked as unsupported (possible hallucinations), as in
            `AttributionResult.unsupported`.

    Returns:
        A ``<div>`` with its own scoped styles and script.
    """
    root_id = f"whycite-{uuid.uuid4().hex[:12]}"
    esc = html.escape
    unsupported = (
        {s.index for s in result.unsupported(threshold)} if threshold is not None else set()
    )

    answer_parts: list[str] = []
    position = 0
    for sentence in result.sentences:
        answer_parts.append(esc(result.answer[position : sentence.start]))
        support = result.support(sentence.index)
        top = ", ".join(
            f"[{source.id}] {_format(score)}"
            for source, score in result.top_sources(sentence.index, k=3)
        )
        classes = "wc-s wc-unsupported" if sentence.index in unsupported else "wc-s"
        scores = ",".join(repr(float(score)) for score in result.scores[sentence.index])
        title = f"support {_format(support)}" + (f"; top sources: {top}" if top else "")
        answer_parts.append(
            f'<span class="{classes}" data-scores="{scores}" title="{esc(title)}" '
            f'style="{_green(support)}">{esc(sentence.text)}</span>'
        )
        position = sentence.end
    answer_parts.append(esc(result.answer[position:]))

    header = "".join(f"<th>[{esc(source.id)}]</th>" for source in result.sources)
    rows = []
    for sentence in result.sentences:
        support = result.support(sentence.index)
        cells = "".join(
            f'<td class="wc-num" style="{_green(score)}">{_format(score)}</td>'
            for score in result.scores[sentence.index]
        )
        flag = " ⚠" if sentence.index in unsupported else ""
        rows.append(
            f'<tr><td title="{esc(sentence.text)}">{sentence.index + 1}{flag}</td>'
            f'<td class="wc-num">{_format(support)}</td>{cells}</tr>'
        )

    sources = "".join(
        f'<li class="wc-src"><b>[{esc(source.id)}]</b> {esc(source.text)}'
        f'<span class="wc-score"></span></li>'
        for source in result.sources
    )

    if threshold is None:
        legend = "Green: support (score of the best source). Click a sentence to see its sources."
    else:
        legend = (
            f"Green: support. Red: {len(unsupported)} sentence(s) below threshold "
            f"{threshold:g}, no source supports them. Click a sentence to see its sources."
        )

    script = _SCRIPT.replace("__ID__", root_id).replace("__GREEN__", _GREEN)
    return (
        f'<div class="whycite" id="{root_id}"><style>{_STYLE}</style>'
        f'<div class="wc-meta">method: <b>{esc(result.method)}</b> · '
        f"question: {esc(result.query)}</div>"
        f'<p class="wc-answer">{"".join(answer_parts)}</p>'
        f'<p class="wc-legend">{esc(legend)}</p>'
        f'<div class="wc-table-wrap"><table><thead><tr><th>sentence</th><th>support</th>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f'<ol class="wc-sources">{sources}</ol>'
        f"<script>{script}</script></div>"
    )


def render_document(
    result: "AttributionResult",
    *,
    threshold: float | None = None,
    title: str = "whycite report",
) -> str:
    """Return a complete HTML page that can be saved and opened offline.

    Args:
        result: The attribution result to render.
        threshold: Optional threshold for marking unsupported sentences.
        title: Page title shown in the browser tab.

    Returns:
        A full HTML document.
    """
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title></head>"
        f'<body style="margin: 2rem;">{render_fragment(result, threshold=threshold)}'
        "</body></html>\n"
    )
