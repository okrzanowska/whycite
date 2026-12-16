import re
import sys
import types
from pathlib import Path

import pytest

from whycite import AttributionResult, Sentence, Source
from whycite.viz import render_document, render_fragment

ANSWER = "It was in April 2024. The moon is cheese."
SENTENCES = (
    Sentence(index=0, text="It was in April 2024.", start=0, end=21),
    Sentence(index=1, text="The moon is cheese.", start=22, end=41),
)
SOURCES = (
    Source(id="1", text="The eclipse was in April 2024."),
    Source(id="2", text="Cats sleep a lot."),
)


def make(
    answer: str = ANSWER,
    sources: tuple[Source, ...] = SOURCES,
    sentences: tuple[Sentence, ...] = SENTENCES,
    scores: tuple[tuple[float, ...], ...] = ((0.4, -0.1), (0.01, 0.0)),
) -> AttributionResult:
    return AttributionResult(
        query="When was the eclipse?",
        answer=answer,
        sources=sources,
        sentences=sentences,
        scores=scores,
        method="loo",
    )


def test_every_sentence_is_a_span_with_one_score_per_source() -> None:
    fragment = render_fragment(make())
    scores = re.findall(r'data-scores="([^"]*)"', fragment)
    assert scores == ["0.4,-0.1", "0.01,0.0"]
    assert fragment.count('class="wc-src"') == len(SOURCES)


def test_text_between_sentences_is_kept() -> None:
    answer = "First one.\n\nSecond one."
    sentences = (
        Sentence(index=0, text="First one.", start=0, end=10),
        Sentence(index=1, text="Second one.", start=12, end=23),
    )
    fragment = render_fragment(make(answer=answer, sentences=sentences, scores=((0.1, 0.0),) * 2))
    assert "First one.</span>\n\n<span" in fragment


def test_user_text_is_escaped_everywhere() -> None:
    evil = '<script>alert("x")</script>'
    result = AttributionResult(
        query=evil,
        answer=evil,
        sources=(Source(id='"><img src=x onerror=alert(1)>', text=evil),),
        sentences=(Sentence(index=0, text=evil, start=0, end=len(evil)),),
        scores=((0.5,),),
        method=evil,
    )
    fragment = render_fragment(result)
    assert "<img" not in fragment
    assert fragment.count("<script>") == 1  # only our own script
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in fragment


def test_threshold_marks_only_unsupported_sentences() -> None:
    marked = render_fragment(make(), threshold=0.1)
    assert marked.count('class="wc-s wc-unsupported"') == 1
    assert "1 sentence(s) below threshold 0.1" in marked
    assert 'class="wc-s wc-unsupported"' not in render_fragment(make())


def test_negative_scores_get_no_highlight() -> None:
    fragment = render_fragment(make())
    assert '<td class="wc-num" style="background: rgba(34, 160, 90, 0.00)">-0.10</td>' in fragment


def test_result_without_sources_renders_na() -> None:
    result = make(sources=(), scores=((), ()))
    fragment = render_fragment(result, threshold=0.1)
    assert "support n/a" in fragment
    assert fragment.count('wc-unsupported"') == 2


def test_each_render_gets_its_own_id() -> None:
    ids = {re.search(r'id="(whycite-[0-9a-f]+)"', render_fragment(make()))[1] for _ in range(3)}  # type: ignore[index]
    assert len(ids) == 3


def test_document_is_a_complete_page() -> None:
    document = render_document(make(), title="<Report>")
    assert document.startswith("<!DOCTYPE html>")
    assert '<meta charset="utf-8">' in document
    assert "<title>&lt;Report&gt;</title>" in document


def test_to_html_returns_and_saves_the_same_page(tmp_path: Path) -> None:
    path = tmp_path / "report.html"
    document = make().to_html(path, threshold=0.1)
    assert path.read_text(encoding="utf-8") == document
    assert "wc-unsupported" in document


def test_repr_html_is_a_fragment_for_jupyter() -> None:
    fragment = make()._repr_html_()
    assert fragment.startswith('<div class="whycite"')


def test_show_displays_html_through_ipython(monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[tuple[str, str]] = []
    fake = types.ModuleType("IPython.display")
    fake.HTML = lambda markup: ("HTML", markup)  # type: ignore[attr-defined]
    fake.display = shown.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython.display", fake)

    make().show(threshold=0.1)

    [(kind, markup)] = shown
    assert kind == "HTML"
    assert "wc-unsupported" in markup


def test_show_without_ipython_points_to_to_html(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "IPython.display", None)
    with pytest.raises(ImportError, match="to_html"):
        make().show()
