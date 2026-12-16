from whycite import Source
from whycite.core.prompt import build_prompt

SOURCES = [
    Source(id="a", text="First."),
    Source(id="b", text="Second."),
    Source(id="c", text="Third."),
]


def test_sources_and_query_are_included_in_order() -> None:
    prompt = build_prompt("Why?", SOURCES)
    assert prompt.index("[a] First.") < prompt.index("[b] Second.") < prompt.index("[c] Third.")
    assert prompt.endswith("Question: Why?\nAnswer:")


def test_removing_a_source_changes_only_that_line() -> None:
    full = build_prompt("Why?", SOURCES)
    without_b = build_prompt("Why?", [SOURCES[0], SOURCES[2]])
    assert without_b == full.replace("[b] Second.\n", "")


def test_custom_template() -> None:
    prompt = build_prompt("Q", SOURCES[:1], template="{query} | {sources}")
    assert prompt == "Q | [a] First."


def test_no_sources() -> None:
    assert "Sources:\n\n" in build_prompt("Q", [])
