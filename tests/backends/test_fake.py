from whycite.backends import Backend, FakeBackend, registry


def test_first_matching_rule_wins() -> None:
    backend = FakeBackend({"eclipse": "first", "April": "second"}, default="none")
    assert backend.generate("eclipse in April").text == "first"
    assert backend.generate("only April here").text == "second"


def test_default_when_no_rule_matches() -> None:
    backend = FakeBackend({"eclipse": "yes"}, default="I don't know.")
    assert backend.generate("cats").text == "I don't know."


def test_no_rules_returns_default_or_empty() -> None:
    assert FakeBackend(default="fixed").generate("anything").text == "fixed"
    assert FakeBackend().generate("anything").text == ""


def test_callable_responses() -> None:
    backend = FakeBackend(lambda prompt: prompt.upper())
    assert backend.generate("abc").text == "ABC"


def test_same_prompt_gives_same_answer() -> None:
    backend = FakeBackend({"x": "y"})
    assert backend.generate("x") == backend.generate("x")


def test_calls_are_recorded_in_order() -> None:
    backend = FakeBackend()
    backend.generate("one")
    backend.generate("two")
    assert backend.calls == ["one", "two"]


def test_no_token_logprobs() -> None:
    assert FakeBackend().generate("x").token_logprobs is None


def test_simulates_leave_one_out() -> None:
    backend = FakeBackend({"April 2024": "The eclipse was in 2024."}, default="I don't know.")
    with_source = backend.generate("A total eclipse happened in April 2024.\nCats sleep a lot.")
    without_source = backend.generate("Cats sleep a lot.")
    assert with_source.text != without_source.text


def test_registered_as_fake_and_satisfies_protocol() -> None:
    assert "fake" in registry.names()
    backend: Backend = registry.create("fake", responses={"a": "b"}, default="c")
    assert isinstance(backend, FakeBackend)
    assert backend.generate("a").text == "b"
