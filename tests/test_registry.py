import pytest

from whycite.registry import Registry


class Greeter:
    def __init__(self, greeting: str = "hello") -> None:
        self.greeting = greeting


def test_create_returns_new_instance_with_kwargs() -> None:
    registry: Registry[Greeter] = Registry("greeter")
    registry.register("greeter", Greeter)

    first = registry.create("greeter", greeting="hi")
    second = registry.create("greeter")

    assert first.greeting == "hi"
    assert second.greeting == "hello"
    assert first is not second


def test_duplicate_name_is_rejected() -> None:
    registry: Registry[Greeter] = Registry("greeter")
    registry.register("greeter", Greeter)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("greeter", Greeter)


def test_unknown_name_lists_available_plugins() -> None:
    registry: Registry[Greeter] = Registry("backend")
    registry.register("ollama", Greeter)
    registry.register("fake", Greeter)
    with pytest.raises(ValueError, match="Unknown backend 'openai'. Available: fake, ollama"):
        registry.create("openai")


def test_unknown_name_in_empty_registry() -> None:
    registry: Registry[Greeter] = Registry("method")
    with pytest.raises(ValueError, match="Available: none"):
        registry.create("loo")


def test_names_are_sorted() -> None:
    registry: Registry[Greeter] = Registry("greeter")
    registry.register("b", Greeter)
    registry.register("a", Greeter)
    assert registry.names() == ["a", "b"]
