"""A small registry that maps plugin names (e.g. ``"openai"``, ``"loo"``) to factories."""

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Name-to-factory mapping for one kind of plugin.

    A factory is any callable that returns a plugin instance, usually the plugin
    class itself.

    Example:
        >>> registry: Registry[object] = Registry("backend")
        >>> registry.register("plain", object)
        >>> registry.names()
        ['plain']
    """

    def __init__(self, kind: str) -> None:
        """Create an empty registry.

        Args:
            kind: Human-readable plugin kind used in error messages, e.g. ``"backend"``.
        """
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str, factory: Callable[..., T]) -> None:
        """Register a factory under a name.

        Args:
            name: The name users pass to whycite, e.g. ``"ollama"``.
            factory: Callable that creates the plugin, usually its class.

        Raises:
            ValueError: If the name is already registered.
        """
        if name in self._factories:
            raise ValueError(f"A {self.kind} named {name!r} is already registered")
        self._factories[name] = factory

    def create(self, name: str, **kwargs: Any) -> T:
        """Create a plugin instance by name.

        Args:
            name: A registered name.
            **kwargs: Passed to the factory, e.g. ``model="llama3.2"``.

        Returns:
            A new plugin instance.

        Raises:
            ValueError: If no plugin with this name is registered.
        """
        try:
            factory = self._factories[name]
        except KeyError:
            available = ", ".join(self.names()) or "none"
            raise ValueError(f"Unknown {self.kind} {name!r}. Available: {available}") from None
        return factory(**kwargs)

    def names(self) -> list[str]:
        """Return the registered names in alphabetical order."""
        return sorted(self._factories)
