"""A minimal, standard-library-only Result type.

The platform models failures as explicit, typed results rather than relying on
exceptions for control flow. ``Result`` is a small tagged union with two
variants, ``Ok`` (success carrying a value) and ``Err`` (failure carrying a
:class:`~tokenomics_lab.shared.errors.PlatformError`). This keeps error
handling explicit and inspectable at every boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar, Union

from tokenomics_lab.shared.errors import PlatformError

T = TypeVar("T")
E = TypeVar("E", bound=PlatformError)


@dataclass(frozen=True)
class Ok(Generic[T]):
    """A successful result carrying a value."""

    value: T

    @property
    def is_ok(self) -> bool:
        return True

    @property
    def is_err(self) -> bool:
        return False

    def unwrap(self) -> T:
        """Return the contained value."""
        return self.value


@dataclass(frozen=True)
class Err(Generic[E]):
    """A failed result carrying an explicit, typed error."""

    error: E

    @property
    def is_ok(self) -> bool:
        return False

    @property
    def is_err(self) -> bool:
        return True

    def unwrap(self) -> "T":  # pragma: no cover - defensive guard
        """Raise, because there is no value to unwrap.

        Callers should inspect :attr:`is_ok` / :attr:`is_err` before
        unwrapping. This exists so a mistaken ``unwrap`` fails loudly rather
        than silently.
        """
        raise ValueError(f"Called unwrap on an Err result: {self.error!r}")


# A Result is either a success (Ok) or an explicit typed failure (Err).
Result = Union[Ok[T], Err[E]]


__all__ = ["Result", "Ok", "Err"]
