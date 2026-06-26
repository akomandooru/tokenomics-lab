"""Deterministic in-memory Cache (Optimized_Pipeline only).

Implements the shared ``Cache`` service from the design's "Shared Services"
section: it returns previously computed values (embeddings or answers) for
repeated inputs and records a hit, and records a miss while computing the value
on a novel input (Requirements 10.2, 10.3).

The cache is intentionally generic so the same implementation backs both
embedding caching and answer caching in the Optimized_Pipeline. Keys are
arbitrary hashable values supplied by the caller; values are whatever the
caller computes. Behavior is fully deterministic for a given sequence of
inputs: identical key sequences yield identical hit/miss counts and identical
returned values, with no wall-clock-dependent logic.

Only the Optimized_Pipeline uses this service. The Naive_Pipeline uses no cache
and always records a cache miss (see Requirement 7.2). This module depends only
on the Python standard library.
"""

from __future__ import annotations

from typing import Callable, Dict, Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class Cache(Generic[K, V]):
    """A deterministic in-memory cache keyed by input.

    The cache stores computed values keyed by a hashable input and records
    cumulative hit and miss counts. The central operation is
    :meth:`get_or_compute`, which returns a stored value (recording a hit) when
    the key is present, or computes, stores, and returns a new value (recording
    a miss) when the key is novel.

    Attributes are tracked as cumulative counters so callers can report the
    cache hit rate over a workload (Requirement 7.4).
    """

    def __init__(self) -> None:
        self._store: Dict[K, V] = {}
        self._hits: int = 0
        self._misses: int = 0

    @property
    def hits(self) -> int:
        """Cumulative number of cache hits recorded."""
        return self._hits

    @property
    def misses(self) -> int:
        """Cumulative number of cache misses recorded."""
        return self._misses

    def get_or_compute(self, key: K, compute_fn: Callable[[], V]) -> V:
        """Return the cached value for ``key`` or compute and store it.

        If ``key`` is already present, the stored value is returned and a hit
        is recorded; ``compute_fn`` is not invoked (Requirement 10.2). If
        ``key`` is novel, a miss is recorded, ``compute_fn`` is invoked once,
        and its result is stored and returned (Requirement 10.3).

        Args:
            key: The hashable input identifying the computation.
            compute_fn: A zero-argument callable that produces the value when
                the key is not already cached. Invoked at most once, and only
                on a miss.

        Returns:
            The cached or newly computed value for ``key``.
        """
        if key in self._store:
            self._hits += 1
            return self._store[key]
        self._misses += 1
        value = compute_fn()
        self._store[key] = value
        return value

    def __contains__(self, key: K) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def reset(self) -> None:
        """Clear stored values and reset the hit and miss counters."""
        self._store.clear()
        self._hits = 0
        self._misses = 0


__all__ = ["Cache"]
