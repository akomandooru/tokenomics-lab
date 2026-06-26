"""Deterministic Reranker (Optimized_Pipeline only).

Implements the shared ``Reranker`` service from the design's "Shared Services"
section: it reorders retrieved candidates by descending relevance score and
caps the number of context items sent per model call at a configured maximum
that must not exceed 10 (Requirements 10.1, 10.2, 10.3 context).

Two boundaries make the demo's thesis credible:

* **Determinism** — reranking sorts by descending score with the candidate
  identifier as a stable tie-breaker, so identical inputs always produce
  identical orderings with no wall-clock-dependent logic.
* **Hard cap** — the configured ``max_context_items`` is rejected when it
  exceeds 10. This enforces the bounded-token-growth guarantee for agentic
  workloads (Requirement 10.1): the Optimized_Pipeline can never send more than
  10 context items per model call.

Only the Optimized_Pipeline uses this service. This module depends only on the
Python standard library.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

# The hard upper bound on context items per model call. The configured maximum
# must not exceed this value (Requirement 10.1).
MAX_CONTEXT_ITEMS_LIMIT = 10

# Default cap used when no maximum is configured. Chosen at the hard limit so
# the default never silently drops relevant candidates while still honoring the
# bound.
DEFAULT_MAX_CONTEXT_ITEMS = 10


class Reranker:
    """Reorders candidates by relevance and caps the result to a maximum.

    The reranker takes scored candidates -- ``(identifier, score)`` pairs, the
    natural output of :class:`~tokenomics_lab.shared.vector_store.VectorStore`
    search -- reorders them by descending score, and truncates to the
    configured ``max_context_items``. The configured maximum must not exceed
    :data:`MAX_CONTEXT_ITEMS_LIMIT` (10); a larger value is rejected with a
    ``ValueError`` so the bound is enforced at configuration time rather than
    silently clamped.
    """

    def __init__(self, max_context_items: int = DEFAULT_MAX_CONTEXT_ITEMS) -> None:
        """Initialize the reranker with a configured context-item cap.

        Args:
            max_context_items: The maximum number of context items to emit per
                model call. Must be a positive integer not exceeding
                :data:`MAX_CONTEXT_ITEMS_LIMIT` (10).

        Raises:
            ValueError: If ``max_context_items`` is not positive or exceeds the
                hard limit of 10 (Requirement 10.1).
        """
        if max_context_items <= 0:
            raise ValueError(
                f"max_context_items must be positive, got {max_context_items}"
            )
        if max_context_items > MAX_CONTEXT_ITEMS_LIMIT:
            raise ValueError(
                f"max_context_items must not exceed {MAX_CONTEXT_ITEMS_LIMIT}, "
                f"got {max_context_items}"
            )
        self._max_context_items = max_context_items

    @property
    def max_context_items(self) -> int:
        """The configured maximum number of context items per model call."""
        return self._max_context_items

    def rerank(
        self, candidates: Iterable[Tuple[str, float]]
    ) -> List[Tuple[str, float]]:
        """Reorder candidates by relevance and cap to ``max_context_items``.

        Candidates are sorted by descending score with the identifier as an
        ascending, deterministic tie-breaker, then truncated to the configured
        maximum. The result therefore contains at most ``max_context_items``
        entries, never more than 10 (Requirement 10.1).

        Args:
            candidates: An iterable of ``(identifier, score)`` pairs, typically
                the output of a vector-store search.

        Returns:
            The reordered ``(identifier, score)`` pairs, truncated to the
            configured cap. The ordering is deterministic for identical inputs.
        """
        ordered = sorted(candidates, key=lambda pair: (-pair[1], pair[0]))
        return ordered[: self._max_context_items]


__all__ = [
    "Reranker",
    "MAX_CONTEXT_ITEMS_LIMIT",
    "DEFAULT_MAX_CONTEXT_ITEMS",
]
