"""Metrics_Collector: per-query and aggregate metrics computation.

The Metering_Engine owns token and cost values and reports them per query and
per pipeline. It cannot, however, see scoring outcomes (accuracy /
groundedness / hallucination), cache hits, retrieval precision, or measured
latency. This module supplies the metrics-collection layer that the
Metering_Engine's docstring anticipates: it overlays scoring, cache, precision,
latency, and governance data onto the metering-owned fields to assemble a
complete :class:`QueryMetrics` per query and a complete
:class:`AggregateMetrics` per pipeline.

Responsibilities (Requirement 7, plus 6.6 and 10.5):

* **Per query (7.1, 7.2)**: record input tokens, output tokens, and cost
  (sourced authoritatively from :meth:`MeteringEngine.per_query`) together with
  the accuracy, groundedness, and hallucination classifications, the cache-hit
  outcome (always a miss for the Naive_Pipeline, 7.2), retrieval precision at k,
  and the measured latency in milliseconds.
* **Failed queries (7.3)**: recorded with ``failed=True`` and an explicit,
  typed error indication, and excluded from every aggregate so a single failure
  cannot corrupt aggregate statistics.
* **Aggregates per pipeline (7.4, 7.5, 7.6, 6.6)**: cost per correct answer
  (``None`` / undefined when the pipeline produced zero correct answers),
  hallucination rate and cache-hit rate as fractions in ``[0, 1]``, mean
  retrieval precision at k, p50 and p95 latency in milliseconds, and the
  governance-blocks count from the Governance_Engine.

Determinism: every computation here is a pure function of the recorded inputs.
Latency is the only nondeterministic *measurement*, but the percentile
*function* applied to it is deterministic given its inputs (a nearest-rank
percentile; see :func:`percentile`). Latency is excluded from correctness
comparisons elsewhere; this module merely summarizes it.

Boundary notes:
    * Standard library only.
    * The collector keys on the generic ``pipeline_id`` / ``query_id`` pair and
      reuses the use-case-neutral :class:`QueryMetrics` / :class:`AggregateMetrics`
      report models; it introduces no use-case-specific vocabulary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from tokenomics_lab.shared.errors import PlatformError
from tokenomics_lab.shared.models import (
    ACCURACY_CORRECT,
    ACCURACY_INCORRECT,
    GROUNDEDNESS_HALLUCINATED,
    AggregateMetrics,
    QueryMetrics,
)
from tokenomics_lab.shared.scoring import ScoringResult
from tokenomics_lab.core.metering import MeteringEngine


# --- Deterministic percentile ---------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    """Return the nearest-rank percentile of ``values``.

    The nearest-rank method is chosen because it is fully deterministic and
    requires no interpolation: for ``n`` sorted values and a percentile ``pct``
    in ``[0, 100]``, the ordinal rank is ``ceil(pct / 100 * n)`` and the result
    is the value at that 1-based rank (clamped into range). This makes p50 and
    p95 stable and reproducible given identical latency inputs, even though the
    latency measurements themselves are nondeterministic.

    Args:
        values: The sample values (any order). Not mutated.
        pct: The percentile to compute, in the inclusive range ``[0, 100]``.

    Returns:
        The selected value, or ``0.0`` when ``values`` is empty.

    Raises:
        ValueError: If ``pct`` is outside ``[0, 100]``.
    """
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"pct must be in [0, 100], got {pct}")
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    # Nearest-rank: rank is the smallest integer >= pct/100 * n, at least 1.
    rank = max(1, math.ceil((pct / 100.0) * n))
    index = min(rank, n) - 1
    return float(ordered[index])


# --- Governance block source ----------------------------------------------


@runtime_checkable
class GovernanceBlockSource(Protocol):
    """Anything that exposes a non-negative governance-blocks count (6.6).

    The :class:`~tokenomics_lab.core.governance.GovernanceEngine` satisfies this
    protocol via its ``governance_blocks`` property. Accepting the protocol
    rather than the concrete engine keeps the collector decoupled from
    governance internals.
    """

    @property
    def governance_blocks(self) -> int:
        """Total Data_Records excluded by the active policy; non-negative."""
        ...


# --- Per-query record ------------------------------------------------------


@dataclass(frozen=True)
class QueryRecord:
    """A recorded query: its assembled metrics plus any failure indication.

    Attributes:
        metrics: The complete :class:`QueryMetrics` for the query.
        error: The typed error indication for a failed query (Requirement
            7.3), or ``None`` for a completed query.
    """

    metrics: QueryMetrics
    error: Optional[PlatformError] = None


# --- Metrics collector -----------------------------------------------------


class MetricsCollector:
    """Assembles full per-query metrics and computes pipeline aggregates.

    The collector is stateful: it accumulates one :class:`QueryRecord` per
    ``(pipeline_id, query_id)`` pair. Recording the same query id twice for a
    pipeline overwrites the earlier record (last write wins) while preserving
    first-seen ordering, so callers may refine a query's metrics without
    double-counting it in aggregates.

    Metering-owned fields (``input_tokens``, ``output_tokens``, ``cost``) are
    always sourced from :meth:`MeteringEngine.per_query`, so token and cost
    values stay authoritative and consistent with the Metering_Engine. The
    collector overlays the scoring, cache, precision, latency, and failure data
    it is given.
    """

    def __init__(
        self,
        metering: MeteringEngine,
        governance: Optional[Mapping[str, GovernanceBlockSource]] = None,
    ) -> None:
        """Create a collector bound to a Metering_Engine.

        Args:
            metering: The engine whose per-query token and cost sums are
                overlaid into each assembled :class:`QueryMetrics`.
            governance: Optional mapping of ``pipeline_id`` to a governance
                block source (typically the pipeline's
                :class:`~tokenomics_lab.core.governance.GovernanceEngine`). When
                present, :meth:`aggregate` reads the pipeline's
                ``governance_blocks`` from this mapping unless an explicit count
                is supplied. The Naive_Pipeline, which runs no governance, may
                simply be omitted (its block count is then ``0``).
        """
        self._metering = metering
        self._governance: Dict[str, GovernanceBlockSource] = (
            dict(governance) if governance is not None else {}
        )
        # pipeline_id -> (query_id -> QueryRecord), insertion-ordered.
        self._records: Dict[str, Dict[str, QueryRecord]] = {}

    # --- Recording ---------------------------------------------------------

    def record_query(
        self,
        pipeline_id: str,
        query_id: str,
        *,
        accuracy: str,
        groundedness: str,
        hallucination: bool,
        cache_hit: bool,
        precision_at_k: float,
        latency_ms: float,
    ) -> QueryMetrics:
        """Record a completed query and return its assembled metrics (7.1).

        Token and cost values are taken from :meth:`MeteringEngine.per_query`;
        the remaining fields are supplied by the caller. For the Naive_Pipeline
        the caller passes ``cache_hit=False`` to honor Requirement 7.2 (the
        Naive_Pipeline always records a cache miss).

        Args:
            pipeline_id: The pipeline the query ran on.
            query_id: The completed query.
            accuracy: ``ACCURACY_CORRECT`` or ``ACCURACY_INCORRECT``.
            groundedness: ``GROUNDEDNESS_GROUNDED`` or
                ``GROUNDEDNESS_HALLUCINATED``.
            hallucination: Whether the answer was hallucinated.
            cache_hit: Whether a cache hit occurred (always ``False`` for the
                Naive_Pipeline).
            precision_at_k: Fraction of relevant items among the k retrieved,
                in ``[0.0, 1.0]``.
            latency_ms: Measured query latency in milliseconds; non-negative.

        Returns:
            The complete :class:`QueryMetrics` recorded for the query.
        """
        metrics = self._assemble_metrics(
            pipeline_id=pipeline_id,
            query_id=query_id,
            accuracy=accuracy,
            groundedness=groundedness,
            hallucination=hallucination,
            cache_hit=cache_hit,
            precision_at_k=precision_at_k,
            latency_ms=latency_ms,
            failed=False,
        )
        self._store(pipeline_id, query_id, QueryRecord(metrics=metrics, error=None))
        return metrics

    def record_scored_query(
        self,
        pipeline_id: str,
        query_id: str,
        scoring: ScoringResult,
        *,
        cache_hit: bool,
        precision_at_k: float,
        latency_ms: float,
    ) -> QueryMetrics:
        """Record a completed query from a :class:`ScoringResult` (7.1).

        Convenience wrapper over :meth:`record_query` that unpacks the
        accuracy, groundedness, and hallucination classifications from a scorer
        result so callers do not have to destructure it by hand.

        Args:
            pipeline_id: The pipeline the query ran on.
            query_id: The completed query.
            scoring: The scorer's classification of the produced answer.
            cache_hit: Whether a cache hit occurred (always ``False`` for the
                Naive_Pipeline).
            precision_at_k: Fraction of relevant items among the k retrieved.
            latency_ms: Measured query latency in milliseconds; non-negative.

        Returns:
            The complete :class:`QueryMetrics` recorded for the query.
        """
        return self.record_query(
            pipeline_id,
            query_id,
            accuracy=scoring.accuracy,
            groundedness=scoring.groundedness,
            hallucination=scoring.hallucination,
            cache_hit=cache_hit,
            precision_at_k=precision_at_k,
            latency_ms=latency_ms,
        )

    def record_failed_query(
        self,
        pipeline_id: str,
        query_id: str,
        error: PlatformError,
        *,
        latency_ms: float = 0.0,
    ) -> QueryMetrics:
        """Record a failed query with its error indication (7.3).

        A failed query is retained for traceability but excluded from every
        aggregate. Following the empty/missing-answer convention (Requirement
        8.5), it is classified as both incorrect and hallucinated; its cache
        hit is a miss and its precision at k is ``0.0``. Any token and cost
        values metered before the failure are preserved (counts are never
        discarded), sourced from :meth:`MeteringEngine.per_query`.

        Args:
            pipeline_id: The pipeline the query ran on.
            query_id: The failed query.
            error: The typed error indication identifying the failure.
            latency_ms: Latency measured before failure, if any; non-negative.
                Defaults to ``0.0``.

        Returns:
            The :class:`QueryMetrics` recorded for the failed query, with
            ``failed=True``.
        """
        metrics = self._assemble_metrics(
            pipeline_id=pipeline_id,
            query_id=query_id,
            accuracy=ACCURACY_INCORRECT,
            groundedness=GROUNDEDNESS_HALLUCINATED,
            hallucination=True,
            cache_hit=False,
            precision_at_k=0.0,
            latency_ms=latency_ms,
            failed=True,
        )
        self._store(pipeline_id, query_id, QueryRecord(metrics=metrics, error=error))
        return metrics

    def _assemble_metrics(
        self,
        *,
        pipeline_id: str,
        query_id: str,
        accuracy: str,
        groundedness: str,
        hallucination: bool,
        cache_hit: bool,
        precision_at_k: float,
        latency_ms: float,
        failed: bool,
    ) -> QueryMetrics:
        """Overlay caller-supplied fields onto metering-owned token/cost sums."""
        metered = self._metering.per_query(pipeline_id, query_id)
        return QueryMetrics(
            query_id=query_id,
            input_tokens=metered.input_tokens,
            output_tokens=metered.output_tokens,
            cost=metered.cost,
            accuracy=accuracy,
            groundedness=groundedness,
            hallucination=hallucination,
            cache_hit=cache_hit,
            precision_at_k=precision_at_k,
            latency_ms=latency_ms,
            failed=failed,
        )

    def _store(self, pipeline_id: str, query_id: str, record: QueryRecord) -> None:
        """Store (or overwrite) a query record, preserving first-seen order."""
        self._records.setdefault(pipeline_id, {})[query_id] = record

    # --- Read-only access --------------------------------------------------

    def query_records(self, pipeline_id: str) -> Tuple[QueryRecord, ...]:
        """Return every recorded :class:`QueryRecord` for a pipeline, in order."""
        return tuple(self._records.get(pipeline_id, {}).values())

    def query_metrics(self, pipeline_id: str) -> Tuple[QueryMetrics, ...]:
        """Return every recorded query's metrics for a pipeline, in order.

        Includes both completed and failed queries. Use
        :meth:`completed_query_metrics` for the aggregate-eligible subset.
        """
        return tuple(r.metrics for r in self._records.get(pipeline_id, {}).values())

    def completed_query_metrics(self, pipeline_id: str) -> Tuple[QueryMetrics, ...]:
        """Return only the non-failed query metrics for a pipeline (7.3)."""
        return tuple(
            r.metrics
            for r in self._records.get(pipeline_id, {}).values()
            if not r.metrics.failed
        )

    def failed_query_records(self, pipeline_id: str) -> Tuple[QueryRecord, ...]:
        """Return only the failed query records for a pipeline (7.3)."""
        return tuple(
            r for r in self._records.get(pipeline_id, {}).values() if r.metrics.failed
        )

    # --- Aggregate reporting ----------------------------------------------

    def aggregate(
        self, pipeline_id: str, governance_blocks: Optional[int] = None
    ) -> AggregateMetrics:
        """Compute aggregate metrics for a pipeline across completed queries.

        Failed queries are excluded entirely (Requirement 7.3). Token and cost
        totals are sums over completed queries; the rate and precision figures
        are means over completed queries; latency percentiles use the
        deterministic nearest-rank :func:`percentile`. Cost per correct answer
        is the total cost divided by the number of correct answers, or ``None``
        (undefined) when the pipeline produced zero correct answers
        (Requirement 7.5).

        With no completed queries the aggregate is well-defined and neutral:
        zero tokens and cost, zero rates and precision, zero latency
        percentiles, and an undefined (``None``) cost per correct answer.

        Args:
            pipeline_id: The pipeline to aggregate.
            governance_blocks: Explicit governance-blocks count to report
                (Requirement 6.6). When ``None``, the count is read from the
                governance source supplied at construction for this pipeline,
                defaulting to ``0`` when none was supplied.

        Returns:
            The :class:`AggregateMetrics` for the pipeline.
        """
        completed = self.completed_query_metrics(pipeline_id)
        n = len(completed)

        input_tokens = sum(m.input_tokens for m in completed)
        output_tokens = sum(m.output_tokens for m in completed)
        cost = sum(m.cost for m in completed)

        correct = sum(1 for m in completed if m.accuracy == ACCURACY_CORRECT)
        cost_per_correct_answer: Optional[float] = (
            cost / correct if correct > 0 else None
        )

        if n > 0:
            hallucination_rate = sum(1 for m in completed if m.hallucination) / n
            cache_hit_rate = sum(1 for m in completed if m.cache_hit) / n
            precision_at_k = sum(m.precision_at_k for m in completed) / n
        else:
            hallucination_rate = 0.0
            cache_hit_rate = 0.0
            precision_at_k = 0.0

        latencies = [m.latency_ms for m in completed]
        p50_latency_ms = percentile(latencies, 50.0)
        p95_latency_ms = percentile(latencies, 95.0)

        blocks = self._resolve_governance_blocks(pipeline_id, governance_blocks)

        return AggregateMetrics(
            pipeline_id=pipeline_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            cost_per_correct_answer=cost_per_correct_answer,
            hallucination_rate=hallucination_rate,
            cache_hit_rate=cache_hit_rate,
            precision_at_k=precision_at_k,
            p50_latency_ms=p50_latency_ms,
            p95_latency_ms=p95_latency_ms,
            governance_blocks=blocks,
        )

    def _resolve_governance_blocks(
        self, pipeline_id: str, override: Optional[int]
    ) -> int:
        """Resolve the governance-blocks count for a pipeline (6.6)."""
        if override is not None:
            return override
        source = self._governance.get(pipeline_id)
        if source is not None:
            return source.governance_blocks
        return 0


__all__ = [
    "percentile",
    "GovernanceBlockSource",
    "QueryRecord",
    "MetricsCollector",
]
