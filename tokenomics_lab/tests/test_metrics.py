"""Unit tests for Metrics_Collector aggregation edge cases.

These example-based tests exercise the aggregation corners that the design
calls out explicitly, building a real :class:`MetricsCollector` over a real
:class:`MeteringEngine` (no mocks for the unit under test):

* **Naive cache hit is always a miss (Requirement 7.2)**: a query recorded on
  the Naive_Pipeline records ``cache_hit=False``, and a pipeline whose queries
  are all misses reports a ``cache_hit_rate`` of ``0.0``.
* **Failed-query exclusion (Requirement 7.3)**: a failed query is retained for
  traceability but excluded from every aggregate, so a single failure cannot
  corrupt the token, cost, rate, precision, or latency aggregates.
* **Zero-correct case (Requirement 7.5)**: when a pipeline produces zero
  correct answers, ``cost_per_correct_answer`` is undefined (``None``).
* **Latency percentile ordering (Requirement 7.6)**: the deterministic
  nearest-rank percentiles satisfy ``p50 <= p95``.
* **Governance blocks in aggregates (Requirement 6.6)**: the governance-blocks
  count is surfaced in the aggregate, whether supplied explicitly or read from
  the governance source bound at construction.

They use only the standard-library ``unittest`` framework and run fully offline
and deterministically.
"""

import unittest

from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.core.metrics import (
    GovernanceBlockSource,
    MetricsCollector,
    percentile,
)
from tokenomics_lab.shared.errors import PipelineExecutionError
from tokenomics_lab.shared.models import (
    ACCURACY_CORRECT,
    ACCURACY_INCORRECT,
    GROUNDEDNESS_GROUNDED,
    GROUNDEDNESS_HALLUCINATED,
    TokenPriceConfig,
)


def _price_config(input_price=0.01, output_price=0.02, currency="USD"):
    """Build a TokenPriceConfig with simple, exact-arithmetic-friendly prices."""
    return TokenPriceConfig(
        currency=currency,
        input_price_per_token=input_price,
        output_price_per_token=output_price,
    )


class _FixedGovernanceSource:
    """A real GovernanceBlockSource exposing a fixed non-negative count (6.6)."""

    def __init__(self, blocks: int) -> None:
        self._blocks = blocks

    @property
    def governance_blocks(self) -> int:
        return self._blocks


class TestNaiveCacheHitAlwaysMiss(unittest.TestCase):
    """A Naive_Pipeline query always records a cache miss (Requirement 7.2)."""

    def test_recorded_naive_query_has_cache_miss(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine)

        metrics = collector.record_query(
            "naive",
            "q1",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=False,
            precision_at_k=1.0,
            latency_ms=12.0,
        )

        self.assertFalse(metrics.cache_hit)

    def test_all_miss_pipeline_reports_zero_cache_hit_rate(self):
        engine = MeteringEngine(_price_config())
        for q in ("q1", "q2", "q3"):
            engine.record_call("naive", q, input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine)
        for q in ("q1", "q2", "q3"):
            collector.record_query(
                "naive",
                q,
                accuracy=ACCURACY_CORRECT,
                groundedness=GROUNDEDNESS_GROUNDED,
                hallucination=False,
                cache_hit=False,
                precision_at_k=1.0,
                latency_ms=10.0,
            )

        aggregate = collector.aggregate("naive")

        self.assertEqual(aggregate.cache_hit_rate, 0.0)


class TestFailedQueryExclusion(unittest.TestCase):
    """Failed queries are retained but excluded from aggregates (Req 7.3)."""

    def _collector_with_one_completed_one_failed(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        # Completed query: 10 in / 5 out -> cost 0.2
        engine.record_call("naive", "ok", input_tokens=10, output_tokens=5)
        # Failed query also metered some tokens before failing.
        engine.record_call("naive", "boom", input_tokens=99, output_tokens=99)
        collector = MetricsCollector(engine)
        collector.record_query(
            "naive",
            "ok",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=False,
            precision_at_k=1.0,
            latency_ms=10.0,
        )
        collector.record_failed_query(
            "naive",
            "boom",
            PipelineExecutionError(message="kaboom", pipeline_id="naive"),
            latency_ms=5.0,
        )
        return collector

    def test_failed_query_is_retained_for_traceability(self):
        collector = self._collector_with_one_completed_one_failed()

        failed = collector.failed_query_records("naive")

        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].metrics.query_id, "boom")
        self.assertTrue(failed[0].metrics.failed)
        self.assertIsInstance(failed[0].error, PipelineExecutionError)

    def test_failed_query_excluded_from_token_and_cost_aggregates(self):
        collector = self._collector_with_one_completed_one_failed()

        aggregate = collector.aggregate("naive")

        # Only the completed query (10 in / 5 out / cost 0.2) is counted.
        self.assertEqual(aggregate.input_tokens, 10)
        self.assertEqual(aggregate.output_tokens, 5)
        self.assertAlmostEqual(aggregate.cost, 0.2)

    def test_failed_query_excluded_from_rate_aggregates(self):
        collector = self._collector_with_one_completed_one_failed()

        aggregate = collector.aggregate("naive")

        # The lone completed query is correct, grounded, and a cache miss, so
        # the failed (incorrect/hallucinated) query must not skew these rates.
        self.assertEqual(aggregate.hallucination_rate, 0.0)
        self.assertEqual(aggregate.cache_hit_rate, 0.0)
        self.assertAlmostEqual(aggregate.precision_at_k, 1.0)
        self.assertAlmostEqual(aggregate.cost_per_correct_answer, 0.2)

    def test_only_failed_queries_yields_neutral_aggregate(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "boom", input_tokens=7, output_tokens=3)
        collector = MetricsCollector(engine)
        collector.record_failed_query(
            "naive",
            "boom",
            PipelineExecutionError(message="kaboom", pipeline_id="naive"),
            latency_ms=5.0,
        )

        aggregate = collector.aggregate("naive")

        self.assertEqual(aggregate.input_tokens, 0)
        self.assertEqual(aggregate.output_tokens, 0)
        self.assertEqual(aggregate.cost, 0.0)
        self.assertIsNone(aggregate.cost_per_correct_answer)
        self.assertEqual(aggregate.p50_latency_ms, 0.0)
        self.assertEqual(aggregate.p95_latency_ms, 0.0)


class TestZeroCorrectCostPerCorrectAnswer(unittest.TestCase):
    """Zero correct answers -> cost per correct answer is undefined (Req 7.5)."""

    def test_zero_correct_answers_reports_none(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q2", input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine)
        for q in ("q1", "q2"):
            collector.record_query(
                "naive",
                q,
                accuracy=ACCURACY_INCORRECT,
                groundedness=GROUNDEDNESS_HALLUCINATED,
                hallucination=True,
                cache_hit=False,
                precision_at_k=0.0,
                latency_ms=10.0,
            )

        aggregate = collector.aggregate("naive")

        # Cost was incurred but no answer was correct: the ratio is undefined.
        self.assertGreater(aggregate.cost, 0.0)
        self.assertIsNone(aggregate.cost_per_correct_answer)

    def test_at_least_one_correct_answer_defines_ratio(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q2", input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine)
        collector.record_query(
            "naive",
            "q1",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=False,
            precision_at_k=1.0,
            latency_ms=10.0,
        )
        collector.record_query(
            "naive",
            "q2",
            accuracy=ACCURACY_INCORRECT,
            groundedness=GROUNDEDNESS_HALLUCINATED,
            hallucination=True,
            cache_hit=False,
            precision_at_k=0.0,
            latency_ms=10.0,
        )

        aggregate = collector.aggregate("naive")

        # Total cost = 0.2 + 0.2 = 0.4, with exactly one correct answer.
        self.assertIsNotNone(aggregate.cost_per_correct_answer)
        self.assertAlmostEqual(aggregate.cost_per_correct_answer, 0.4)

    def test_no_completed_queries_reports_none(self):
        engine = MeteringEngine(_price_config())
        collector = MetricsCollector(engine)

        aggregate = collector.aggregate("naive")

        self.assertIsNone(aggregate.cost_per_correct_answer)


class TestLatencyPercentileOrdering(unittest.TestCase):
    """p50 latency must not exceed p95 latency (Requirement 7.6)."""

    def test_p50_not_greater_than_p95_for_varied_latencies(self):
        engine = MeteringEngine(_price_config())
        latencies = [5.0, 50.0, 12.0, 8.0, 300.0, 1.0, 42.0]
        for i in range(len(latencies)):
            engine.record_call("naive", f"q{i}", input_tokens=1, output_tokens=1)
        collector = MetricsCollector(engine)
        for i, latency in enumerate(latencies):
            collector.record_query(
                "naive",
                f"q{i}",
                accuracy=ACCURACY_CORRECT,
                groundedness=GROUNDEDNESS_GROUNDED,
                hallucination=False,
                cache_hit=False,
                precision_at_k=1.0,
                latency_ms=latency,
            )

        aggregate = collector.aggregate("naive")

        self.assertLessEqual(aggregate.p50_latency_ms, aggregate.p95_latency_ms)

    def test_p50_equals_p95_for_uniform_latencies(self):
        engine = MeteringEngine(_price_config())
        for i in range(5):
            engine.record_call("naive", f"q{i}", input_tokens=1, output_tokens=1)
        collector = MetricsCollector(engine)
        for i in range(5):
            collector.record_query(
                "naive",
                f"q{i}",
                accuracy=ACCURACY_CORRECT,
                groundedness=GROUNDEDNESS_GROUNDED,
                hallucination=False,
                cache_hit=False,
                precision_at_k=1.0,
                latency_ms=20.0,
            )

        aggregate = collector.aggregate("naive")

        self.assertEqual(aggregate.p50_latency_ms, 20.0)
        self.assertEqual(aggregate.p95_latency_ms, 20.0)
        self.assertLessEqual(aggregate.p50_latency_ms, aggregate.p95_latency_ms)

    def test_percentile_ordering_holds_directly_on_helper(self):
        values = [5.0, 50.0, 12.0, 8.0, 300.0, 1.0, 42.0]

        self.assertLessEqual(percentile(values, 50.0), percentile(values, 95.0))


class TestGovernanceBlocksSurfaced(unittest.TestCase):
    """Governance blocks count is surfaced in aggregates (Requirement 6.6)."""

    def test_explicit_block_count_is_reported(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("opt", "q1", input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine)
        collector.record_query(
            "opt",
            "q1",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=True,
            precision_at_k=1.0,
            latency_ms=10.0,
        )

        aggregate = collector.aggregate("opt", governance_blocks=3)

        self.assertEqual(aggregate.governance_blocks, 3)

    def test_block_count_read_from_governance_source(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("opt", "q1", input_tokens=10, output_tokens=5)
        source = _FixedGovernanceSource(7)
        self.assertIsInstance(source, GovernanceBlockSource)
        collector = MetricsCollector(engine, governance={"opt": source})
        collector.record_query(
            "opt",
            "q1",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=True,
            precision_at_k=1.0,
            latency_ms=10.0,
        )

        aggregate = collector.aggregate("opt")

        self.assertEqual(aggregate.governance_blocks, 7)

    def test_pipeline_without_governance_source_reports_zero(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine)
        collector.record_query(
            "naive",
            "q1",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=False,
            precision_at_k=1.0,
            latency_ms=10.0,
        )

        aggregate = collector.aggregate("naive")

        self.assertEqual(aggregate.governance_blocks, 0)

    def test_explicit_count_overrides_governance_source(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("opt", "q1", input_tokens=10, output_tokens=5)
        collector = MetricsCollector(engine, governance={"opt": _FixedGovernanceSource(7)})
        collector.record_query(
            "opt",
            "q1",
            accuracy=ACCURACY_CORRECT,
            groundedness=GROUNDEDNESS_GROUNDED,
            hallucination=False,
            cache_hit=True,
            precision_at_k=1.0,
            latency_ms=10.0,
        )

        aggregate = collector.aggregate("opt", governance_blocks=2)

        self.assertEqual(aggregate.governance_blocks, 2)


if __name__ == "__main__":
    unittest.main()
