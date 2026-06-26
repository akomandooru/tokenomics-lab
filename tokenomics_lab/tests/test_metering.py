"""Unit tests for the Metering_Engine sums and error cases.

These example-based tests verify the token-and-cost metering semantics
described in the design and Requirement 4:

* Recording a successful model call retains non-negative input/output token
  counts and computes cost from the ``TokenPriceConfig`` in its currency
  (Requirements 4.1, 4.2).
* Each call attributes to exactly one pipeline id and one query id, so sums
  never bleed across pipelines or queries (Requirement 4.3).
* Per-query values equal the sum over that query's calls (Requirement 4.4) and
  per-pipeline aggregates equal the sum over the per-query values
  (Requirement 4.5).
* The missing-price path records the call with token counts retained and
  ``cost=None`` while returning ``Err(PricingConfigurationError)``
  (Requirement 4.6).
* The missing-token path records nothing and returns
  ``Err(TokenMeteringError)`` (Requirement 4.7).

They use only the standard-library ``unittest`` framework and run fully offline.
"""

import unittest

from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.shared.errors import (
    PricingConfigurationError,
    TokenMeteringError,
)
from tokenomics_lab.shared.models import LLMResponse, TokenPriceConfig
from tokenomics_lab.shared.results import Err, Ok


def _price_config(input_price=0.01, output_price=0.02, currency="USD"):
    """Build a TokenPriceConfig with simple, exact-arithmetic-friendly prices."""
    return TokenPriceConfig(
        currency=currency,
        input_price_per_token=input_price,
        output_price_per_token=output_price,
    )


class TestRecordCallAndCost(unittest.TestCase):
    """Recording a call retains token counts and computes cost (4.1, 4.2)."""

    def test_record_call_retains_non_negative_token_counts(self):
        engine = MeteringEngine(_price_config())

        record = engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)

        self.assertEqual(record.input_tokens, 10)
        self.assertEqual(record.output_tokens, 5)
        self.assertGreaterEqual(record.input_tokens, 0)
        self.assertGreaterEqual(record.output_tokens, 0)

    def test_record_call_computes_cost_from_price_config(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))

        record = engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)

        # 10 * 0.01 + 5 * 0.02 = 0.1 + 0.1 = 0.2
        self.assertAlmostEqual(record.cost, 0.2)

    def test_record_call_with_zero_tokens_costs_zero(self):
        engine = MeteringEngine(_price_config())

        record = engine.record_call("naive", "q1", input_tokens=0, output_tokens=0)

        self.assertEqual(record.cost, 0.0)

    def test_recorded_call_is_retained_in_snapshot(self):
        engine = MeteringEngine(_price_config())

        engine.record_call("naive", "q1", input_tokens=3, output_tokens=4)

        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.calls[0].pipeline_id, "naive")
        self.assertEqual(engine.calls[0].query_id, "q1")


class TestPerQuerySums(unittest.TestCase):
    """Per-query values equal the sum over that query's calls (4.4)."""

    def test_per_query_sums_multiple_calls(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q1", input_tokens=20, output_tokens=7)

        metrics = engine.per_query("naive", "q1")

        self.assertEqual(metrics.input_tokens, 30)
        self.assertEqual(metrics.output_tokens, 12)
        # (30 * 0.01) + (12 * 0.02) = 0.3 + 0.24 = 0.54
        self.assertAlmostEqual(metrics.cost, 0.54)
        self.assertEqual(metrics.query_id, "q1")

    def test_per_query_excludes_other_queries(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q2", input_tokens=99, output_tokens=99)

        metrics = engine.per_query("naive", "q1")

        self.assertEqual(metrics.input_tokens, 10)
        self.assertEqual(metrics.output_tokens, 5)

    def test_per_query_with_no_calls_is_zero(self):
        engine = MeteringEngine(_price_config())

        metrics = engine.per_query("naive", "absent")

        self.assertEqual(metrics.input_tokens, 0)
        self.assertEqual(metrics.output_tokens, 0)
        self.assertEqual(metrics.cost, 0.0)


class TestAggregateSums(unittest.TestCase):
    """Aggregates equal the sum over per-query values (4.5)."""

    def test_aggregate_sums_across_queries(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q2", input_tokens=20, output_tokens=10)

        aggregate = engine.aggregate("naive")

        self.assertEqual(aggregate.input_tokens, 30)
        self.assertEqual(aggregate.output_tokens, 15)
        # (30 * 0.01) + (15 * 0.02) = 0.3 + 0.3 = 0.6
        self.assertAlmostEqual(aggregate.cost, 0.6)
        self.assertEqual(aggregate.pipeline_id, "naive")

    def test_aggregate_equals_sum_of_per_query_values(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q1", input_tokens=4, output_tokens=2)
        engine.record_call("naive", "q2", input_tokens=20, output_tokens=10)

        q1 = engine.per_query("naive", "q1")
        q2 = engine.per_query("naive", "q2")
        aggregate = engine.aggregate("naive")

        self.assertEqual(aggregate.input_tokens, q1.input_tokens + q2.input_tokens)
        self.assertEqual(aggregate.output_tokens, q1.output_tokens + q2.output_tokens)
        self.assertAlmostEqual(aggregate.cost, q1.cost + q2.cost)

    def test_aggregate_with_no_calls_is_zero(self):
        engine = MeteringEngine(_price_config())

        aggregate = engine.aggregate("absent")

        self.assertEqual(aggregate.input_tokens, 0)
        self.assertEqual(aggregate.output_tokens, 0)
        self.assertEqual(aggregate.cost, 0.0)


class TestSinglePipelineQueryAttribution(unittest.TestCase):
    """Each call attributes to exactly one pipeline and one query (4.3)."""

    def test_calls_do_not_bleed_across_pipelines(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("optimized", "q1", input_tokens=3, output_tokens=2)

        naive = engine.per_query("naive", "q1")
        optimized = engine.per_query("optimized", "q1")

        self.assertEqual(naive.input_tokens, 10)
        self.assertEqual(naive.output_tokens, 5)
        self.assertEqual(optimized.input_tokens, 3)
        self.assertEqual(optimized.output_tokens, 2)

    def test_aggregate_isolates_each_pipeline(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "q1", input_tokens=10, output_tokens=5)
        engine.record_call("naive", "q2", input_tokens=10, output_tokens=5)
        engine.record_call("optimized", "q1", input_tokens=1, output_tokens=1)

        naive = engine.aggregate("naive")
        optimized = engine.aggregate("optimized")

        self.assertEqual(naive.input_tokens, 20)
        self.assertEqual(naive.output_tokens, 10)
        self.assertEqual(optimized.input_tokens, 1)
        self.assertEqual(optimized.output_tokens, 1)

    def test_same_query_id_under_different_pipelines_is_distinct(self):
        engine = MeteringEngine(_price_config())
        engine.record_call("naive", "shared", input_tokens=7, output_tokens=3)
        engine.record_call("optimized", "shared", input_tokens=2, output_tokens=8)

        self.assertEqual(engine.per_query("naive", "shared").input_tokens, 7)
        self.assertEqual(engine.per_query("optimized", "shared").output_tokens, 8)


class TestMeterCallSuccess(unittest.TestCase):
    """The error-aware happy path returns Ok with a computed cost (4.1, 4.2)."""

    def test_meter_call_success_returns_ok_with_cost(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))

        result = engine.meter_call("naive", "q1", input_tokens=10, output_tokens=5)

        self.assertIsInstance(result, Ok)
        record = result.unwrap()
        self.assertEqual(record.input_tokens, 10)
        self.assertEqual(record.output_tokens, 5)
        self.assertAlmostEqual(record.cost, 0.2)
        self.assertEqual(len(engine.calls), 1)

    def test_meter_call_with_named_model_uses_model_price(self):
        default = _price_config(input_price=0.01, output_price=0.02)
        premium = _price_config(input_price=1.0, output_price=2.0)
        engine = MeteringEngine(default, model_prices={"premium": premium})

        result = engine.meter_call(
            "naive", "q1", input_tokens=2, output_tokens=3, model_id="premium"
        )

        self.assertIsInstance(result, Ok)
        # 2 * 1.0 + 3 * 2.0 = 8.0
        self.assertAlmostEqual(result.unwrap().cost, 8.0)


class TestPricingError(unittest.TestCase):
    """Missing price retains token counts with cost=None (4.6)."""

    def test_missing_price_returns_pricing_error(self):
        engine = MeteringEngine(
            _price_config(), model_prices={"known": _price_config()}
        )

        result = engine.meter_call(
            "naive", "q1", input_tokens=10, output_tokens=5, model_id="unknown"
        )

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, PricingConfigurationError)
        self.assertEqual(result.error.model_id, "unknown")

    def test_missing_price_still_records_call_with_retained_tokens(self):
        engine = MeteringEngine(
            _price_config(), model_prices={"known": _price_config()}
        )

        engine.meter_call(
            "naive", "q1", input_tokens=10, output_tokens=5, model_id="unknown"
        )

        self.assertEqual(len(engine.calls), 1)
        recorded = engine.calls[0]
        self.assertEqual(recorded.input_tokens, 10)
        self.assertEqual(recorded.output_tokens, 5)
        self.assertIsNone(recorded.cost)

    def test_missing_price_token_counts_visible_in_per_query(self):
        engine = MeteringEngine(
            _price_config(), model_prices={"known": _price_config()}
        )

        engine.meter_call(
            "naive", "q1", input_tokens=10, output_tokens=5, model_id="unknown"
        )

        metrics = engine.per_query("naive", "q1")
        # Token counts are retained; un-priced cost contributes 0.0 to the sum.
        self.assertEqual(metrics.input_tokens, 10)
        self.assertEqual(metrics.output_tokens, 5)
        self.assertEqual(metrics.cost, 0.0)


class TestMissingTokenError(unittest.TestCase):
    """Missing token data records nothing and returns a metering error (4.7)."""

    def test_missing_input_token_returns_metering_error(self):
        engine = MeteringEngine(_price_config())

        result = engine.meter_call(
            "naive", "q1", input_tokens=None, output_tokens=5
        )

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, TokenMeteringError)
        self.assertEqual(result.error.pipeline_id, "naive")
        self.assertEqual(result.error.query_id, "q1")

    def test_missing_output_token_returns_metering_error(self):
        engine = MeteringEngine(_price_config())

        result = engine.meter_call(
            "naive", "q1", input_tokens=10, output_tokens=None
        )

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, TokenMeteringError)

    def test_missing_token_records_nothing(self):
        engine = MeteringEngine(_price_config())

        engine.meter_call("naive", "q1", input_tokens=None, output_tokens=None)

        self.assertEqual(len(engine.calls), 0)
        metrics = engine.per_query("naive", "q1")
        self.assertEqual(metrics.input_tokens, 0)
        self.assertEqual(metrics.output_tokens, 0)
        self.assertEqual(metrics.cost, 0.0)


class TestMeterResponse(unittest.TestCase):
    """Metering from an LLMResponse covers the success and None cases (4.7)."""

    def test_meter_response_success_records_call(self):
        engine = MeteringEngine(_price_config(input_price=0.01, output_price=0.02))
        response = LLMResponse(text="hello", input_tokens=10, output_tokens=5)

        result = engine.meter_response("naive", "q1", response)

        self.assertIsInstance(result, Ok)
        self.assertAlmostEqual(result.unwrap().cost, 0.2)
        self.assertEqual(len(engine.calls), 1)

    def test_meter_response_none_returns_metering_error_and_records_nothing(self):
        engine = MeteringEngine(_price_config())

        result = engine.meter_response("naive", "q1", None)

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, TokenMeteringError)
        self.assertEqual(result.error.pipeline_id, "naive")
        self.assertEqual(result.error.query_id, "q1")
        self.assertEqual(len(engine.calls), 0)


if __name__ == "__main__":
    unittest.main()
