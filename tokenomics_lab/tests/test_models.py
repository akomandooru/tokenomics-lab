"""Unit tests for the core data models, result, and error types.

These tests verify construction, immutability (frozen), value equality, and
the non-negativity / shape invariants enforced at construction time. They use
only the standard-library ``unittest`` framework and run fully offline.

Requirements exercised: 2.1 (use-case-neutral models), 9.1 (standard library
only).
"""

import dataclasses
import unittest

from tokenomics_lab.shared import (
    AggregateMetrics,
    CallRecord,
    Chunk,
    ConfigurationError,
    DataRecord,
    Embedding,
    Err,
    GoldenDataset,
    GoldenItem,
    LLMResponse,
    Ok,
    PluginValidationError,
    QueryMetrics,
    TokenPriceConfig,
)


def _golden_items(n):
    return [GoldenItem(f"q{i}", f"question {i}", f"answer {i}") for i in range(n)]


class TestCoreRecords(unittest.TestCase):
    def test_data_record_defaults_and_fields(self):
        rec = DataRecord(id="r1", content="hello", source_id="s1")
        self.assertIsNone(rec.access_tag)
        self.assertEqual(rec.freshness, 0.0)
        self.assertEqual(rec.metadata, {})

    def test_data_record_is_frozen(self):
        rec = DataRecord(id="r1", content="hello", source_id="s1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec.content = "changed"  # type: ignore[misc]

    def test_records_have_value_equality(self):
        a = DataRecord(id="r1", content="c", source_id="s1")
        b = DataRecord(id="r1", content="c", source_id="s1")
        self.assertEqual(a, b)

    def test_chunk_rejects_negative_token_length(self):
        with self.assertRaises(ValueError):
            Chunk(record_id="r1", text="t", token_length=-1)

    def test_embedding_holds_vector_tuple(self):
        emb = Embedding(vector=(0.0, 1.0, -1.0))
        self.assertEqual(emb.vector, (0.0, 1.0, -1.0))


class TestMeteringModels(unittest.TestCase):
    def test_call_record_allows_unpriced_cost(self):
        call = CallRecord("naive", "q1", input_tokens=10, output_tokens=5)
        self.assertIsNone(call.cost)

    def test_call_record_rejects_negative_tokens(self):
        with self.assertRaises(ValueError):
            CallRecord("naive", "q1", input_tokens=-1, output_tokens=0)
        with self.assertRaises(ValueError):
            CallRecord("naive", "q1", input_tokens=0, output_tokens=-1)

    def test_call_record_rejects_negative_cost(self):
        with self.assertRaises(ValueError):
            CallRecord("naive", "q1", input_tokens=1, output_tokens=1, cost=-0.5)

    def test_token_price_config_rejects_negative_prices(self):
        with self.assertRaises(ValueError):
            TokenPriceConfig("USD", input_price_per_token=-1.0, output_price_per_token=0.0)
        with self.assertRaises(ValueError):
            TokenPriceConfig("USD", input_price_per_token=0.0, output_price_per_token=-1.0)


class TestGoldenDataset(unittest.TestCase):
    def test_requires_at_least_five_items(self):
        with self.assertRaises(ValueError):
            GoldenDataset(items=_golden_items(4), corpus=[])

    def test_accepts_five_items(self):
        ds = GoldenDataset(items=_golden_items(5), corpus=[])
        self.assertEqual(len(ds.items), 5)


class TestMetricsModels(unittest.TestCase):
    def _valid_query_metrics(self, **overrides):
        base = dict(
            query_id="q1",
            input_tokens=10,
            output_tokens=5,
            cost=1.0,
            accuracy="correct",
            groundedness="grounded",
            hallucination=False,
            cache_hit=False,
            precision_at_k=0.5,
            latency_ms=12.0,
        )
        base.update(overrides)
        return QueryMetrics(**base)

    def test_query_metrics_valid(self):
        qm = self._valid_query_metrics()
        self.assertFalse(qm.failed)

    def test_query_metrics_precision_range(self):
        with self.assertRaises(ValueError):
            self._valid_query_metrics(precision_at_k=1.5)

    def test_query_metrics_negative_latency(self):
        with self.assertRaises(ValueError):
            self._valid_query_metrics(latency_ms=-1.0)

    def test_aggregate_metrics_allows_undefined_cost_per_correct(self):
        agg = AggregateMetrics(
            pipeline_id="naive",
            input_tokens=100,
            output_tokens=50,
            cost=10.0,
            cost_per_correct_answer=None,
            hallucination_rate=0.2,
            cache_hit_rate=0.0,
            precision_at_k=0.4,
            p50_latency_ms=10.0,
            p95_latency_ms=20.0,
            governance_blocks=0,
        )
        self.assertIsNone(agg.cost_per_correct_answer)

    def test_aggregate_metrics_rate_range(self):
        with self.assertRaises(ValueError):
            AggregateMetrics(
                pipeline_id="naive",
                input_tokens=0,
                output_tokens=0,
                cost=0.0,
                cost_per_correct_answer=None,
                hallucination_rate=1.2,
                cache_hit_rate=0.0,
                precision_at_k=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                governance_blocks=0,
            )

    def test_aggregate_metrics_negative_governance_blocks(self):
        with self.assertRaises(ValueError):
            AggregateMetrics(
                pipeline_id="naive",
                input_tokens=0,
                output_tokens=0,
                cost=0.0,
                cost_per_correct_answer=None,
                hallucination_rate=0.0,
                cache_hit_rate=0.0,
                precision_at_k=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                governance_blocks=-1,
            )


class TestLLMResponse(unittest.TestCase):
    def test_valid_response(self):
        resp = LLMResponse(text="hi", input_tokens=3, output_tokens=1)
        self.assertEqual(resp.text, "hi")

    def test_rejects_negative_tokens(self):
        with self.assertRaises(ValueError):
            LLMResponse(text="hi", input_tokens=-1, output_tokens=0)
        with self.assertRaises(ValueError):
            LLMResponse(text="hi", input_tokens=0, output_tokens=-1)


class TestResultAndErrors(unittest.TestCase):
    def test_ok_unwraps_value(self):
        result = Ok(42)
        self.assertTrue(result.is_ok)
        self.assertFalse(result.is_err)
        self.assertEqual(result.unwrap(), 42)

    def test_err_carries_typed_error(self):
        err = Err(ConfigurationError("mismatch", naive_client="Mock", optimized_client="Bedrock"))
        self.assertTrue(err.is_err)
        self.assertFalse(err.is_ok)
        self.assertEqual(err.error.naive_client, "Mock")
        with self.assertRaises(ValueError):
            err.unwrap()

    def test_plugin_validation_error_lists_missing_operations(self):
        err = PluginValidationError("missing ops", missing_operations=("run", "evaluate"))
        self.assertEqual(err.missing_operations, ("run", "evaluate"))


if __name__ == "__main__":
    unittest.main()
