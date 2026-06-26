"""Unit tests for the AgenticPlugin Naive vs. Optimized paths.

These example-based tests verify the use-case-layer behavior of the second
reference plugin (a bounded multi-step agentic workload) through the generic
``prepare -> run -> evaluate`` contract. They run fully offline with the
deterministic :class:`MockLLM` and standard-library ``unittest`` only, against
the real Reranker, Cache, MeteringEngine, and Scorer (no mocks/fakes for the
units under test).

Traceability:

* Context items per model call are bounded by the Reranker to a configured
  maximum never exceeding 10 on the Optimized path (Requirement 10.1). The
  Naive path applies no cap.
* The Cache records a hit and returns the previously computed result without a
  new model call when an identical input recurs, and records a miss while
  computing on a novel input (Requirements 10.2, 10.3 context).
* Each step's token count is attributed to the originating query and the
  originating step: the plugin's per-step ledger keys tokens by ``query_id``
  and ``step_index``, and the shared MeteringEngine's per-query sums equal the
  sum of the metered steps' token counts for that query (Requirement 10.5).

Determinism: identical inputs yield identical per-step ledgers across repeated
runs (project determinism invariant).
"""

import unittest

from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.llm.mock_llm import MockLLM
from tokenomics_lab.plugins.agentic import (
    DEFAULT_MAX_STEPS,
    AgenticConfig,
    AgenticPlugin,
    AgenticStepRecord,
)
from tokenomics_lab.plugins.interface import EvaluationResult, PluginContext
from tokenomics_lab.shared import Cache, Reranker
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import GoldenDataset, TokenPriceConfig
from tokenomics_lab.shared.scoring import Scorer


def _distinct_items_dataset() -> GoldenDataset:
    """Golden dataset with duplicate-question repeats removed.

    The default dataset includes repeated questions (to exercise the RAG answer
    cache). The agentic cache tests assume each query's prompt is novel within a
    run, so they use this distinct-question view.
    """
    dataset = build_golden_dataset()
    seen = set()
    items = []
    for item in dataset.items:
        if item.question in seen:
            continue
        seen.add(item.question)
        items.append(item)
    return GoldenDataset(items=items, corpus=dataset.corpus)


def _price_config() -> TokenPriceConfig:
    """A simple, fully-defined price config so metering never errors."""
    return TokenPriceConfig(
        currency="USD",
        input_price_per_token=0.001,
        output_price_per_token=0.002,
    )


class _Bundle:
    """A built plugin together with the shared services it was wired with.

    Exposes the MeteringEngine and Cache so a test can assert against the real
    bookkeeping the plugin drives (per-query token sums, cache hit/miss counts)
    rather than re-deriving them.
    """

    def __init__(self, plugin, metering, cache, dataset, pipeline_id):
        self.plugin = plugin
        self.metering = metering
        self.cache = cache
        self.dataset = dataset
        self.pipeline_id = pipeline_id

    def run_cycle(self):
        """Run prepare -> run -> evaluate, threading the context.

        Returns ``(evaluation_result, ran_context)`` so callers can read both
        the evaluation values and re-run ``run`` on the prepared context.
        """
        ctx = PluginContext(pipeline_id=self.pipeline_id)
        prepared = self.plugin.prepare(ctx)
        ran = self.plugin.run(prepared)
        result = self.plugin.evaluate(ran)
        return result, prepared


def _build_optimized(pipeline_id, *, max_steps=DEFAULT_MAX_STEPS, max_context_items=10):
    """Construct an Optimized AgenticPlugin with real Reranker and Cache."""
    dataset = _distinct_items_dataset()
    metering = MeteringEngine(_price_config())
    cache = Cache()
    plugin = AgenticPlugin(
        llm_client=MockLLM(),
        metering=metering,
        dataset=dataset,
        scorer=Scorer(dataset),
        config=AgenticConfig(
            pipeline_id=pipeline_id, optimized=True, max_steps=max_steps
        ),
        reranker=Reranker(max_context_items=max_context_items),
        cache=cache,
    )
    return _Bundle(plugin, metering, cache, dataset, pipeline_id)


def _build_naive(pipeline_id, *, max_steps=DEFAULT_MAX_STEPS):
    """Construct a Naive AgenticPlugin (no Reranker, no Cache)."""
    dataset = _distinct_items_dataset()
    metering = MeteringEngine(_price_config())
    plugin = AgenticPlugin(
        llm_client=MockLLM(),
        metering=metering,
        dataset=dataset,
        scorer=Scorer(dataset),
        config=AgenticConfig(
            pipeline_id=pipeline_id, optimized=False, max_steps=max_steps
        ),
    )
    return _Bundle(plugin, metering, None, dataset, pipeline_id)


class TestContextItemsBounded(unittest.TestCase):
    """Context items per model call are Reranker-bounded to <= 10 (Req 10.1)."""

    def test_default_optimized_cap_never_exceeds_ten(self):
        bundle = _build_optimized("opt-default")
        result, _ = bundle.run_cycle()

        steps = result.values["steps"]
        self.assertTrue(steps)
        for step in steps:
            self.assertLessEqual(
                step.context_item_count,
                10,
                msg=(
                    f"query {step.query_id} step {step.step_index} sent "
                    f"{step.context_item_count} context items (> 10)"
                ),
            )

    def test_configured_cap_truncates_context_items(self):
        # The corpus holds 6 records; a cap of 3 must bind every step to 3.
        bundle = _build_optimized("opt-cap3", max_context_items=3)
        result, _ = bundle.run_cycle()

        per_query = result.values["per_query"]
        self.assertTrue(per_query)
        for qid, pq in per_query.items():
            self.assertEqual(
                pq["max_context_items"],
                3,
                msg=f"query {qid} did not honor the context-item cap of 3",
            )
        for step in result.values["steps"]:
            self.assertLessEqual(step.context_item_count, 3)

    def test_naive_path_is_uncapped(self):
        # The Naive path applies no rerank cap, so every corpus record is sent.
        bundle = _build_naive("naive-uncapped")
        result, _ = bundle.run_cycle()

        corpus_size = len(bundle.dataset.corpus)
        for step in result.values["steps"]:
            self.assertEqual(step.context_item_count, corpus_size)
        # The whole corpus exceeds the optimized-only cap of nothing here, but
        # is still the realistic uncapped baseline.
        self.assertGreater(corpus_size, 0)


class TestCacheHitMissRecording(unittest.TestCase):
    """Cache records misses on novel inputs and hits on repeats (Req 10.2)."""

    def test_single_run_records_only_misses(self):
        # Within one run every assembled prompt is novel (the carried history
        # changes each step and each query differs), so the optimized run is
        # all misses and every step issues a metered model call.
        bundle = _build_optimized("opt-misses")
        result, _ = bundle.run_cycle()

        total_steps = result.values["total_steps"]
        self.assertEqual(result.values["cache_misses"], total_steps)
        self.assertEqual(result.values["cache_hits"], 0)
        for step in result.values["steps"]:
            self.assertFalse(step.cache_hit)
            self.assertTrue(step.metered)

    def test_repeated_run_is_served_from_cache_without_new_calls(self):
        # Re-running the identical workload against the same Cache must serve
        # every step from the cache: hits accrue, no new model calls are
        # metered, and each step is marked as a non-metered cache hit (Req 10.2).
        bundle = _build_optimized("opt-hits")
        ctx = PluginContext(pipeline_id=bundle.pipeline_id)
        prepared = bundle.plugin.prepare(ctx)

        ran_first = bundle.plugin.run(prepared)
        first = bundle.plugin.evaluate(ran_first)
        total_steps = first.values["total_steps"]
        calls_after_first = len(bundle.metering.calls)

        self.assertEqual(bundle.cache.misses, total_steps)
        self.assertEqual(bundle.cache.hits, 0)
        self.assertEqual(calls_after_first, total_steps)

        # Second identical pass over the same prepared context and cache.
        ran_second = bundle.plugin.run(prepared)
        second = bundle.plugin.evaluate(ran_second)

        # Every step on the second pass is a cache hit; misses are unchanged.
        self.assertEqual(bundle.cache.hits, total_steps)
        self.assertEqual(bundle.cache.misses, total_steps)
        # No new model calls were metered because nothing recomputed.
        self.assertEqual(len(bundle.metering.calls), calls_after_first)
        for step in second.values["steps"]:
            self.assertTrue(step.cache_hit)
            self.assertFalse(step.metered)

    def test_naive_path_records_no_cache_state(self):
        # The Naive path has no Cache, so evaluate exposes no cache counters and
        # no step is ever a hit.
        bundle = _build_naive("naive-nocache")
        result, _ = bundle.run_cycle()

        self.assertNotIn("cache_hits", result.values)
        self.assertNotIn("cache_misses", result.values)
        for step in result.values["steps"]:
            self.assertFalse(step.cache_hit)
            self.assertTrue(step.metered)


class TestPerStepTokenAttribution(unittest.TestCase):
    """Each step's tokens are attributed to its query and step (Req 10.5)."""

    def test_every_query_has_one_record_per_step_in_order(self):
        bundle = _build_optimized("attr-steps", max_steps=3)
        result, _ = bundle.run_cycle()

        expected_ids = {item.question_id for item in bundle.dataset.items}
        by_query = {}
        for step in result.values["steps"]:
            self.assertIsInstance(step, AgenticStepRecord)
            by_query.setdefault(step.query_id, []).append(step)

        self.assertEqual(set(by_query.keys()), expected_ids)
        for qid, steps in by_query.items():
            # One record per step, indexed 0..max_steps-1 in order.
            self.assertEqual(len(steps), 3, msg=f"query {qid} step count")
            self.assertEqual([s.step_index for s in steps], [0, 1, 2])
            for s in steps:
                self.assertEqual(s.query_id, qid)

    def test_engine_per_query_sums_match_metered_step_tokens(self):
        # The plugin-side ledger and the engine attribution must agree: the
        # engine's per-query token sums equal the sum of the metered steps'
        # token counts for that query (Req 10.5 / 4.3).
        bundle = _build_optimized("attr-engine")
        result, _ = bundle.run_cycle()

        per_query_steps = {}
        for step in result.values["steps"]:
            per_query_steps.setdefault(step.query_id, []).append(step)

        for qid, steps in per_query_steps.items():
            metered = [s for s in steps if s.metered]
            expected_input = sum(s.input_tokens for s in metered)
            expected_output = sum(s.output_tokens for s in metered)

            qm = bundle.metering.per_query(bundle.pipeline_id, qid)
            self.assertEqual(
                qm.input_tokens,
                expected_input,
                msg=f"query {qid} input-token attribution mismatch",
            )
            self.assertEqual(
                qm.output_tokens,
                expected_output,
                msg=f"query {qid} output-token attribution mismatch",
            )

    def test_per_query_rollup_sums_step_tokens(self):
        # The evaluate() per-query roll-up must equal the sum over that query's
        # step ledger entries.
        bundle = _build_naive("attr-rollup")
        result, _ = bundle.run_cycle()

        per_query = result.values["per_query"]
        ledger = {}
        for step in result.values["steps"]:
            ledger.setdefault(step.query_id, []).append(step)

        for qid, pq in per_query.items():
            steps = ledger[qid]
            self.assertEqual(pq["input_tokens"], sum(s.input_tokens for s in steps))
            self.assertEqual(pq["output_tokens"], sum(s.output_tokens for s in steps))
            self.assertEqual(pq["step_count"], len(steps))

    def test_naive_meters_every_step_against_its_query(self):
        # On the Naive path every step is a real model call, so the engine's
        # per-query input tokens equal the sum across all of that query's steps.
        bundle = _build_naive("attr-naive")
        result, _ = bundle.run_cycle()

        ledger = {}
        for step in result.values["steps"]:
            ledger.setdefault(step.query_id, []).append(step)

        for qid, steps in ledger.items():
            self.assertTrue(all(s.metered for s in steps))
            qm = bundle.metering.per_query(bundle.pipeline_id, qid)
            self.assertEqual(qm.input_tokens, sum(s.input_tokens for s in steps))
            self.assertEqual(qm.output_tokens, sum(s.output_tokens for s in steps))


class TestConfigurationGuards(unittest.TestCase):
    """The optimized configuration requires both a Reranker and a Cache."""

    def test_optimized_without_services_raises(self):
        dataset = _distinct_items_dataset()
        with self.assertRaises(ValueError):
            AgenticPlugin(
                llm_client=MockLLM(),
                metering=MeteringEngine(_price_config()),
                dataset=dataset,
                scorer=Scorer(dataset),
                config=AgenticConfig(pipeline_id="bad", optimized=True),
            )

    def test_non_positive_max_steps_raises(self):
        with self.assertRaises(ValueError):
            AgenticConfig(pipeline_id="bad", optimized=False, max_steps=0)


class TestDeterminism(unittest.TestCase):
    """Repeated runs produce identical per-step ledgers."""

    def _ledger(self, build_fn, pipeline_id):
        bundle = build_fn(pipeline_id)
        result, _ = bundle.run_cycle()
        return tuple(
            (s.query_id, s.step_index, s.context_item_count, s.input_tokens,
             s.output_tokens, s.cache_hit, s.metered)
            for s in result.values["steps"]
        )

    def test_optimized_runs_are_identical(self):
        first = self._ledger(_build_optimized, "det-opt")
        second = self._ledger(_build_optimized, "det-opt")
        self.assertEqual(first, second)

    def test_naive_runs_are_identical(self):
        first = self._ledger(_build_naive, "det-naive")
        second = self._ledger(_build_naive, "det-naive")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
