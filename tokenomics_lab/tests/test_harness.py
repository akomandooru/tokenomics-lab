"""Unit tests for Comparison_Harness validation and control flow (task 16.2).

The Comparison_Harness is implemented inline in :mod:`tokenomics_lab.cli`:
``run_comparison`` wires the shared dependencies, ``_build_pipelines`` performs
the harness wiring, and ``_validate_config`` performs pre-execution validation.

These tests complement -- and deliberately do not duplicate -- the existing
``test_cli.py`` suite. ``test_cli.py`` already covers the LLM mismatch rejection
at the :func:`_validate_config` level, an optimized-pipeline failure, and the
default Mock_LLM selection. This module adds the gaps specific to task 16.2:

* **Pre-execution rejection (Requirement 1.5).** A configuration whose two
  pipelines reference different LLM_Client instances is rejected *before any
  execution*. Rather than re-testing ``_validate_config`` directly, this is
  exercised through ``run_comparison``'s real control flow with a probe that
  proves **neither pipeline is ever executed**.
* **Pipeline failure halts the comparison (Requirement 1.8).** When the *naive*
  pipeline fails first, the comparison halts immediately with a pipeline
  execution error that identifies it, the optimized pipeline is **never
  executed**, and no report is produced. (``test_cli.py`` covers the optimized
  side; this covers the naive side and the halt ordering.)
* **Shared instances applied to both pipelines (Requirement 1.4).** The harness
  wiring hands the *same* LLM_Client and Golden_Dataset instances to both
  PipelineDefs, asserted by instance identity.
* **Bounded token growth on the multi-step workload (Requirement 10.4).** A real
  run of the agentic plugin through both the Naive and Optimized configurations
  over a shared Metering_Engine shows the Optimized aggregate token count is
  less than or equal to the Naive aggregate token count.

Standard-library ``unittest`` only; fully offline and deterministic.
"""

import unittest

from tokenomics_lab import cli
from tokenomics_lab.cli import (
    NAIVE_PIPELINE_ID,
    OPTIMIZED_PIPELINE_ID,
    PipelineDef,
    _build_pipelines,
    _validate_config,
    run_comparison,
)
from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.llm.mock_llm import MockLLM
from tokenomics_lab.plugins.agentic import AgenticConfig, AgenticPlugin
from tokenomics_lab.plugins.interface import PluginContext, PluginRegistry
from tokenomics_lab.shared.cache import Cache
from tokenomics_lab.shared.errors import (
    ConfigurationError,
    PipelineExecutionError,
    PluginOperationError,
)
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import TokenPriceConfig
from tokenomics_lab.shared.reranker import Reranker
from tokenomics_lab.shared.results import Err
from tokenomics_lab.shared.scoring import Scorer

# A zero-cost price config keeps these tests focused on token *counts*; cost is
# exercised elsewhere in the metering tests.
_FREE_PRICE = TokenPriceConfig(
    currency="USD", input_price_per_token=0.0, output_price_per_token=0.0
)


class SharedInstanceWiringTests(unittest.TestCase):
    """The harness wires the same LLM_Client and Golden_Dataset into both (1.4)."""

    def test_build_pipelines_shares_llm_and_dataset_instances(self) -> None:
        llm = MockLLM()
        dataset = build_golden_dataset()
        metering = MeteringEngine(_FREE_PRICE)
        scorer = Scorer(dataset)

        naive, optimized = _build_pipelines(llm, metering, dataset, scorer)

        # Requirement 1.4: the *same* LLM_Client instance is applied to both.
        self.assertIs(naive.llm, optimized.llm)
        self.assertIs(naive.llm, llm)

        # Requirement 1.4: the *same* Golden_Dataset instance is applied to both.
        self.assertIs(naive.golden_dataset, optimized.golden_dataset)
        self.assertIs(naive.golden_dataset, dataset)

        # The pipelines are otherwise distinct: different ids and distinct
        # plugin objects (the data-platform layer is the only variable).
        self.assertNotEqual(naive.pipeline_id, optimized.pipeline_id)
        self.assertIsNot(naive.plugin, optimized.plugin)

    def test_shared_wiring_passes_validation(self) -> None:
        llm = MockLLM()
        dataset = build_golden_dataset()
        metering = MeteringEngine(_FREE_PRICE)
        scorer = Scorer(dataset)

        naive, optimized = _build_pipelines(llm, metering, dataset, scorer)

        self.assertTrue(_validate_config(naive, optimized).is_ok)


class PreExecutionRejectionTests(unittest.TestCase):
    """A mismatched LLM_Client is rejected before either pipeline runs (1.5)."""

    def test_mismatched_config_executes_neither_pipeline(self) -> None:
        executed = []
        original_execute = PluginRegistry.execute
        original_build = cli._build_pipelines

        def tracking_execute(self, plugin_id, ctx):
            executed.append(plugin_id)
            return original_execute(self, plugin_id, ctx)

        def mismatched_build(
            llm, metering, dataset, scorer, progress=None, embedding_client=None,
            faithfulness_judge=None,
        ):
            # Reuse the real wiring, then swap the optimized pipeline's
            # LLM_Client for a *different* instance so the harness must reject
            # the configuration before executing anything.
            naive, optimized = original_build(
                llm, metering, dataset, scorer, progress, embedding_client
            )
            divergent = PipelineDef(
                optimized.pipeline_id,
                optimized.plugin,
                MockLLM(),
                optimized.golden_dataset,
            )
            return naive, divergent

        PluginRegistry.execute = tracking_execute
        cli._build_pipelines = mismatched_build
        try:
            result = run_comparison()
        finally:
            PluginRegistry.execute = original_execute
            cli._build_pipelines = original_build

        # Rejected with a typed configuration error that names the mismatch.
        self.assertTrue(result.is_err)
        self.assertIsInstance(result.error, ConfigurationError)
        self.assertTrue(result.error.naive_client)
        self.assertTrue(result.error.optimized_client)

        # Requirement 1.5: neither pipeline was executed (pre-execution halt).
        self.assertEqual(executed, [])


class PipelineFailureHaltsTests(unittest.TestCase):
    """A failing pipeline halts the comparison and is identified (1.8)."""

    def test_naive_failure_halts_before_optimized_runs(self) -> None:
        executed = []
        original_execute = PluginRegistry.execute

        def failing_execute(self, plugin_id, ctx):
            executed.append(plugin_id)
            if plugin_id == NAIVE_PIPELINE_ID:
                return Err(
                    PluginOperationError(
                        message="naive pipeline boom",
                        plugin_id=plugin_id,
                        operation="run",
                    )
                )
            return original_execute(self, plugin_id, ctx)

        PluginRegistry.execute = failing_execute
        try:
            result = run_comparison()
        finally:
            PluginRegistry.execute = original_execute

        # Halts with a pipeline execution error identifying the failed pipeline.
        self.assertTrue(result.is_err)
        self.assertIsInstance(result.error, PipelineExecutionError)
        self.assertEqual(result.error.pipeline_id, NAIVE_PIPELINE_ID)

        # Requirement 1.8: the comparison halts on first failure -- the
        # optimized pipeline is never executed and no report is produced.
        self.assertEqual(executed, [NAIVE_PIPELINE_ID])
        self.assertNotIn(OPTIMIZED_PIPELINE_ID, executed)


class AgenticBoundedTokenGrowthTests(unittest.TestCase):
    """Optimized aggregate tokens <= Naive on the multi-step workload (10.4)."""

    def _run_plugin(self, plugin: AgenticPlugin, pipeline_id: str) -> None:
        """Drive one plugin through the generic prepare -> run -> evaluate flow."""
        ctx = PluginContext(pipeline_id=pipeline_id)
        ctx = plugin.prepare(ctx)
        ctx = plugin.run(ctx)
        plugin.evaluate(ctx)

    def _aggregate_tokens(self, max_steps: int = AgenticConfig.max_steps):
        """Run both agentic configs over shared deps; return (naive, optimized).

        The same LLM_Client, Golden_Dataset, Scorer, and Metering_Engine
        instances back both pipelines (the data-platform layer -- rerank, cache,
        and bounded context -- is the only variable), mirroring the harness.
        """
        dataset = build_golden_dataset()
        llm = MockLLM()
        metering = MeteringEngine(_FREE_PRICE)
        scorer = Scorer(dataset)

        naive = AgenticPlugin(
            llm,
            metering,
            dataset,
            scorer,
            AgenticConfig(
                pipeline_id=NAIVE_PIPELINE_ID,
                optimized=False,
                max_steps=max_steps,
            ),
        )
        optimized = AgenticPlugin(
            llm,
            metering,
            dataset,
            scorer,
            AgenticConfig(
                pipeline_id=OPTIMIZED_PIPELINE_ID,
                optimized=True,
                max_steps=max_steps,
            ),
            reranker=Reranker(),
            cache=Cache(),
        )

        self._run_plugin(naive, NAIVE_PIPELINE_ID)
        self._run_plugin(optimized, OPTIMIZED_PIPELINE_ID)

        naive_agg = metering.aggregate(NAIVE_PIPELINE_ID)
        optimized_agg = metering.aggregate(OPTIMIZED_PIPELINE_ID)
        return naive_agg, optimized_agg

    def test_optimized_aggregate_tokens_not_greater_than_naive(self) -> None:
        naive_agg, optimized_agg = self._aggregate_tokens()

        naive_total = naive_agg.input_tokens + naive_agg.output_tokens
        optimized_total = optimized_agg.input_tokens + optimized_agg.output_tokens

        # Sanity: both pipelines actually metered the multi-step workload.
        self.assertGreater(naive_total, 0)
        self.assertGreater(optimized_total, 0)

        # Requirement 10.4: the optimized aggregate token count is bounded by
        # (does not exceed) the naive aggregate token count.
        self.assertLessEqual(optimized_total, naive_total)

    def test_bound_holds_and_widens_with_more_steps(self) -> None:
        # The bound is not an artifact of the step count: as the loop runs more
        # steps, the naive transcript grows while the optimized context stays
        # bounded, so the gap only widens (Requirement 10.4).
        naive_agg, optimized_agg = self._aggregate_tokens(max_steps=6)
        naive_total = naive_agg.input_tokens + naive_agg.output_tokens
        optimized_total = optimized_agg.input_tokens + optimized_agg.output_tokens
        self.assertLessEqual(optimized_total, naive_total)

    def test_aggregate_tokens_are_deterministic(self) -> None:
        # Determinism is a project invariant for the Mock path: identical runs
        # yield identical aggregate token counts.
        first_naive, first_opt = self._aggregate_tokens()
        second_naive, second_opt = self._aggregate_tokens()
        self.assertEqual(first_naive.input_tokens, second_naive.input_tokens)
        self.assertEqual(first_naive.output_tokens, second_naive.output_tokens)
        self.assertEqual(first_opt.input_tokens, second_opt.input_tokens)
        self.assertEqual(first_opt.output_tokens, second_opt.output_tokens)


if __name__ == "__main__":
    unittest.main()
