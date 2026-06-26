"""Integration tests for the CLI entry point and end-to-end wiring.

These tests exercise task 18: the CLI/entry point that reads the run config and
Token_Price_Config, selects the LLM_Client (defaulting to Mock_LLM), registers
plugins, and invokes the comparison end to end to produce the Metrics_Report.
They cover the behaviors the task references:

* **End-to-end Mock run (Requirements 1.1, 1.3, 5.8).** Submitting the default
  configuration runs both pipelines through the shared Mock_LLM and produces a
  complete side-by-side report with per-query and aggregate metrics for each
  pipeline.
* **Default LLM selection (Requirement 5.3).** With no implementation selected,
  the run uses the offline, deterministic Mock_LLM, and repeated runs yield an
  identical report.
* **Config validation (Requirement 1.5).** A configuration whose pipelines
  reference different LLM_Client instances is rejected before execution with a
  typed configuration error and produces no report.
* **Pipeline failure halts the comparison (Requirement 1.8).** When a pipeline
  fails, the comparison halts with a pipeline execution error identifying the
  failed pipeline and produces no report.

They use only the standard-library ``unittest`` framework and run fully offline.
"""

import unittest

from tokenomics_lab import cli
from tokenomics_lab.cli import (
    NAIVE_PIPELINE_ID,
    OPTIMIZED_PIPELINE_ID,
    ComparisonReport,
    PipelineDef,
    RunConfig,
    _validate_config,
    run_comparison,
)
from tokenomics_lab.llm.mock_llm import MockLLM
from tokenomics_lab.report import ONLY_VARIABLE_STATEMENT
from tokenomics_lab.shared.errors import ConfigurationError, PipelineExecutionError
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import TokenPriceConfig


class EndToEndMockRunTests(unittest.TestCase):
    """The default run produces a complete side-by-side Metrics_Report."""

    def test_default_run_produces_side_by_side_report(self) -> None:
        result = run_comparison()
        self.assertTrue(result.is_ok)
        report = result.unwrap()
        self.assertIsInstance(report, ComparisonReport)

        # Aggregate metrics present for both pipelines (Requirement 1.3).
        self.assertEqual(report.naive_aggregate.pipeline_id, NAIVE_PIPELINE_ID)
        self.assertEqual(
            report.optimized_aggregate.pipeline_id, OPTIMIZED_PIPELINE_ID
        )

        # Per-query metrics present for both pipelines, one per golden question.
        dataset = build_golden_dataset()
        self.assertEqual(len(report.naive_queries), len(dataset.items))
        self.assertEqual(len(report.optimized_queries), len(dataset.items))

        # Side-by-side rendering surfaces both pipelines and the thesis (7.7, 7.11).
        self.assertIn("Naive_Pipeline", report.text)
        self.assertIn("Optimized_Pipeline", report.text)
        self.assertIn(ONLY_VARIABLE_STATEMENT, report.text)

    def test_default_run_is_deterministic(self) -> None:
        first = run_comparison()
        second = run_comparison()
        self.assertTrue(first.is_ok and second.is_ok)
        self.assertEqual(first.unwrap().text, second.unwrap().text)

    def test_naive_pipeline_records_only_cache_misses(self) -> None:
        # Requirement 7.2: the Naive_Pipeline always records a cache miss.
        report = run_comparison().unwrap()
        for q in report.naive_queries:
            self.assertFalse(q.cache_hit)
        self.assertEqual(report.naive_aggregate.cache_hit_rate, 0.0)

    def test_html_format_is_self_contained(self) -> None:
        # Requirement 7.10: HTML embeds all content; no external references.
        config = RunConfig(output_format="html")
        report = run_comparison(config).unwrap()
        self.assertIn("<!DOCTYPE html>", report.text)
        self.assertIn("<style>", report.text)
        lowered = report.text.lower()
        for marker in ("http://", "https://", "src=", "href=", "<script", "<link"):
            self.assertNotIn(marker, lowered)


class DefaultLLMSelectionTests(unittest.TestCase):
    """No selection defaults to Mock_LLM (Requirement 5.3)."""

    def test_default_selection_uses_mock(self) -> None:
        config = RunConfig(llm_name=None)
        # Mock path is offline and deterministic, so this completes with no
        # network access and yields a report.
        self.assertTrue(run_comparison(config).is_ok)

    def test_explicit_mock_selection_matches_default(self) -> None:
        default_report = run_comparison(RunConfig(llm_name=None)).unwrap()
        explicit_report = run_comparison(RunConfig(llm_name="mock")).unwrap()
        self.assertEqual(default_report.text, explicit_report.text)


class ConfigValidationTests(unittest.TestCase):
    """Mismatched LLM_Client instances are rejected pre-execution (1.5)."""

    def _pipeline_def(self, pipeline_id, llm, dataset) -> PipelineDef:
        # The plugin is irrelevant to instance-identity validation; reuse the
        # same dataset/llm references the validator inspects.
        from tokenomics_lab.core.metering import MeteringEngine
        from tokenomics_lab.plugins.rag import RagConfig, RagPlugin
        from tokenomics_lab.shared.scoring import Scorer

        metering = MeteringEngine(
            TokenPriceConfig(currency="USD", input_price_per_token=0.0,
                             output_price_per_token=0.0)
        )
        plugin = RagPlugin(
            RagConfig.naive(), llm, metering, dataset,
            scorer=Scorer(dataset), plugin_id=pipeline_id,
        )
        return PipelineDef(pipeline_id, plugin, llm, dataset)

    def test_different_llm_instances_rejected(self) -> None:
        dataset = build_golden_dataset()
        naive = self._pipeline_def(NAIVE_PIPELINE_ID, MockLLM(), dataset)
        optimized = self._pipeline_def(OPTIMIZED_PIPELINE_ID, MockLLM(), dataset)

        result = _validate_config(naive, optimized)
        self.assertTrue(result.is_err)
        self.assertIsInstance(result.error, ConfigurationError)

    def test_same_llm_instance_accepted(self) -> None:
        dataset = build_golden_dataset()
        shared_llm = MockLLM()
        naive = self._pipeline_def(NAIVE_PIPELINE_ID, shared_llm, dataset)
        optimized = self._pipeline_def(OPTIMIZED_PIPELINE_ID, shared_llm, dataset)

        result = _validate_config(naive, optimized)
        self.assertTrue(result.is_ok)


class PipelineFailureTests(unittest.TestCase):
    """A failing pipeline halts the comparison and is identified (1.8)."""

    def test_pipeline_failure_halts_and_identifies(self) -> None:
        # Patch the registry execution path so the optimized pipeline fails.
        from tokenomics_lab.plugins.interface import PluginRegistry
        from tokenomics_lab.shared.errors import PluginOperationError
        from tokenomics_lab.shared.results import Err

        original_execute = PluginRegistry.execute

        def fake_execute(self, plugin_id, ctx):
            if plugin_id == OPTIMIZED_PIPELINE_ID:
                return Err(
                    PluginOperationError(
                        message="boom",
                        plugin_id=plugin_id,
                        operation="run",
                    )
                )
            return original_execute(self, plugin_id, ctx)

        PluginRegistry.execute = fake_execute
        try:
            result = run_comparison()
        finally:
            PluginRegistry.execute = original_execute

        self.assertTrue(result.is_err)
        self.assertIsInstance(result.error, PipelineExecutionError)
        self.assertEqual(result.error.pipeline_id, OPTIMIZED_PIPELINE_ID)


class CliMainTests(unittest.TestCase):
    """The argv entry point returns success and prints the report."""

    def test_main_returns_zero_on_default_run(self) -> None:
        self.assertEqual(cli.main([]), 0)


if __name__ == "__main__":
    unittest.main()
