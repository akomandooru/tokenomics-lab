"""Single end-to-end Mock integration test for the whole platform.

This is the project's one SYSTEM-LEVEL integration run (see steering: "a single
end-to-end Mock integration run"). It submits the golden workload through the
Comparison_Harness (``run_comparison``) with the default, offline ``Mock_LLM``
and asserts that one full run exercises ingestion, processing, governance,
metering, scoring, and reporting together to produce a complete side-by-side
Metrics_Report.

Unlike ``test_cli.py`` (which unit-tests individual harness behaviors such as
config validation, default LLM selection, and pipeline-failure handling), this
test asserts the *whole golden workload* end to end through the real
``run_comparison`` path with no mocks or fakes:

* Both pipelines (Naive and Optimized) produce per-query metrics for **every**
  golden question (Requirements 1.1, 1.3).
* Both pipelines produce aggregate metrics (Requirement 1.3).
* The rendered report presents the Naive_Pipeline and Optimized_Pipeline side
  by side -- both labels present (Requirements 5.8, 7.7).
* The run completes fully offline and deterministically: running it twice
  yields an identical report (Requirement 1.1, determinism invariant).

Standard-library ``unittest`` only; fully offline and deterministic.
"""

import unittest

from tokenomics_lab.cli import (
    NAIVE_PIPELINE_ID,
    OPTIMIZED_PIPELINE_ID,
    ComparisonReport,
    run_comparison,
)
from tokenomics_lab.report import NAIVE_LABEL, OPTIMIZED_LABEL
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import AggregateMetrics, QueryMetrics


class EndToEndMockIntegrationTest(unittest.TestCase):
    """Submit the golden workload through the harness and assert the report.

    One full run drives ingestion, processing, governance, metering, scoring,
    and reporting together via the real ``run_comparison`` path.
    """

    def test_golden_workload_produces_complete_side_by_side_report(self) -> None:
        # Submit the golden workload through the Comparison_Harness with the
        # default (offline, deterministic) Mock_LLM -- the real end-to-end path.
        result = run_comparison()
        self.assertTrue(
            result.is_ok,
            msg="the default Mock comparison run must succeed offline",
        )
        report = result.unwrap()
        self.assertIsInstance(report, ComparisonReport)

        dataset = build_golden_dataset()
        expected_question_ids = [item.question_id for item in dataset.items]

        # --- Per-query metrics for EVERY golden question, BOTH pipelines -----
        for label, queries in (
            ("naive", report.naive_queries),
            ("optimized", report.optimized_queries),
        ):
            self.assertEqual(
                len(queries),
                len(dataset.items),
                msg=f"{label} pipeline must record one QueryMetrics per question",
            )
            for q in queries:
                self.assertIsInstance(q, QueryMetrics)
            self.assertEqual(
                [q.query_id for q in queries],
                expected_question_ids,
                msg=f"{label} per-query metrics must cover every golden question in order",
            )

        # --- Aggregate metrics for BOTH pipelines ----------------------------
        self.assertIsInstance(report.naive_aggregate, AggregateMetrics)
        self.assertIsInstance(report.optimized_aggregate, AggregateMetrics)
        self.assertEqual(report.naive_aggregate.pipeline_id, NAIVE_PIPELINE_ID)
        self.assertEqual(
            report.optimized_aggregate.pipeline_id, OPTIMIZED_PIPELINE_ID
        )

        # --- Rendered report presents Naive and Optimized side by side -------
        self.assertIn(NAIVE_LABEL, report.text)
        self.assertIn(OPTIMIZED_LABEL, report.text)

    def test_run_is_offline_and_deterministic(self) -> None:
        # The Mock path issues no network calls and no wall-clock-dependent
        # logic in correctness metrics, so two runs must be byte-identical.
        first = run_comparison()
        second = run_comparison()
        self.assertTrue(first.is_ok and second.is_ok)

        first_report = first.unwrap()
        second_report = second.unwrap()

        # The rendered report text is identical across runs.
        self.assertEqual(first_report.text, second_report.text)

        # And so are the underlying per-query and aggregate metrics for both
        # pipelines -- determinism holds end to end, not just in rendering.
        self.assertEqual(first_report.naive_queries, second_report.naive_queries)
        self.assertEqual(
            first_report.optimized_queries, second_report.optimized_queries
        )
        self.assertEqual(
            first_report.naive_aggregate, second_report.naive_aggregate
        )
        self.assertEqual(
            first_report.optimized_aggregate, second_report.optimized_aggregate
        )


if __name__ == "__main__":
    unittest.main()
