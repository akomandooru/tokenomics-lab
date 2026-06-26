"""Unit tests for the Report Compiler / Metrics_Report rendering.

These example-based tests verify the reporting behavior described in the
design and Requirement 7, exercised through the standard-library-only
``tokenomics_lab.report`` renderer:

* Side-by-side layout -- both the terminal table and the HTML file present the
  Naive_Pipeline and Optimized_Pipeline metrics next to each other
  (Requirement 7.7).
* Chart metrics -- the HTML includes a visual comparison chart for cost per
  correct answer, aggregate token count, hallucination rate, and cache hit
  rate, displaying both the Naive and Optimized value for each
  (Requirement 7.9).
* Self-contained HTML -- the HTML embeds all visual content inline and
  references no third-party library, external script, or network resource
  (Requirement 7.10).
* The "data platform layer is the only variable changed" statement is included
  in every rendered report (Requirement 7.11).

They use only the standard-library ``unittest`` framework and run fully
offline and deterministically.
"""

import unittest

from tokenomics_lab.report import (
    NAIVE_LABEL,
    ONLY_VARIABLE_STATEMENT,
    OPTIMIZED_LABEL,
    UNDEFINED_TEXT,
    aggregate_tokens,
    render,
    render_html,
    render_terminal,
)
from tokenomics_lab.shared.models import AggregateMetrics


def _naive_metrics(**overrides):
    """Build representative Naive_Pipeline aggregate metrics."""
    params = dict(
        pipeline_id="naive",
        input_tokens=1000,
        output_tokens=400,
        cost=1.40,
        cost_per_correct_answer=0.70,
        hallucination_rate=0.50,
        cache_hit_rate=0.0,
        precision_at_k=0.40,
        p50_latency_ms=120.0,
        p95_latency_ms=300.0,
        governance_blocks=0,
    )
    params.update(overrides)
    return AggregateMetrics(**params)


def _optimized_metrics(**overrides):
    """Build representative Optimized_Pipeline aggregate metrics."""
    params = dict(
        pipeline_id="optimized",
        input_tokens=300,
        output_tokens=150,
        cost=0.45,
        cost_per_correct_answer=0.15,
        hallucination_rate=0.10,
        cache_hit_rate=0.60,
        precision_at_k=0.80,
        p50_latency_ms=90.0,
        p95_latency_ms=210.0,
        governance_blocks=3,
    )
    params.update(overrides)
    return AggregateMetrics(**params)


# Substrings that would indicate a dependency on an external resource. A
# self-contained report must contain none of them (Requirement 7.10).
_EXTERNAL_MARKERS = (
    "http://",
    "https://",
    "src=",
    "href=",
    "<script",
    "<link",
    "@import",
    "url(",
    "//cdn",
)


class TestTerminalSideBySide(unittest.TestCase):
    """The terminal table presents Naive and Optimized side by side (7.7)."""

    def setUp(self):
        self.output = render_terminal(_naive_metrics(), _optimized_metrics())

    def test_both_pipeline_columns_present(self):
        self.assertIn(NAIVE_LABEL, self.output)
        self.assertIn(OPTIMIZED_LABEL, self.output)

    def test_naive_and_optimized_share_a_line(self):
        # "Side by side" means the two pipeline headers appear on one line.
        header_lines = [
            line
            for line in self.output.splitlines()
            if NAIVE_LABEL in line and OPTIMIZED_LABEL in line
        ]
        self.assertTrue(header_lines)
        # Naive precedes Optimized on that header line.
        header = header_lines[0]
        self.assertLess(header.index(NAIVE_LABEL), header.index(OPTIMIZED_LABEL))

    def test_includes_only_variable_statement(self):
        self.assertIn(ONLY_VARIABLE_STATEMENT, self.output)


class TestHtmlSideBySide(unittest.TestCase):
    """The HTML file presents Naive and Optimized side by side (7.7)."""

    def setUp(self):
        self.html = render_html(_naive_metrics(), _optimized_metrics())

    def test_is_html_document(self):
        self.assertIn("<!DOCTYPE html>", self.html)
        self.assertIn("<html", self.html)
        self.assertIn("</html>", self.html)

    def test_both_pipeline_labels_present(self):
        self.assertIn(NAIVE_LABEL, self.html)
        self.assertIn(OPTIMIZED_LABEL, self.html)

    def test_comparison_table_orders_naive_before_optimized(self):
        # Both labels appear in a single table header row, Naive first.
        self.assertIn("<table>", self.html)
        self.assertLess(self.html.index(NAIVE_LABEL), self.html.index(OPTIMIZED_LABEL))


class TestHtmlChartMetrics(unittest.TestCase):
    """The HTML chart covers the four mandated metrics with both values (7.9)."""

    def setUp(self):
        self.naive = _naive_metrics()
        self.optimized = _optimized_metrics()
        self.html = render_html(self.naive, self.optimized)

    def test_all_four_chart_metric_labels_present(self):
        for label in (
            "Cost per correct answer",
            "Aggregate tokens",
            "Hallucination rate",
            "Cache hit rate",
        ):
            with self.subTest(metric=label):
                self.assertIn(label, self.html)

    def test_cost_per_correct_answer_values_shown(self):
        self.assertIn("$0.7000", self.html)  # naive
        self.assertIn("$0.1500", self.html)  # optimized

    def test_aggregate_token_values_shown(self):
        # input + output, formatted with thousands separators.
        self.assertIn("1,400", self.html)  # naive: 1000 + 400
        self.assertEqual(aggregate_tokens(self.naive), 1400)
        self.assertEqual(aggregate_tokens(self.optimized), 450)
        self.assertIn("450", self.html)  # optimized: 300 + 150

    def test_rate_values_shown_as_percentages(self):
        self.assertIn("50.00%", self.html)  # naive hallucination
        self.assertIn("10.00%", self.html)  # optimized hallucination
        self.assertIn("0.00%", self.html)  # naive cache hit (always miss)
        self.assertIn("60.00%", self.html)  # optimized cache hit

    def test_each_chart_block_shows_both_pipelines(self):
        # Each of the four metrics renders a Naive bar and an Optimized bar, so
        # both labels must appear at least four times across the charts plus
        # once in the comparison table header.
        self.assertGreaterEqual(self.html.count(NAIVE_LABEL), 5)
        self.assertGreaterEqual(self.html.count(OPTIMIZED_LABEL), 5)


class TestHtmlSelfContained(unittest.TestCase):
    """The HTML references no external resource (7.10)."""

    def setUp(self):
        self.html = render_html(_naive_metrics(), _optimized_metrics())

    def test_no_external_markers(self):
        lowered = self.html.lower()
        for marker in _EXTERNAL_MARKERS:
            with self.subTest(marker=marker):
                self.assertNotIn(marker, lowered)

    def test_no_script_tags_at_all(self):
        self.assertNotIn("<script", self.html.lower())

    def test_styles_are_embedded_inline(self):
        # Presentation ships inside a <style> block rather than an external
        # stylesheet, keeping the file self-contained.
        self.assertIn("<style>", self.html)
        self.assertIn("</style>", self.html)


class TestUndefinedCostPerCorrectAnswer(unittest.TestCase):
    """Undefined cost per correct answer renders without error (7.5/7.9)."""

    def test_terminal_shows_undefined_sentinel(self):
        output = render_terminal(
            _naive_metrics(cost_per_correct_answer=None),
            _optimized_metrics(),
        )
        self.assertIn(UNDEFINED_TEXT, output)

    def test_html_shows_undefined_sentinel(self):
        html_out = render_html(
            _naive_metrics(),
            _optimized_metrics(cost_per_correct_answer=None),
        )
        self.assertIn(UNDEFINED_TEXT, html_out)
        # Still self-contained even on the undefined path.
        self.assertNotIn("http", html_out.lower())


class TestRenderDispatch(unittest.TestCase):
    """The render() facade selects the requested format and validates it."""

    def test_terminal_format_matches_render_terminal(self):
        naive, optimized = _naive_metrics(), _optimized_metrics()
        self.assertEqual(
            render(naive, optimized, fmt="terminal"),
            render_terminal(naive, optimized),
        )

    def test_html_format_matches_render_html(self):
        naive, optimized = _naive_metrics(), _optimized_metrics()
        self.assertEqual(
            render(naive, optimized, fmt="html"),
            render_html(naive, optimized),
        )

    def test_unknown_format_raises(self):
        with self.assertRaises(ValueError):
            render(_naive_metrics(), _optimized_metrics(), fmt="pdf")


if __name__ == "__main__":
    unittest.main()
