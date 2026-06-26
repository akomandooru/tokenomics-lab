"""Report Compiler for the Metrics_Report.

Renders the ``Naive_Pipeline`` vs. ``Optimized_Pipeline`` comparison side by
side, either as a terminal table or as a single self-contained static HTML
file. All rendering uses the Python standard library only; the HTML embeds all
visual content (the comparison charts) as standard-library-generated markup
with no third-party library, no external script, and no network resource.

Requirements covered:

* 7.7  -- present Naive and Optimized metrics side by side.
* 7.8  -- render as a terminal comparison table or a single static HTML file.
* 7.9  -- the HTML includes a visual comparison chart for cost per correct
          answer, aggregate token count, hallucination rate, and cache hit
          rate, showing the Naive value and the Optimized value for each.
* 7.10 -- the HTML embeds all visual content within the single file using only
          standard-library-generated markup and requires no third-party
          library, external script, or network resource to display.
* 7.11 -- the report identifies the data platform layer as the only variable
          changed between the two pipelines.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from tokenomics_lab.shared.models import AggregateMetrics

# The single sentence that frames the entire comparison. Stated verbatim in
# every rendered report so the thesis is never lost (Requirement 7.11).
ONLY_VARIABLE_STATEMENT = (
    "The data platform layer is the only variable changed between the "
    "Naive_Pipeline and the Optimized_Pipeline."
)

NAIVE_LABEL = "Naive_Pipeline"
OPTIMIZED_LABEL = "Optimized_Pipeline"

# Sentinel shown wherever a metric is undefined (e.g. cost per correct answer
# when a pipeline produced zero correct answers).
UNDEFINED_TEXT = "undefined"


def aggregate_tokens(metrics: AggregateMetrics) -> int:
    """Return the aggregate token count (input + output) for a pipeline."""
    return metrics.input_tokens + metrics.output_tokens


@dataclass(frozen=True)
class _ChartMetric:
    """A single metric rendered in the side-by-side comparison chart.

    Attributes:
        label: Human-readable metric name shown to the operator.
        value_of: Extracts the numeric value from an ``AggregateMetrics``;
            returns ``None`` when the metric is undefined for that pipeline.
        fmt: Formats a non-``None`` value for display.
    """

    label: str
    value_of: Callable[[AggregateMetrics], Optional[float]]
    fmt: Callable[[float], str]


def _fmt_currency(value: float) -> str:
    return f"${value:.4f}"


def _fmt_int(value: float) -> str:
    return f"{int(value):,}"


def _fmt_rate(value: float) -> str:
    return f"{value:.2%}"


# The four chart metrics mandated by Requirement 7.9, in display order.
CHART_METRICS: Tuple[_ChartMetric, ...] = (
    _ChartMetric(
        label="Cost per correct answer",
        value_of=lambda m: m.cost_per_correct_answer,
        fmt=_fmt_currency,
    ),
    _ChartMetric(
        label="Aggregate tokens",
        value_of=lambda m: float(aggregate_tokens(m)),
        fmt=_fmt_int,
    ),
    _ChartMetric(
        label="Hallucination rate",
        value_of=lambda m: m.hallucination_rate,
        fmt=_fmt_rate,
    ),
    _ChartMetric(
        label="Cache hit rate",
        value_of=lambda m: m.cache_hit_rate,
        fmt=_fmt_rate,
    ),
)


def _display_value(metric: _ChartMetric, metrics: AggregateMetrics) -> str:
    """Format a metric value for a pipeline, or the undefined sentinel."""
    value = metric.value_of(metrics)
    if value is None:
        return UNDEFINED_TEXT
    return metric.fmt(value)


# --- Terminal rendering ----------------------------------------------------


def render_terminal(
    naive: AggregateMetrics, optimized: AggregateMetrics
) -> str:
    """Render the comparison as a side-by-side terminal table.

    The Naive and Optimized columns sit next to each other so the two
    pipelines can be compared directly (Requirement 7.7). The only-variable
    statement is included verbatim (Requirement 7.11).
    """
    rows: List[Tuple[str, str, str]] = []
    for metric in CHART_METRICS:
        rows.append(
            (
                metric.label,
                _display_value(metric, naive),
                _display_value(metric, optimized),
            )
        )

    metric_header = "Metric"
    metric_width = max(
        len(metric_header), *(len(label) for label, _, _ in rows)
    )
    naive_width = max(
        len(NAIVE_LABEL), *(len(n) for _, n, _ in rows)
    )
    optimized_width = max(
        len(OPTIMIZED_LABEL), *(len(o) for _, _, o in rows)
    )

    def _row(metric: str, naive_col: str, optimized_col: str) -> str:
        return (
            f"{metric:<{metric_width}}  "
            f"{naive_col:>{naive_width}}  "
            f"{optimized_col:>{optimized_width}}"
        )

    separator = "-" * (metric_width + naive_width + optimized_width + 4)

    lines = [
        "Tokenomics Lab - Metrics_Report",
        ONLY_VARIABLE_STATEMENT,
        "",
        _row(metric_header, NAIVE_LABEL, OPTIMIZED_LABEL),
        separator,
    ]
    for label, naive_col, optimized_col in rows:
        lines.append(_row(label, naive_col, optimized_col))

    return "\n".join(lines)


# --- HTML rendering --------------------------------------------------------


def _bar_segment(label: str, value_text: str, fraction: float, css_class: str) -> str:
    """Render one bar of a grouped bar chart using inline-styled markup only.

    ``fraction`` is the bar's width relative to the larger of the two values
    being compared, expressed in ``[0.0, 1.0]``. Width is the only inline
    style and references no external resource.
    """
    pct = max(0.0, min(1.0, fraction)) * 100.0
    return (
        f'<div class="bar-row">'
        f'<span class="bar-label">{html.escape(label)}</span>'
        f'<span class="bar-track">'
        f'<span class="bar {css_class}" style="width:{pct:.2f}%"></span>'
        f"</span>"
        f'<span class="bar-value">{html.escape(value_text)}</span>'
        f"</div>"
    )


def _chart_block(
    metric: _ChartMetric, naive: AggregateMetrics, optimized: AggregateMetrics
) -> str:
    """Render one metric's grouped (Naive vs. Optimized) bar chart."""
    naive_value = metric.value_of(naive)
    optimized_value = metric.value_of(optimized)

    # Scale both bars against the larger defined value so the comparison is
    # visually proportional. Undefined values render as a zero-width bar.
    defined = [v for v in (naive_value, optimized_value) if v is not None]
    scale = max(defined) if defined else 0.0

    def _fraction(value: Optional[float]) -> float:
        if value is None or scale <= 0.0:
            return 0.0
        return value / scale

    return (
        f'<div class="chart">'
        f'<h3 class="chart-title">{html.escape(metric.label)}</h3>'
        + _bar_segment(
            NAIVE_LABEL,
            _display_value(metric, naive),
            _fraction(naive_value),
            "bar-naive",
        )
        + _bar_segment(
            OPTIMIZED_LABEL,
            _display_value(metric, optimized),
            _fraction(optimized_value),
            "bar-optimized",
        )
        + "</div>"
    )


# Inline stylesheet: all presentation is embedded; nothing is fetched.
_STYLE = """
body { font-family: monospace, sans-serif; margin: 2rem; color: #1a1a1a; }
h1 { font-size: 1.4rem; }
.thesis { font-style: italic; margin: 0.5rem 0 1.5rem 0; }
table { border-collapse: collapse; margin-bottom: 2rem; }
th, td { border: 1px solid #999; padding: 0.4rem 0.8rem; text-align: right; }
th.metric, td.metric { text-align: left; }
.chart { margin-bottom: 1.25rem; }
.chart-title { font-size: 1rem; margin: 0 0 0.35rem 0; }
.bar-row { display: flex; align-items: center; margin: 0.15rem 0; }
.bar-label { width: 12rem; }
.bar-track { display: inline-block; width: 20rem; background: #eee; }
.bar { display: inline-block; height: 1rem; }
.bar-naive { background: #b00020; }
.bar-optimized { background: #006d2c; }
.bar-value { margin-left: 0.6rem; }
""".strip()


def _comparison_table(
    naive: AggregateMetrics, optimized: AggregateMetrics
) -> str:
    """Render the side-by-side metrics table (Requirement 7.7)."""
    header = (
        "<tr>"
        '<th class="metric">Metric</th>'
        f"<th>{html.escape(NAIVE_LABEL)}</th>"
        f"<th>{html.escape(OPTIMIZED_LABEL)}</th>"
        "</tr>"
    )
    body_rows = []
    for metric in CHART_METRICS:
        body_rows.append(
            "<tr>"
            f'<td class="metric">{html.escape(metric.label)}</td>'
            f"<td>{html.escape(_display_value(metric, naive))}</td>"
            f"<td>{html.escape(_display_value(metric, optimized))}</td>"
            "</tr>"
        )
    return "<table>" + header + "".join(body_rows) + "</table>"


def render_html(
    naive: AggregateMetrics, optimized: AggregateMetrics
) -> str:
    """Render the comparison as a single self-contained static HTML document.

    All visual content -- the side-by-side table and the grouped bar charts
    for cost per correct answer, aggregate tokens, hallucination rate, and
    cache hit rate -- is embedded inline. The document references no
    third-party library, external script, or network resource
    (Requirements 7.9, 7.10).
    """
    charts = "".join(
        _chart_block(metric, naive, optimized) for metric in CHART_METRICS
    )
    return (
        "<!DOCTYPE html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        "<title>Tokenomics Lab - Metrics_Report</title>"
        f"<style>{_STYLE}</style>"
        "</head>"
        "<body>"
        "<h1>Tokenomics Lab - Metrics_Report</h1>"
        f'<p class="thesis">{html.escape(ONLY_VARIABLE_STATEMENT)}</p>'
        "<h2>Comparison</h2>"
        + _comparison_table(naive, optimized)
        + "<h2>Charts</h2>"
        + charts
        + "</body></html>"
    )


def render(
    naive: AggregateMetrics,
    optimized: AggregateMetrics,
    fmt: str = "terminal",
) -> str:
    """Render the Metrics_Report in the requested format.

    Args:
        naive: Aggregate metrics for the Naive_Pipeline.
        optimized: Aggregate metrics for the Optimized_Pipeline.
        fmt: ``"terminal"`` for the comparison table or ``"html"`` for the
            single self-contained static HTML file.

    Returns:
        The rendered report as a string.

    Raises:
        ValueError: If ``fmt`` is not ``"terminal"`` or ``"html"``.
    """
    if fmt == "terminal":
        return render_terminal(naive, optimized)
    if fmt == "html":
        return render_html(naive, optimized)
    raise ValueError(f"Unknown report format: {fmt!r}")


__all__ = [
    "ONLY_VARIABLE_STATEMENT",
    "NAIVE_LABEL",
    "OPTIMIZED_LABEL",
    "UNDEFINED_TEXT",
    "CHART_METRICS",
    "aggregate_tokens",
    "render",
    "render_terminal",
    "render_html",
]
