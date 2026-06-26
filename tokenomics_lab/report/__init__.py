"""Report Compiler / Metrics_Report.

Renders the Naive vs. Optimized comparison side by side as a terminal table or
a single self-contained static HTML file, using only standard-library-generated
markup with no third-party library, external script, or network resource.
"""

from tokenomics_lab.report.compiler import (
    CHART_METRICS,
    NAIVE_LABEL,
    ONLY_VARIABLE_STATEMENT,
    OPTIMIZED_LABEL,
    UNDEFINED_TEXT,
    aggregate_tokens,
    render,
    render_html,
    render_terminal,
)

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
