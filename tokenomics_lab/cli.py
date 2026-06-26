"""CLI entry point: wire the whole platform into one end-to-end run.

This module is the operator-facing entry point and the single place where the
use-case-agnostic core, the shared services, the swappable LLM_Client, and the
Use_Case_Plugins are wired together into one comparison run that produces the
Metrics_Report (Requirements 1.1, 1.3, 5.3, 5.8). Following the project
boundary, plugin registration and the Comparison_Harness wiring live here in
the CLI -- never in the core, which stays use-case-neutral.

What a run does:

1. Read the run configuration and the ``Token_Price_Config`` (from command-line
   arguments, with sensible defaults).
2. Select the LLM_Client implementation, defaulting to ``Mock_LLM`` when none
   is chosen (Requirement 5.3) so the default run is fully offline and
   deterministic.
3. Build the *shared* dependencies -- one LLM_Client, one Golden_Dataset, one
   Scorer, and one Metering_Engine -- and construct the Naive_Pipeline and
   Optimized_Pipeline RAG plugins over those identical instances. The data
   platform layer (ingestion, chunking, governance, rerank, cache) is the only
   thing that differs between them.
4. Validate the configuration: both pipelines must reference the same
   LLM_Client and the same Golden_Dataset. A mismatch is rejected before any
   execution with a :class:`ConfigurationError` (Requirement 1.5).
5. Register both pipelines through the generic ``PluginRegistry`` and execute
   each via ``prepare -> run -> evaluate``. If either pipeline fails, the
   comparison halts with a :class:`PipelineExecutionError` identifying the
   failed pipeline and no report is produced (Requirement 1.8).
6. Overlay scoring, cache, precision, and governance outcomes onto the
   metering-owned token and cost sums to assemble per-query and aggregate
   metrics, then render the side-by-side Metrics_Report (Requirements 1.3,
   5.8, 7.7).

Determinism: the default Mock path issues no network calls and captures no
wall-clock latency (latency is recorded as ``0.0``), so identical inputs yield
an identical report across runs.

Standard library only; no AWS or third-party imports here -- selecting the
Bedrock path defers its import to the LLM factory.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.core.metrics import MetricsCollector
from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.llm.embedding_factory import select_embedding_client
from tokenomics_lab.llm.factory import select_llm_client
from tokenomics_lab.plugins.interface import PluginContext, PluginRegistry
from tokenomics_lab.plugins.faithfulness import (
    DEFAULT_JUDGE_MODEL_ID,
    LLMFaithfulnessJudge,
)
from tokenomics_lab.plugins.rag import (
    PQ_ACCURACY,
    PQ_ANSWER,
    PQ_CACHE_HIT,
    PQ_CONTEXT_ITEMS,
    PQ_GROUNDEDNESS,
    PQ_HALLUCINATION,
    PQ_JUDGE_REASON,
    PQ_PRECISION_AT_K,
    PQ_RETRIEVED_KEYS,
    PQ_RETRIEVED_TEXTS,
    RESULT_GOVERNANCE_BLOCKS,
    RESULT_PER_QUERY,
    RagConfig,
    RagPlugin,
)
from tokenomics_lab.report import render
from tokenomics_lab.shared.embedding_client import (
    DEFAULT_EMBEDDING_NAME,
    EmbeddingClient,
)
from tokenomics_lab.shared.errors import (
    ConfigurationError,
    PipelineExecutionError,
    PlatformError,
)
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import (
    ACCURACY_CORRECT,
    AggregateMetrics,
    GoldenDataset,
    QueryMetrics,
    TokenPriceConfig,
)
from tokenomics_lab.shared.results import Err, Ok, Result
from tokenomics_lab.shared.scoring import (
    DEFAULT_GROUNDEDNESS_MODE,
    GROUNDEDNESS_MODE_CLAIM,
    GROUNDEDNESS_MODE_LEXICAL,
    GROUNDEDNESS_SUPPORT_THRESHOLD,
    Scorer,
)

#: Faithfulness scoring selector values exposed on the CLI. ``claim`` and
#: ``lexical`` are deterministic, offline scorer modes; ``llm`` enables the
#: opt-in LLM-as-judge (Bedrock path) layered on top of a claim-mode fallback.
FAITHFULNESS_CLAIM = GROUNDEDNESS_MODE_CLAIM
FAITHFULNESS_LEXICAL = GROUNDEDNESS_MODE_LEXICAL
FAITHFULNESS_LLM = "llm"
_FAITHFULNESS_CHOICES = (FAITHFULNESS_CLAIM, FAITHFULNESS_LEXICAL, FAITHFULNESS_LLM)

#: Stable pipeline identifiers used for metering attribution and reporting.
NAIVE_PIPELINE_ID = "naive"
OPTIMIZED_PIPELINE_ID = "optimized"

# Default Token_Price_Config values: the published Amazon Bedrock on-demand rate
# for Anthropic Claude Sonnet (the default model) — USD $3.00 per 1M input
# tokens and $15.00 per 1M output tokens, expressed here per single token. These
# are real prices, not placeholders, so the reported cost is realistic out of
# the box; override with --input-price/--output-price for other models or
# regions (e.g. AWS GovCloud is $3.30/$16.50 per 1M). Prices are hardcoded
# rather than fetched from AWS so the run stays offline and deterministic; the
# absolute rate does not affect the Naive-vs-Optimized comparison (both
# pipelines are priced identically), only the headline dollar figure. Rate as
# published late 2025.
_DEFAULT_CURRENCY = "USD"
_DEFAULT_INPUT_PRICE_PER_TOKEN = 0.000003
_DEFAULT_OUTPUT_PRICE_PER_TOKEN = 0.000015

# Published Amazon Bedrock on-demand price for Amazon Titan Text Embeddings V2:
# USD $0.02 per 1M input tokens, expressed per single token. Used to price the
# embedding spend when the Bedrock embedding provider is selected; the offline
# std-lib embedder is free (no tokens). Rate as published late 2025.
_DEFAULT_EMBEDDING_INPUT_PRICE_PER_TOKEN = 0.00000002


@dataclass(frozen=True)
class RunConfig:
    """Operator-supplied configuration for one comparison run.

    Attributes:
        llm_name: The LLM_Client implementation to select, or ``None`` to use
            the default ``Mock_LLM`` (Requirement 5.3).
        price_config: The Token_Price_Config used to compute call cost.
        output_format: ``"terminal"`` for a text table or ``"html"`` for a
            self-contained static HTML document.
        html_path: When ``output_format`` is ``"html"``, the file path to write
            the document to; ``None`` writes the HTML to stdout.
        model_id: Optional model identifier override for the selected
            LLM_Client. Honored by ``Bedrock_LLM`` (Requirement 5.10) and
            ignored by the offline ``Mock_LLM``.
        region_name: Optional AWS region override, honored by ``Bedrock_LLM``
            and ignored by ``Mock_LLM``.
        groundedness_threshold: Fraction of an answer's content tokens that
            must be supported by the query's retrieved context for the answer
            to be scored grounded (rather than hallucinated).
        show_per_query: When ``True``, the CLI prints a per-question diagnostic
            breakdown after the report.
        embeddings_name: The embedding provider to select for retrieval, or
            ``None`` to use the default offline std-lib embedder. ``"bedrock"``
            selects real Amazon Titan semantic embeddings.
        faithfulness_mode: How groundedness/hallucination is scored:
            ``"claim"`` (default, deterministic claim-anchored), ``"lexical"``
            (deterministic word-overlap using ``groundedness_threshold``), or
            ``"llm"`` (opt-in LLM-as-judge over the Bedrock path; judge tokens
            are excluded from cost).
        judge_model_id: Model id for the LLM judge when ``faithfulness_mode``
            is ``"llm"``; ``None`` uses the default judge model.
    """

    llm_name: Optional[str] = None
    price_config: TokenPriceConfig = field(
        default_factory=lambda: TokenPriceConfig(
            currency=_DEFAULT_CURRENCY,
            input_price_per_token=_DEFAULT_INPUT_PRICE_PER_TOKEN,
            output_price_per_token=_DEFAULT_OUTPUT_PRICE_PER_TOKEN,
        )
    )
    output_format: str = "terminal"
    html_path: Optional[str] = None
    model_id: Optional[str] = None
    region_name: Optional[str] = None
    groundedness_threshold: float = GROUNDEDNESS_SUPPORT_THRESHOLD
    show_per_query: bool = False
    embeddings_name: Optional[str] = None
    faithfulness_mode: str = DEFAULT_GROUNDEDNESS_MODE
    judge_model_id: Optional[str] = None


@dataclass(frozen=True)
class PipelineDef:
    """One pipeline under comparison and its shared dependency references.

    The harness validation compares these references across pipelines to
    enforce that the LLM_Client and Golden_Dataset are identical for both
    (Requirements 1.2, 1.4, 1.5).

    Attributes:
        pipeline_id: The pipeline identifier.
        plugin: The configured RAG plugin instance for this pipeline.
        llm: The LLM_Client handed to this pipeline.
        golden_dataset: The Golden_Dataset handed to this pipeline.
    """

    pipeline_id: str
    plugin: RagPlugin
    llm: LLMClient
    golden_dataset: GoldenDataset


@dataclass(frozen=True)
class ComparisonReport:
    """The assembled outcome of a successful comparison run.

    Attributes:
        naive_aggregate: Aggregate metrics for the Naive_Pipeline.
        optimized_aggregate: Aggregate metrics for the Optimized_Pipeline.
        naive_queries: Per-query metrics for the Naive_Pipeline, in order.
        optimized_queries: Per-query metrics for the Optimized_Pipeline.
        currency: Currency label for cost values.
        text: The rendered side-by-side report (terminal or HTML).
        questions: Ordered ``(query_id, question)`` pairs for the workload.
        per_query_detail: Per-pipeline diagnostic detail keyed by pipeline id
            then query id, carrying the plugin's per-query evaluation values
            (answer, accuracy, groundedness, context items, retrieved keys).
            Used by the ``--per-query`` breakdown; empty when not captured.
        embedding_tokens: Per-pipeline embedding input-token totals. Zero for
            the offline std-lib embedder; populated for the Bedrock embedder.
        embedding_cost: Per-pipeline embedding cost (embedding tokens priced at
            the embedding rate), in ``currency``.
    """

    naive_aggregate: AggregateMetrics
    optimized_aggregate: AggregateMetrics
    naive_queries: Tuple[QueryMetrics, ...]
    optimized_queries: Tuple[QueryMetrics, ...]
    currency: str
    text: str
    questions: Tuple[Tuple[str, str], ...] = ()
    per_query_detail: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    embedding_tokens: Dict[str, int] = field(default_factory=dict)
    embedding_cost: Dict[str, float] = field(default_factory=dict)
    faithfulness_mode: str = DEFAULT_GROUNDEDNESS_MODE
    judge_model_id: Optional[str] = None
    judge_tokens: Dict[str, int] = field(default_factory=dict)


def _build_pipelines(
    llm: LLMClient,
    metering: MeteringEngine,
    golden_dataset: GoldenDataset,
    scorer: Scorer,
    progress: Optional[Callable[[str], None]] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    faithfulness_judge: Optional[LLMFaithfulnessJudge] = None,
) -> Tuple[PipelineDef, PipelineDef]:
    """Construct the Naive and Optimized pipelines over shared dependencies.

    Both plugins are handed the *same* LLM_Client, Golden_Dataset, Scorer,
    Metering_Engine, EmbeddingClient, and (optional) faithfulness judge
    instances, so the only thing that differs between them is the RAG
    data-platform configuration (Requirement 1.2). The optional ``progress``
    callback is forwarded to both plugins for live status output.
    """
    naive = RagPlugin(
        RagConfig.naive(),
        llm,
        metering,
        golden_dataset,
        scorer=scorer,
        plugin_id=NAIVE_PIPELINE_ID,
        progress=progress,
        embedding_client=embedding_client,
        faithfulness_judge=faithfulness_judge,
    )
    optimized = RagPlugin(
        RagConfig.optimized(),
        llm,
        metering,
        golden_dataset,
        scorer=scorer,
        plugin_id=OPTIMIZED_PIPELINE_ID,
        progress=progress,
        embedding_client=embedding_client,
        faithfulness_judge=faithfulness_judge,
    )
    return (
        PipelineDef(NAIVE_PIPELINE_ID, naive, llm, golden_dataset),
        PipelineDef(OPTIMIZED_PIPELINE_ID, optimized, llm, golden_dataset),
    )


def _validate_config(
    naive: PipelineDef, optimized: PipelineDef
) -> Result[None, ConfigurationError]:
    """Reject a configuration whose pipelines do not share the model/dataset.

    The Comparison_Harness holds the model constant: both pipelines must use the
    same LLM_Client instance and the same Golden_Dataset (Requirements 1.2,
    1.4). A mismatched LLM_Client is rejected before any execution with a typed
    :class:`ConfigurationError` naming the mismatch (Requirement 1.5).
    """
    if naive.llm is not optimized.llm:
        return Err(
            ConfigurationError(
                message=(
                    "The Naive_Pipeline and Optimized_Pipeline reference "
                    "different LLM_Client instances; the model must be held "
                    "constant across both pipelines."
                ),
                naive_client=type(naive.llm).__name__,
                optimized_client=type(optimized.llm).__name__,
            )
        )
    if naive.golden_dataset is not optimized.golden_dataset:
        return Err(
            ConfigurationError(
                message=(
                    "The Naive_Pipeline and Optimized_Pipeline reference "
                    "different Golden_Dataset instances; both pipelines must "
                    "use the same dataset."
                ),
            )
        )
    return Ok(None)


def _collect_pipeline_metrics(
    collector: MetricsCollector,
    pipeline_id: str,
    eval_values: dict,
    golden_dataset: GoldenDataset,
) -> Tuple[QueryMetrics, ...]:
    """Overlay a pipeline's evaluation outcomes onto its metered token/cost sums.

    Records one :class:`QueryMetrics` per golden question (in dataset order),
    sourcing token and cost from the Metering_Engine and the accuracy,
    groundedness, hallucination, cache-hit, and precision classifications from
    the plugin's evaluation result. Latency is recorded as ``0.0`` to keep the
    default Mock run deterministic.
    """
    per_query = eval_values.get(RESULT_PER_QUERY, {})
    metrics: List[QueryMetrics] = []
    for item in golden_dataset.items:
        qid = item.question_id
        pq = per_query.get(qid, {})
        metrics.append(
            collector.record_query(
                pipeline_id,
                qid,
                accuracy=pq.get(PQ_ACCURACY, "incorrect"),
                groundedness=pq.get(PQ_GROUNDEDNESS, "hallucinated"),
                hallucination=bool(pq.get(PQ_HALLUCINATION, True)),
                cache_hit=bool(pq.get(PQ_CACHE_HIT, False)),
                precision_at_k=float(pq.get(PQ_PRECISION_AT_K, 0.0)),
                latency_ms=0.0,
            )
        )
    return tuple(metrics)


def run_comparison(
    run_config: Optional[RunConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Result[ComparisonReport, PlatformError]:
    """Execute one end-to-end comparison run and assemble the Metrics_Report.

    This is the programmatic entry point behind the CLI. It selects the
    LLM_Client (defaulting to Mock_LLM), builds the shared dependencies and both
    pipelines, validates the configuration, registers and executes both
    pipelines through the generic plugin contract, collects per-query and
    aggregate metrics, and renders the side-by-side report.

    Args:
        run_config: The run configuration; defaults to a fully-default
            :class:`RunConfig` (Mock_LLM, terminal output).

    Returns:
        ``Ok(ComparisonReport)`` on success, or ``Err`` carrying a typed
        :class:`ConfigurationError` (invalid config) or
        :class:`PipelineExecutionError` (a pipeline failed) -- in either error
        case no report is produced (Requirements 1.5, 1.8).
    """
    config = run_config if run_config is not None else RunConfig()

    def _emit(message: str) -> None:
        if progress is not None:
            progress(message)

    # Shared dependencies: one model, one dataset, one scorer, one meter. The
    # default selection is Mock_LLM (Requirement 5.3) -> offline & deterministic.
    # A non-default selection (e.g. Bedrock) may honor the model id and region.
    llm = select_llm_client(
        config.llm_name,
        model_id=config.model_id,
        region_name=config.region_name,
    )
    golden_dataset = build_golden_dataset()
    # Deterministic scorer mode: claim-anchored by default, lexical when
    # explicitly selected. The LLM faithfulness mode reuses the claim-anchored
    # scorer as its fallback when a judge verdict cannot be obtained.
    scorer_mode = (
        GROUNDEDNESS_MODE_LEXICAL
        if config.faithfulness_mode == FAITHFULNESS_LEXICAL
        else GROUNDEDNESS_MODE_CLAIM
    )
    scorer = Scorer(
        golden_dataset,
        support_threshold=config.groundedness_threshold,
        mode=scorer_mode,
    )
    metering = MeteringEngine(config.price_config)

    # Per-pipeline judge token accounting. Judge calls run on a SEPARATE client
    # that is never attached to the comparison meter, so judge tokens never
    # enter cost-per-correct-answer or aggregate token totals; they are tracked
    # here only to be reported as explicitly excluded.
    judge_tokens: Dict[str, int] = {
        NAIVE_PIPELINE_ID: 0,
        OPTIMIZED_PIPELINE_ID: 0,
    }
    judge_model_id = config.judge_model_id or DEFAULT_JUDGE_MODEL_ID
    faithfulness_judge: Optional[LLMFaithfulnessJudge] = None
    if config.faithfulness_mode == FAITHFULNESS_LLM:
        # The judge uses the same provider as the run (so an offline Mock run
        # stays offline and simply falls back to the deterministic score), but
        # its own client instance and its own (judge) model id.
        judge_llm = select_llm_client(
            config.llm_name,
            model_id=judge_model_id,
            region_name=config.region_name,
        )
        faithfulness_judge = LLMFaithfulnessJudge(judge_llm)

    # Embedding provider for retrieval, swappable like the LLM_Client. The
    # default is the offline std-lib hashing embedder; "bedrock" gives real
    # semantic embeddings. The same instance backs both pipelines so retrieval
    # is held constant across them.
    embedding_client = select_embedding_client(
        config.embeddings_name,
        region_name=config.region_name,
    )

    # Per-pipeline embedding token accounting. A real (Bedrock) embedder reports
    # input tokens per call via ``token_listener``; the std-lib embedder reports
    # none (it is free/offline). Pipelines run sequentially, so pointing the
    # shared client's listener at the current pipeline before it executes
    # attributes every embed call (indexing + queries) to that pipeline.
    embedding_tokens: Dict[str, int] = {
        NAIVE_PIPELINE_ID: 0,
        OPTIMIZED_PIPELINE_ID: 0,
    }

    naive_def, optimized_def = _build_pipelines(
        llm, metering, golden_dataset, scorer, progress, embedding_client,
        faithfulness_judge,
    )

    # Pre-execution validation (Requirement 1.5): halt before running anything
    # if the pipelines are not configured over identical shared instances.
    validation = _validate_config(naive_def, optimized_def)
    if validation.is_err:
        return validation  # type: ignore[return-value]

    # Register both pipelines through the generic plugin contract.
    registry = PluginRegistry()
    for pipeline in (naive_def, optimized_def):
        registration = registry.register(pipeline.pipeline_id, pipeline.plugin)
        if registration.is_err:
            return registration  # type: ignore[return-value]

    # Execute each pipeline via prepare -> run -> evaluate. A failure in either
    # halts the comparison and identifies the failed pipeline (Requirement 1.8).
    collector = MetricsCollector(metering)
    pipeline_results = []
    for pipeline in (naive_def, optimized_def):
        _emit(f"Running {pipeline.pipeline_id} pipeline...")
        # Attribute this pipeline's embedding token usage (if the provider
        # reports any) to its counter while it executes.
        if hasattr(embedding_client, "token_listener"):
            pid = pipeline.pipeline_id

            def _record_embedding_tokens(count: int, _pid: str = pid) -> None:
                embedding_tokens[_pid] += count

            embedding_client.token_listener = _record_embedding_tokens
        # Attribute this pipeline's (excluded) judge token usage to its counter
        # while it executes; judge calls happen during the plugin's evaluate.
        if faithfulness_judge is not None:
            pid = pipeline.pipeline_id

            def _record_judge_tokens(
                input_tokens: int, output_tokens: int, _pid: str = pid
            ) -> None:
                judge_tokens[_pid] += input_tokens + output_tokens

            faithfulness_judge.token_listener = _record_judge_tokens
        outcome = registry.execute(
            pipeline.pipeline_id,
            PluginContext(pipeline_id=pipeline.pipeline_id),
        )
        if outcome.is_err:
            op_error = outcome.error
            return Err(
                PipelineExecutionError(
                    message=(
                        f"Pipeline '{pipeline.pipeline_id}' failed to complete "
                        f"the workload: {op_error.message}"
                    ),
                    pipeline_id=pipeline.pipeline_id,
                )
            )
        pipeline_results.append((pipeline, outcome.unwrap()))

    # Overlay scoring/cache/precision/governance onto metered sums, then
    # aggregate per pipeline (governance blocks come from the plugin result).
    per_pipeline_queries = {}
    governance_blocks = {}
    per_query_detail: Dict[str, Dict[str, Any]] = {}
    for pipeline, result in pipeline_results:
        per_pipeline_queries[pipeline.pipeline_id] = _collect_pipeline_metrics(
            collector, pipeline.pipeline_id, dict(result.values), golden_dataset
        )
        governance_blocks[pipeline.pipeline_id] = int(
            result.values.get(RESULT_GOVERNANCE_BLOCKS, 0)
        )
        per_query_detail[pipeline.pipeline_id] = dict(
            result.values.get(RESULT_PER_QUERY, {})
        )

    naive_aggregate = collector.aggregate(
        NAIVE_PIPELINE_ID, governance_blocks[NAIVE_PIPELINE_ID]
    )
    optimized_aggregate = collector.aggregate(
        OPTIMIZED_PIPELINE_ID, governance_blocks[OPTIMIZED_PIPELINE_ID]
    )

    naive_queries = per_pipeline_queries[NAIVE_PIPELINE_ID]
    optimized_queries = per_pipeline_queries[OPTIMIZED_PIPELINE_ID]
    currency = config.price_config.currency

    # Price embedding tokens at the embedding rate (real spend on the Bedrock
    # path; zero on the offline std-lib path).
    embedding_cost = {
        pid: tokens * _DEFAULT_EMBEDDING_INPUT_PRICE_PER_TOKEN
        for pid, tokens in embedding_tokens.items()
    }

    # Render the side-by-side Metrics_Report via the shared Report Compiler.
    _emit("Compiling Metrics_Report...")
    text = render(
        naive_aggregate, optimized_aggregate, fmt=config.output_format
    )

    return Ok(
        ComparisonReport(
            naive_aggregate=naive_aggregate,
            optimized_aggregate=optimized_aggregate,
            naive_queries=naive_queries,
            optimized_queries=optimized_queries,
            currency=currency,
            text=text,
            questions=tuple(
                (item.question_id, item.question) for item in golden_dataset.items
            ),
            per_query_detail=per_query_detail,
            embedding_tokens=dict(embedding_tokens),
            embedding_cost=embedding_cost,
            faithfulness_mode=config.faithfulness_mode,
            judge_model_id=judge_model_id,
            judge_tokens=dict(judge_tokens),
        )
    )


def _render_per_query(report: ComparisonReport) -> str:
    """Render a per-question diagnostic breakdown for both pipelines.

    For each golden question this shows, per pipeline, the accuracy and
    groundedness classification, the number of context items sent to the model,
    the corpus keys retrieved, and the (truncated) answer. It is a diagnostic
    view — it does not change any metric — meant to explain *why* the aggregate
    groundedness/accuracy numbers differ between the pipelines (e.g. whether the
    Optimized reranker dropped the supporting document, or the model simply
    phrased its answer with fewer corpus words).
    """
    detail = report.per_query_detail
    naive = detail.get(NAIVE_PIPELINE_ID, {})
    optimized = detail.get(OPTIMIZED_PIPELINE_ID, {})

    def _truncate(text: str, width: int = 70) -> str:
        text = " ".join(str(text).split())
        return text if len(text) <= width else text[: width - 3] + "..."

    def _line(label: str, pq: Dict[str, Any]) -> List[str]:
        keys = pq.get(PQ_RETRIEVED_KEYS, [])
        out = [
            f"  {label:<10}: accuracy={pq.get(PQ_ACCURACY, 'n/a')} "
            f"groundedness={pq.get(PQ_GROUNDEDNESS, 'n/a')} "
            f"ctx={pq.get(PQ_CONTEXT_ITEMS, 0)}",
            f"              keys={list(keys)}",
            f"              answer=\"{_truncate(pq.get(PQ_ANSWER, ''))}\"",
        ]
        # Judge reason (only present under --faithfulness llm) explains *why* a
        # query was scored grounded/hallucinated.
        reason = pq.get(PQ_JUDGE_REASON, "")
        if reason:
            out.append(f"              judge=\"{_truncate(reason, 110)}\"")
        # Retrieved context text the judge/scorer actually saw, so a
        # faithfulness flag can be traced to what was (or was not) retrieved.
        texts = pq.get(PQ_RETRIEVED_TEXTS, [])
        for key, text in zip(keys, texts):
            out.append(f"              - [{key}] {_truncate(text, 100)}")
        return out

    lines = ["", "Per-query breakdown", "=" * 60]
    for qid, question in report.questions:
        lines.append(f"[{qid}] {question}")
        lines.extend(_line("Naive", naive.get(qid, {})))
        lines.extend(_line("Optimized", optimized.get(qid, {})))
        lines.append("")
    return "\n".join(lines)


def _render_quality_governance(report: ComparisonReport) -> str:
    """Render per-pipeline answer quality and governance, side by side.

    Surfaces the two headline phenomena the main table omits: accuracy (how many
    answers were correct) and governance blocks (how many candidate records the
    access policy excluded from model context). These make the
    governance-protects-accuracy story visible: the Optimized pipeline blocks
    the restricted record and answers from trusted sources, while the Naive
    pipeline applies no governance.
    """

    def _accuracy(detail: Dict[str, Any]) -> Tuple[int, int]:
        correct = sum(
            1 for pq in detail.values() if pq.get(PQ_ACCURACY) == ACCURACY_CORRECT
        )
        return correct, len(detail)

    naive_detail = report.per_query_detail.get(NAIVE_PIPELINE_ID, {})
    optimized_detail = report.per_query_detail.get(OPTIMIZED_PIPELINE_ID, {})
    naive_correct, naive_total = _accuracy(naive_detail)
    optimized_correct, optimized_total = _accuracy(optimized_detail)

    naive_acc = f"{naive_correct}/{naive_total}" if naive_total else "n/a"
    optimized_acc = (
        f"{optimized_correct}/{optimized_total}" if optimized_total else "n/a"
    )

    lines = [
        "",
        "Answer quality and governance",
        "-" * 59,
        f"{'Metric':<24}  {'Naive_Pipeline':>14}  {'Optimized_Pipeline':>18}",
        f"{'Correct answers':<24}  {naive_acc:>14}  {optimized_acc:>18}",
        f"{'Governance blocks':<24}  "
        f"{report.naive_aggregate.governance_blocks:>14}  "
        f"{report.optimized_aggregate.governance_blocks:>18}",
    ]
    return "\n".join(lines)


def _render_embedding_usage(report: ComparisonReport) -> str:
    """Render the per-pipeline embedding token/cost usage, if any.

    Returns an empty string when no embedding tokens were metered (the offline
    std-lib embedder), so the section only appears on the real Bedrock path.
    Embedding spend is reported separately from generation because it is priced
    at a different (embedding) rate; it is real cost and is shown alongside the
    generation cost for completeness.
    """
    naive_tokens = report.embedding_tokens.get(NAIVE_PIPELINE_ID, 0)
    optimized_tokens = report.embedding_tokens.get(OPTIMIZED_PIPELINE_ID, 0)
    if naive_tokens == 0 and optimized_tokens == 0:
        return ""

    naive_cost = report.embedding_cost.get(NAIVE_PIPELINE_ID, 0.0)
    optimized_cost = report.embedding_cost.get(OPTIMIZED_PIPELINE_ID, 0.0)
    lines = [
        "",
        "Embedding usage (retrieval; priced at the embedding rate)",
        "-" * 59,
        f"{'Metric':<24}  {'Naive_Pipeline':>14}  {'Optimized_Pipeline':>18}",
        f"{'Embedding tokens':<24}  {naive_tokens:>14,}  {optimized_tokens:>18,}",
        f"{'Embedding cost':<24}  {('$' + format(naive_cost, '.6f')):>14}  "
        f"{('$' + format(optimized_cost, '.6f')):>18}",
    ]
    return "\n".join(lines)


def _render_faithfulness_note(report: ComparisonReport) -> str:
    """Render how groundedness was scored, and the excluded judge spend if any.

    Makes the faithfulness methodology explicit in the output, and -- when the
    LLM-as-judge mode was used -- shows the judge token totals together with a
    clear statement that they are excluded from the cost comparison (the demo's
    thesis is about the cost of answering, not of grading).
    """
    mode = report.faithfulness_mode
    if mode == FAITHFULNESS_LLM:
        naive_jt = report.judge_tokens.get(NAIVE_PIPELINE_ID, 0)
        optimized_jt = report.judge_tokens.get(OPTIMIZED_PIPELINE_ID, 0)
        total = naive_jt + optimized_jt
        descr = (
            f"LLM-as-judge ({report.judge_model_id})"
            if total
            else (
                "LLM-as-judge requested but no verdict was obtained "
                "(offline Mock judge or model error) -- fell back to the "
                "deterministic claim-anchored score"
            )
        )
        lines = [
            "",
            "Faithfulness scoring",
            "-" * 59,
            f"Mode: {descr}",
        ]
        if total:
            lines.append(
                f"Judge tokens (EXCLUDED from cost): "
                f"naive {naive_jt:,}, optimized {optimized_jt:,} "
                f"(total {total:,})"
            )
        return "\n".join(lines)

    label = {
        FAITHFULNESS_CLAIM: (
            "claim-anchored (grounded when the labeled fact is present in the "
            "retrieved context)"
        ),
        FAITHFULNESS_LEXICAL: (
            "lexical word-overlap against the retrieved context"
        ),
    }.get(mode, mode)
    return "\n".join(["", "Faithfulness scoring", "-" * 59, f"Mode: {label}"])


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for the entry point."""
    parser = argparse.ArgumentParser(
        prog="tokenomics_lab",
        description=(
            "Run the Tokenomics Lab dual-pipeline comparison and produce the "
            "Metrics_Report. Defaults to the offline, deterministic Mock_LLM."
        ),
    )
    parser.add_argument(
        "--llm",
        dest="llm_name",
        default=None,
        help="LLM_Client implementation to use (default: mock).",
    )
    parser.add_argument(
        "--model-id",
        dest="model_id",
        default=None,
        help=(
            "Model identifier override for the selected LLM_Client. Honored by "
            "the Bedrock path (defaults to Anthropic Claude Sonnet 4.6); "
            "ignored by the offline Mock_LLM."
        ),
    )
    parser.add_argument(
        "--region",
        dest="region_name",
        default=None,
        help=(
            "AWS region for the Bedrock path (e.g. us-east-1). Ignored by the "
            "Mock_LLM. When omitted, the AWS SDK resolves the region from its "
            "standard environment/configuration chain."
        ),
    )
    parser.add_argument(
        "--currency",
        default=_DEFAULT_CURRENCY,
        help="Currency unit for cost values (default: USD).",
    )
    parser.add_argument(
        "--input-price",
        type=float,
        default=_DEFAULT_INPUT_PRICE_PER_TOKEN,
        help="Price per input token.",
    )
    parser.add_argument(
        "--output-price",
        type=float,
        default=_DEFAULT_OUTPUT_PRICE_PER_TOKEN,
        help="Price per output token.",
    )
    parser.add_argument(
        "--groundedness-threshold",
        dest="groundedness_threshold",
        type=float,
        default=GROUNDEDNESS_SUPPORT_THRESHOLD,
        help=(
            "Fraction (0.0-1.0) of an answer's content tokens that must be "
            "supported by the query's retrieved context to count as grounded "
            "rather than hallucinated. Lower is more lenient for verbose real "
            "models. "
            f"Default: {GROUNDEDNESS_SUPPORT_THRESHOLD}."
        ),
    )
    parser.add_argument(
        "--embeddings",
        dest="embeddings_name",
        default=None,
        help=(
            "Embedding provider for retrieval: 'mock' (default, offline std-lib "
            "hashing embedder) or 'bedrock' (real Amazon Titan semantic "
            "embeddings, requires AWS). Use 'bedrock' for realistic retrieval."
        ),
    )
    parser.add_argument(
        "--faithfulness",
        dest="faithfulness_mode",
        choices=_FAITHFULNESS_CHOICES,
        default=DEFAULT_GROUNDEDNESS_MODE,
        help=(
            "How to score groundedness/hallucination: 'claim' (default, "
            "deterministic: grounded when the labeled fact is in the retrieved "
            "context), 'lexical' (deterministic word-overlap using "
            "--groundedness-threshold), or 'llm' (opt-in LLM-as-judge over the "
            "retrieved context; requires the Bedrock path, and the judge's "
            "tokens are excluded from the cost comparison)."
        ),
    )
    parser.add_argument(
        "--judge-model-id",
        dest="judge_model_id",
        default=None,
        help=(
            "Model id for the LLM faithfulness judge when --faithfulness llm "
            f"is set (default: {DEFAULT_JUDGE_MODEL_ID}). Use a different, "
            "smaller model than the one under test; its tokens are not metered."
        ),
    )
    parser.add_argument(
        "--per-query",
        dest="show_per_query",
        action="store_true",
        help=(
            "Print a per-question diagnostic breakdown (accuracy, groundedness, "
            "context items, retrieved keys, answer) for both pipelines after "
            "the report. Terminal output only."
        ),
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("terminal", "html"),
        default="terminal",
        help="Report output format (default: terminal).",
    )
    parser.add_argument(
        "--html-out",
        dest="html_path",
        default=None,
        help="When --format html, write the document to this file path.",
    )
    return parser


def _run_config_from_args(args: argparse.Namespace) -> RunConfig:
    """Translate parsed CLI arguments into a :class:`RunConfig`."""
    return RunConfig(
        llm_name=args.llm_name,
        price_config=TokenPriceConfig(
            currency=args.currency,
            input_price_per_token=args.input_price,
            output_price_per_token=args.output_price,
        ),
        output_format=args.output_format,
        html_path=args.html_path,
        model_id=args.model_id,
        region_name=args.region_name,
        groundedness_threshold=args.groundedness_threshold,
        show_per_query=args.show_per_query,
        embeddings_name=args.embeddings_name,
        faithfulness_mode=args.faithfulness_mode,
        judge_model_id=args.judge_model_id,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: parse arguments, run the comparison, emit the report.

    Args:
        argv: Argument vector (excluding the program name); defaults to
            ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` on success, ``2`` on a configuration or
        pipeline execution error (no report produced).
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    run_config = _run_config_from_args(args)

    progress_state = {"len": 0}

    def _progress(message: str) -> None:
        # Inline single-updating status line on stderr (carriage return), so it
        # never pollutes the report on stdout and does not scroll. Pad to clear
        # any leftover characters from a longer previous message.
        pad = max(0, progress_state["len"] - len(message))
        sys.stderr.write("\r" + message + " " * pad)
        sys.stderr.flush()
        progress_state["len"] = len(message)

    def _finish_progress() -> None:
        if progress_state["len"]:
            sys.stderr.write("\n")
            sys.stderr.flush()
            progress_state["len"] = 0

    try:
        result = run_comparison(run_config, progress=_progress)
    except ValueError as exc:
        # Raised by a factory for an unknown/unavailable implementation.
        _finish_progress()
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _finish_progress()

    if result.is_err:
        print(f"error: {result.error.message}", file=sys.stderr)
        return 2

    report = result.unwrap()
    if run_config.output_format == "html" and run_config.html_path:
        with open(run_config.html_path, "w", encoding="utf-8") as handle:
            handle.write(report.text)
        print(f"Wrote Metrics_Report to {run_config.html_path}")
    else:
        print(report.text)
    print(_render_quality_governance(report))
    print(_render_faithfulness_note(report))
    embedding_usage = _render_embedding_usage(report)
    if embedding_usage:
        print(embedding_usage)
    if run_config.show_per_query:
        print(_render_per_query(report))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via __main__.py
    raise SystemExit(main())


__all__ = [
    "NAIVE_PIPELINE_ID",
    "OPTIMIZED_PIPELINE_ID",
    "RunConfig",
    "PipelineDef",
    "ComparisonReport",
    "run_comparison",
    "main",
]
