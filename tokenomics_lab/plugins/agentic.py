"""Agentic multi-step Use_Case_Plugin (the second reference plugin).

This is the platform's second reference workload, added with **zero changes to
the Platform_Core** (Requirement 3.5). Like the RAG plugin, it conforms to the
generic Use_Case_Interface -- ``prepare -> run -> evaluate`` -- and is invoked
solely through those three operations. All agentic vocabulary (steps, the agent
loop, context accumulation) lives inside this plugin; none of it leaks into the
core, which continues to key only on the generic ``pipeline_id`` /
``query_id`` pair.

What the workload does
----------------------
For every question in the shared ``Golden_Dataset`` the plugin runs a bounded
multi-step loop. Each step issues exactly one model call through the shared
``LLM_Client`` and feeds its output forward as the next step's working context.
The single variable that differs between the two pipelines is the data-platform
layer wrapped around that loop:

* **Optimized path** -- bounds token growth two ways:

  * The :class:`~tokenomics_lab.shared.reranker.Reranker` caps the number of
    context items sent per model call at its configured maximum, which can
    never exceed 10 (Requirement 10.1). Only the highest-relevance items reach
    the model.
  * The :class:`~tokenomics_lab.shared.cache.Cache` short-circuits repeated
    inputs: a step whose assembled prompt was seen before returns the cached
    result and records a cache hit **without issuing a new model call**
    (Requirement 10.2); a novel prompt records a cache miss and computes the
    result (Requirement 10.3). Because no model call is issued on a hit, no new
    tokens are metered, which is what keeps the optimized token total bounded.
  * The running context is also kept to a bounded window (only the most recent
    step output is carried forward), so per-step prompt size does not grow with
    the step count.

* **Naive path** -- runs the same multi-step loop with no rerank and no cache,
  and accumulates the entire step transcript into every subsequent prompt. Its
  token growth is therefore unbounded relative to the optimized path, which is
  exactly the contrast the demo's thesis depends on (Requirement 10.4 is then
  asserted at the harness level).

Per-step token attribution (Requirement 10.5)
---------------------------------------------
Requirement 10.5 asks that each step's token count be recorded against both the
originating query **and** the originating step. The shared
:class:`~tokenomics_lab.core.metering.MeteringEngine` is deliberately
use-case-neutral: it attributes every model call to exactly one
``pipeline_id`` and one ``query_id`` (Requirement 4.3) and carries no "step"
dimension. The design note for this task anticipates exactly that and authorizes
plugin-side bookkeeping, so attribution is split cleanly:

* **Query attribution (via the engine):** every actual model call is metered
  with :meth:`MeteringEngine.record_call` against the originating
  ``pipeline_id`` and ``query_id``. This keeps the engine's per-query and
  aggregate sums correct and consistent with Requirement 4.

* **Step attribution (via the plugin):** the plugin maintains its own per-step
  ledger of :class:`AgenticStepRecord` entries -- one per step, keyed by
  ``query_id`` and ``step_index`` with that step's token counts and cache
  outcome. The ledger is surfaced in the :class:`EvaluationResult` ``values``
  so a caller can read the token count of each individual step.

Determinism
-----------
On the Mock path the plugin is fully deterministic: ``Mock_LLM`` is
deterministic, embeddings and cosine similarity are deterministic, and every
ordering uses a stable tie-breaker. There is no randomness and no
wall-clock-dependent logic here.

Standard library only; depends on shared services and the core MeteringEngine,
never the reverse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.plugins.faithfulness import LLMFaithfulnessJudge
from tokenomics_lab.plugins.interface import EvaluationResult, PluginContext
from tokenomics_lab.shared.cache import Cache
from tokenomics_lab.shared.embeddings import embed_text
from tokenomics_lab.shared.errors import ModelCallError
from tokenomics_lab.shared.models import (
    GROUNDEDNESS_GROUNDED,
    GROUNDEDNESS_HALLUCINATED,
    GoldenDataset,
    GoldenItem,
    LLMResponse,
)
from tokenomics_lab.shared.reranker import Reranker
from tokenomics_lab.shared.scoring import Scorer
from tokenomics_lab.shared.vector_store import cosine_similarity

# Default number of steps the agent loop runs per query. Kept small so the
# demo stays fast; the exact value is not load-bearing for the requirements.
DEFAULT_MAX_STEPS = 3


@dataclass(frozen=True)
class AgenticConfig:
    """Configuration selecting the Naive vs. Optimized agentic behavior.

    The data-platform layer is the only variable: ``optimized`` flips between
    the bounded (rerank + cache + windowed context) and unbounded (no rerank,
    no cache, full-transcript context) behaviors. Everything else -- the model,
    the dataset, the tokenizer-derived counts -- is shared and identical.

    Attributes:
        pipeline_id: The pipeline these model calls are attributed to. Every
            metered call uses this id (Requirement 4.3).
        optimized: When ``True`` the plugin bounds token growth with the
            Reranker and Cache; when ``False`` it runs the realistic naive
            baseline with neither.
        max_steps: Number of model-calling steps per query. Must be positive.
    """

    pipeline_id: str
    optimized: bool
    max_steps: int = DEFAULT_MAX_STEPS

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")


@dataclass(frozen=True)
class AgenticStepRecord:
    """Per-step bookkeeping for one model-calling step of one query.

    This is the plugin-side half of Requirement 10.5: it attributes a step's
    token count to the originating query (``query_id``) and the originating
    step (``step_index``). The engine separately attributes the same call to
    the query for its per-query/aggregate sums.

    Attributes:
        query_id: The originating query.
        step_index: Zero-based index of the step within that query's loop.
        context_item_count: Number of context items sent on this step's model
            call. For the optimized path this never exceeds the Reranker's
            configured maximum (and so never exceeds 10; Requirement 10.1).
        input_tokens: Input token count of this step's (cached or computed)
            response.
        output_tokens: Output token count of this step's (cached or computed)
            response.
        cache_hit: Whether this step was served from the Cache without a new
            model call (Requirement 10.2). Always ``False`` on the naive path.
        metered: Whether a model call was metered for this step. ``True`` on a
            miss/naive step (a real model call was issued and recorded),
            ``False`` on a cache hit (no new call, no new tokens charged).
    """

    query_id: str
    step_index: int
    context_item_count: int
    input_tokens: int
    output_tokens: int
    cache_hit: bool
    metered: bool


@dataclass(frozen=True)
class AgenticQueryResult:
    """The outcome of running the multi-step loop for a single query.

    Attributes:
        query_id: The query this result belongs to.
        answer: The final step's generated text, used for scoring.
        steps: The ordered per-step ledger for this query.
        context_texts: The distinct record contents sent to the model across
            this query's steps -- the context the answer is judged faithful
            against during evaluation.
    """

    query_id: str
    answer: str
    steps: Tuple[AgenticStepRecord, ...] = field(default_factory=tuple)
    context_texts: Tuple[str, ...] = field(default_factory=tuple)


class AgenticPlugin:
    """Multi-step agentic workload behind the generic plugin contract.

    Conforms to the Use_Case_Interface (``prepare``, ``run``, ``evaluate``) so
    the existing :class:`~tokenomics_lab.plugins.interface.PluginRegistry` can
    register and drive it with no core changes (Requirement 3.5). Shared
    dependencies are injected via the constructor; the Reranker and Cache are
    required only for the optimized configuration.
    """

    #: Stable plugin identifier used by the registry and surfaced on results.
    plugin_id = "agentic"

    # Namespaced keys for the generic PluginContext.values carrier. Namespacing
    # keeps plugin state from colliding with any other plugin's keys while the
    # carrier itself stays use-case-neutral.
    _NS_INDEX = "agentic.context_index"
    _NS_RESULTS = "agentic.query_results"

    def __init__(
        self,
        llm_client: LLMClient,
        metering: MeteringEngine,
        dataset: GoldenDataset,
        scorer: Scorer,
        config: AgenticConfig,
        reranker: Optional[Reranker] = None,
        cache: Optional[Cache] = None,
        faithfulness_judge: Optional[LLMFaithfulnessJudge] = None,
    ) -> None:
        """Inject shared dependencies and the Naive/Optimized configuration.

        Args:
            llm_client: The shared, swappable model client. Identical instance
                for both pipelines.
            metering: The shared Metering_Engine; each model call is recorded
                against ``config.pipeline_id`` and the originating query id.
            dataset: The shared Golden_Dataset driving the workload and
                providing the corpus used to assemble per-step context.
            scorer: The shared deterministic scorer used by ``evaluate``.
            config: Selects Naive vs. Optimized behavior and the step count.
            reranker: The Reranker that caps context items per call at <= 10.
                Required when ``config.optimized`` is ``True``; ignored on the
                naive path.
            cache: The answer Cache that short-circuits repeated inputs.
                Required when ``config.optimized`` is ``True``; ignored on the
                naive path.

        Raises:
            ValueError: If the optimized configuration is selected without both
                a Reranker and a Cache.
        """
        if config.optimized and (reranker is None or cache is None):
            raise ValueError(
                "The optimized agentic configuration requires both a Reranker "
                "and a Cache; the bounded-token-growth guarantee depends on "
                "them (Requirements 10.1, 10.2, 10.3)."
            )
        self._llm = llm_client
        self._metering = metering
        self._dataset = dataset
        self._scorer = scorer
        self._config = config
        self._reranker = reranker
        self._cache = cache
        self._faithfulness_judge = faithfulness_judge
        # query_id -> labeled correct answer, for evaluate().
        self._answers: Dict[str, str] = {
            item.question_id: item.correct_answer for item in dataset.items
        }
        # query_id -> question text, for the optional faithfulness judge.
        self._questions: Dict[str, str] = {
            item.question_id: item.question for item in dataset.items
        }
        # content_by_id is populated in prepare() and reused while running.
        self._content_by_id: Dict[str, str] = {
            record.id: record.content for record in dataset.corpus
        }

    # -- prepare ------------------------------------------------------------

    def prepare(self, ctx: PluginContext) -> PluginContext:
        """Index the corpus into deterministic embeddings for context scoring.

        Each corpus record is embedded once with the shared deterministic
        vectorizer; the index is threaded forward in the generic context so
        ``run`` can score candidate context items without re-embedding. The
        index is stored under a namespaced key, keeping the carrier
        use-case-neutral.

        Args:
            ctx: The incoming plugin context.

        Returns:
            A new context carrying the corpus embedding index.
        """
        index = tuple(
            (record.id, embed_text(record.content))
            for record in self._dataset.corpus
        )
        return ctx.with_values(**{self._NS_INDEX: index})

    # -- run ----------------------------------------------------------------

    def run(self, ctx: PluginContext) -> PluginContext:
        """Run the bounded multi-step loop for every query in the dataset.

        For each query the loop runs ``config.max_steps`` steps; each step
        assembles context, issues (or reuses, on the optimized path) a model
        call, meters the call against the originating query, and records a
        per-step ledger entry. The per-query results (including the ledger) are
        threaded forward for ``evaluate``.

        Args:
            ctx: The context produced by ``prepare`` (carries the index).

        Returns:
            A new context carrying the per-query results.
        """
        index: Tuple[Tuple[str, object], ...] = ctx.values[self._NS_INDEX]
        results = tuple(self._run_query(item, index) for item in self._dataset.items)
        return ctx.with_values(**{self._NS_RESULTS: results})

    def _run_query(
        self, item: GoldenItem, index: Tuple[Tuple[str, object], ...]
    ) -> AgenticQueryResult:
        """Execute the multi-step loop for a single query."""
        candidates = self._score_candidates(item.question, index)
        history: List[str] = []
        steps: List[AgenticStepRecord] = []
        # Distinct record contents the model saw across this query's steps, in
        # first-seen order, for faithfulness scoring in evaluate().
        context_texts: List[str] = []
        seen_context: set = set()
        answer = ""

        for step_index in range(self._config.max_steps):
            selected = self._select_context(candidates)
            for record_id, _score in selected:
                content = self._content_by_id[record_id]
                if content not in seen_context:
                    seen_context.add(content)
                    context_texts.append(content)
            prompt = self._assemble_prompt(item.question, selected, history)
            response, cache_hit, metered = self._invoke_model(prompt)

            # Query attribution (Requirement 10.5 / 4.3): every actual model
            # call is recorded against the originating pipeline and query. A
            # cache hit issues no new call, so nothing is metered for it.
            if metered:
                self._metering.record_call(
                    self._config.pipeline_id,
                    item.question_id,
                    response.input_tokens,
                    response.output_tokens,
                )

            # Step attribution (Requirement 10.5): the plugin-side ledger keys
            # the step's token count to the query AND the step index.
            steps.append(
                AgenticStepRecord(
                    query_id=item.question_id,
                    step_index=step_index,
                    context_item_count=len(selected),
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    cache_hit=cache_hit,
                    metered=metered,
                )
            )

            answer = response.text
            history = self._advance_history(history, response.text)

        return AgenticQueryResult(
            query_id=item.question_id,
            answer=answer,
            steps=tuple(steps),
            context_texts=tuple(context_texts),
        )

    def _score_candidates(
        self, question: str, index: Tuple[Tuple[str, object], ...]
    ) -> List[Tuple[str, float]]:
        """Score every corpus item against the question by cosine similarity.

        Returns ``(record_id, score)`` pairs ordered by descending relevance
        with the id as a deterministic tie-breaker. This shared candidate set
        feeds both pipelines; only the *selection* over it differs.
        """
        query_embedding = embed_text(question)
        scored = [
            (record_id, cosine_similarity(query_embedding, embedding))
            for record_id, embedding in index
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored

    def _select_context(
        self, candidates: List[Tuple[str, float]]
    ) -> List[Tuple[str, float]]:
        """Select the context items sent to the model on one step.

        Optimized: the Reranker reorders and caps the candidates at its
        configured maximum (never more than 10 items; Requirement 10.1).
        Naive: all candidates are included with no cap, matching the realistic
        no-rerank baseline.
        """
        if self._config.optimized:
            assert self._reranker is not None  # guaranteed by __init__
            return self._reranker.rerank(candidates)
        return list(candidates)

    def _assemble_prompt(
        self,
        question: str,
        selected: List[Tuple[str, float]],
        history: List[str],
    ) -> str:
        """Build the deterministic prompt for one step.

        The prompt is the question, the selected context items' contents, and
        the carried-forward history. On the naive path ``history`` is the full
        accumulated transcript (so the prompt grows every step); on the
        optimized path it is a bounded one-step window.
        """
        parts = [f"question: {question}"]
        for record_id, _score in selected:
            parts.append(self._content_by_id[record_id])
        if history:
            parts.append("history:")
            parts.extend(history)
        return "\n".join(parts)

    def _invoke_model(self, prompt: str) -> Tuple[LLMResponse, bool, bool]:
        """Issue or reuse a model call for ``prompt``.

        Returns the response together with ``(cache_hit, metered)`` flags.

        Optimized: consult the Cache. A previously seen prompt returns the
        cached response and records a hit with no new model call
        (Requirement 10.2) -- so ``metered`` is ``False``. A novel prompt
        records a miss, computes via the model, and is metered
        (Requirement 10.3). Naive: always issues and meters a model call.
        """
        if self._config.optimized:
            assert self._cache is not None  # guaranteed by __init__
            # Probe membership before computing so we can tell a hit (no new
            # model call, nothing to meter) from a miss (a real call to meter).
            was_cached = prompt in self._cache
            response = self._cache.get_or_compute(
                prompt, lambda p=prompt: self._llm.generate(p)
            )
            if isinstance(response, ModelCallError):
                raise RuntimeError(response.detail)
            return response, was_cached, (not was_cached)

        response = self._llm.generate(prompt)
        if isinstance(response, ModelCallError):
            raise RuntimeError(response.detail)
        return response, False, True

    def _advance_history(self, history: List[str], latest: str) -> List[str]:
        """Carry context forward into the next step.

        Optimized: keep only the most recent output (bounded window) so prompt
        size does not grow with the step count. Naive: append to the full
        transcript so the prompt grows unbounded across steps.
        """
        if self._config.optimized:
            return [latest]
        return history + [latest]

    # -- evaluate -----------------------------------------------------------

    def evaluate(self, ctx: PluginContext) -> EvaluationResult:
        """Score every query's final answer and report per-step attribution.

        Scoring is deterministic and uses the shared Scorer, identical for both
        pipelines. The result's ``values`` carry: the per-step ledger (the
        plugin-side half of Requirement 10.5), per-query roll-ups, the overall
        cache hit/miss counts (optimized only), and the plugin/pipeline ids.

        Args:
            ctx: The context produced by ``run`` (carries the query results).

        Returns:
            An :class:`EvaluationResult` summarizing the agentic run.
        """
        results: Tuple[AgenticQueryResult, ...] = ctx.values[self._NS_RESULTS]

        step_ledger: List[AgenticStepRecord] = []
        per_query: Dict[str, Dict[str, object]] = {}

        for result in results:
            scoring = self._scorer.score(
                result.answer,
                self._answers.get(result.query_id, ""),
                result.context_texts,
            )
            groundedness = scoring.groundedness
            hallucination = scoring.hallucination
            # Opt-in LLM-as-judge faithfulness overrides the deterministic
            # groundedness when configured; a ``None`` verdict falls back to it.
            # Judge tokens run on the judge's own client and are never metered.
            if self._faithfulness_judge is not None:
                verdict = self._faithfulness_judge.judge(
                    self._questions.get(result.query_id, ""),
                    result.answer,
                    result.context_texts,
                )
                if verdict.grounded is not None:
                    groundedness = (
                        GROUNDEDNESS_GROUNDED
                        if verdict.grounded
                        else GROUNDEDNESS_HALLUCINATED
                    )
                    hallucination = not verdict.grounded
            step_ledger.extend(result.steps)
            per_query[result.query_id] = {
                "accuracy": scoring.accuracy,
                "groundedness": groundedness,
                "hallucination": hallucination,
                "step_count": len(result.steps),
                "input_tokens": sum(s.input_tokens for s in result.steps),
                "output_tokens": sum(s.output_tokens for s in result.steps),
                "metered_steps": sum(1 for s in result.steps if s.metered),
                "cache_hits": sum(1 for s in result.steps if s.cache_hit),
                "max_context_items": max(
                    (s.context_item_count for s in result.steps), default=0
                ),
            }

        values: Dict[str, object] = {
            "pipeline_id": self._config.pipeline_id,
            "optimized": self._config.optimized,
            "per_query": per_query,
            # The per-step ledger: each entry attributes a step's token count to
            # its originating query and step index (Requirement 10.5).
            "steps": tuple(step_ledger),
            "total_steps": len(step_ledger),
        }
        if self._config.optimized and self._cache is not None:
            values["cache_hits"] = self._cache.hits
            values["cache_misses"] = self._cache.misses

        return EvaluationResult(plugin_id=self.plugin_id, values=values)


__all__ = [
    "DEFAULT_MAX_STEPS",
    "AgenticConfig",
    "AgenticStepRecord",
    "AgenticQueryResult",
    "AgenticPlugin",
]
