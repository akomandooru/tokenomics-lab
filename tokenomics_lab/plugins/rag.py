"""RagPlugin: the first reference Use_Case_Plugin (Retrieval-Augmented Generation).

This module implements Retrieval-Augmented Generation entirely as a
:class:`~tokenomics_lab.plugins.interface.UseCasePlugin`. It is the platform's
proof that a real workload plugs in behind the generic
``prepare -> run -> evaluate`` contract with **zero changes** to the
Platform_Core (Requirement 3.4). All RAG vocabulary -- retrieval, chunk,
rerank, context assembly -- lives here, inside the plugin; the core stays
use-case-neutral.

The plugin's behavior is selected by a single :class:`RagConfig` that expresses
the demo's "only variable" thesis at the use-case layer:

* **Naive config** (Requirement 1.6): raw ingestion, fixed-size chunking with a
  constant token length, top-k = 5 retrieval with *all* retrieved chunks
  included in the prompt, no reranking, no cache, and no governance applied to
  context assembly.
* **Optimized config** (Requirements 1.7, 6.3): cleaning + deduplication +
  normalization at ingestion, semantic chunking with metadata, metadata
  pre-filtering before vector search, reranking down to a bounded number of
  context items, embedding + answer caching, and a governance check on *every*
  candidate Data_Record before it may enter model context.

Shared, cross-pipeline dependencies are injected via the constructor so the
Comparison_Harness can hand the *same* ``LLM_Client``, ``Golden_Dataset``, and
``MeteringEngine`` to both the Naive and Optimized plugin instances -- keeping
the data platform layer the only thing that differs between them. The
data-platform components that *do* differ (ingestion, processing, vector store,
cache, reranker, governance) are constructed internally from the ``RagConfig``.

Determinism: every step is a pure function of its inputs plus the deterministic
shared primitives (Tokenizer, embeddings, Mock_LLM). Identical inputs yield
identical retrieval, prompts, answers, and scores across runs.

This module imports only the Python standard library (transitively, through the
std-lib-only shared and core modules).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from tokenomics_lab.core.governance import (
    AccessPolicy,
    AllowlistPolicy,
    GovernanceEngine,
)
from tokenomics_lab.core.ingestion import IngestionConfig, IngestionEngine
from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.core.processing import (
    DEFAULT_CHUNK_TOKEN_LENGTH,
    ChunkStrategy,
    FixedSizeChunkStrategy,
    ProcessingEngine,
    SemanticChunkStrategy,
)
from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.plugins.interface import EvaluationResult, PluginContext
from tokenomics_lab.plugins.faithfulness import LLMFaithfulnessJudge
from tokenomics_lab.shared.cache import Cache
from tokenomics_lab.shared.embedding_client import EmbeddingClient
from tokenomics_lab.shared.errors import ModelCallError
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import (
    GROUNDEDNESS_GROUNDED,
    GROUNDEDNESS_HALLUCINATED,
    GoldenDataset,
    GoldenItem,
    LLMResponse,
)
from tokenomics_lab.shared.reranker import Reranker
from tokenomics_lab.shared.scoring import Scorer
from tokenomics_lab.shared.tokenizer import normalize
from tokenomics_lab.shared.vector_store import VectorStore

#: Default plugin id used when none is supplied.
DEFAULT_PLUGIN_ID = "rag"

# Keys used in the EvaluationResult.values mapping so downstream consumers
# (e.g. the metrics-collection layer) have a stable, documented contract.
RESULT_PER_QUERY = "per_query"
RESULT_GOVERNANCE_BLOCKS = "governance_blocks"
RESULT_CACHE_HITS = "cache_hits"
RESULT_CACHE_MISSES = "cache_misses"

# Per-query value keys within RESULT_PER_QUERY[query_id].
PQ_ANSWER = "answer"
PQ_ACCURACY = "accuracy"
PQ_GROUNDEDNESS = "groundedness"
PQ_HALLUCINATION = "hallucination"
PQ_CACHE_HIT = "cache_hit"
PQ_PRECISION_AT_K = "precision_at_k"
PQ_CONTEXT_ITEMS = "context_items"
PQ_RETRIEVED_KEYS = "retrieved_keys"
PQ_RETRIEVED_TEXTS = "retrieved_texts"
PQ_JUDGE_REASON = "judge_reason"


# --- Configuration ---------------------------------------------------------


@dataclass(frozen=True)
class RagConfig:
    """Selects Naive vs. Optimized behavior for the RAG plugin.

    A single config value captures every data-platform difference between the
    two pipelines. The two reference configurations are :meth:`naive` and
    :meth:`optimized`; intermediate combinations are permitted for testing.

    Attributes:
        ingestion: Ingestion transformation flags (cleaning, deduplication,
            normalization). Naive uses :meth:`IngestionConfig.naive` (all off);
            Optimized uses :meth:`IngestionConfig.optimized` (all on).
        semantic_chunking: When ``True``, chunk on semantic boundaries with
            metadata (Optimized). When ``False``, use fixed-size constant
            token-length windows (Naive).
        chunk_token_length: Constant token length for fixed-size chunking.
        top_k: Number of candidates retrieved from vector search. Naive uses
            5 and includes them all; Optimized uses this as the candidate pool
            size fed into governance and reranking.
        rerank: When ``True``, rerank retrieved candidates and cap them to
            ``max_context_items`` (Optimized).
        max_context_items: Hard cap on context items per model call when
            reranking; must not exceed 10 (enforced by the Reranker).
        cache: When ``True``, enable embedding and answer caching (Optimized).
        governance: When ``True``, tag records and evaluate every candidate
            against the active policy during context assembly (Optimized).
        metadata_prefilter: When ``True``, apply a metadata pre-filter before
            vector search (Optimized).
    """

    ingestion: IngestionConfig = field(default_factory=IngestionConfig.naive)
    semantic_chunking: bool = False
    chunk_token_length: int = DEFAULT_CHUNK_TOKEN_LENGTH
    top_k: int = 5
    rerank: bool = False
    max_context_items: int = 10
    cache: bool = False
    governance: bool = False
    metadata_prefilter: bool = False

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")
        if self.chunk_token_length <= 0:
            raise ValueError(
                f"chunk_token_length must be positive, got {self.chunk_token_length}"
            )
        if self.max_context_items <= 0:
            raise ValueError(
                f"max_context_items must be positive, got {self.max_context_items}"
            )

    @classmethod
    def naive(cls) -> "RagConfig":
        """Return the Naive_Pipeline configuration (Requirement 1.6).

        Raw ingestion, fixed-size chunking, top-k = 5 with all retrieved chunks
        included, no reranking, no cache, no governance on context assembly.
        """
        return cls(
            ingestion=IngestionConfig.naive(),
            semantic_chunking=False,
            chunk_token_length=DEFAULT_CHUNK_TOKEN_LENGTH,
            top_k=5,
            rerank=False,
            max_context_items=10,
            cache=False,
            governance=False,
            metadata_prefilter=False,
        )

    @classmethod
    def optimized(cls) -> "RagConfig":
        """Return the Optimized_Pipeline configuration (Requirements 1.7, 6.3).

        Cleaning + deduplication + normalization, semantic chunking with
        metadata, metadata pre-filtering before vector search, reranking down
        to a bounded number of context items, embedding + answer caching, and
        governance checks on every candidate.
        """
        return cls(
            ingestion=IngestionConfig.optimized(),
            semantic_chunking=True,
            chunk_token_length=DEFAULT_CHUNK_TOKEN_LENGTH,
            top_k=8,
            rerank=True,
            max_context_items=5,
            cache=True,
            governance=True,
            metadata_prefilter=True,
        )

    @property
    def is_optimized(self) -> bool:
        """Whether this configuration enables any optimization."""
        return (
            self.semantic_chunking
            or self.rerank
            or self.cache
            or self.governance
            or self.metadata_prefilter
        )


# --- Internal index entry --------------------------------------------------


@dataclass(frozen=True)
class _IndexedChunk:
    """One indexed chunk: its key, the chunk, and its originating record.

    Kept private to the plugin. The originating record is retained so the
    governance check (which tags and evaluates Data_Records, never chunks) can
    map a retrieved chunk back to the record it came from.
    """

    key: str
    text: str
    metadata: Dict[str, str]
    record: Any  # DataRecord


# --- The RAG plugin --------------------------------------------------------


class RagPlugin:
    """Retrieval-Augmented Generation as the first reference Use_Case_Plugin.

    Conforms structurally to
    :class:`~tokenomics_lab.plugins.interface.UseCasePlugin` by implementing
    exactly ``prepare``, ``run``, and ``evaluate``. The plugin owns all RAG
    vocabulary internally; nothing here leaks into the Platform_Core.

    A single instance represents one pipeline (Naive or Optimized) selected by
    its :class:`RagConfig`. Shared, cross-pipeline dependencies are injected so
    the harness can give both instances the identical ``LLM_Client``,
    ``Golden_Dataset``, and ``MeteringEngine``.
    """

    def __init__(
        self,
        config: RagConfig,
        llm_client: LLMClient,
        metering: MeteringEngine,
        golden_dataset: Optional[GoldenDataset] = None,
        *,
        scorer: Optional[Scorer] = None,
        policy: Optional[AccessPolicy] = None,
        metadata_filter: Optional[Dict[str, str]] = None,
        plugin_id: str = DEFAULT_PLUGIN_ID,
        progress: Optional[Callable[[str], None]] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        faithfulness_judge: Optional["LLMFaithfulnessJudge"] = None,
    ) -> None:
        """Create a RAG plugin instance for one pipeline.

        Args:
            config: Selects Naive vs. Optimized behavior. Use
                :meth:`RagConfig.naive` or :meth:`RagConfig.optimized`.
            llm_client: The shared, swappable LLM_Client. All model calls flow
                through this so the model is held constant across pipelines.
            metering: The shared Metering_Engine. Every model call is recorded
                here, attributed to the pipeline id and query id.
            golden_dataset: The shared Golden_Dataset providing the corpus and
                labeled questions. Defaults to :func:`build_golden_dataset`.
            scorer: Deterministic scorer for evaluation. Defaults to a
                :class:`Scorer` built from ``golden_dataset``.
            policy: The active access policy for the Optimized governance check.
                Defaults to an allowlist of the corpus's ``public`` tag.
            metadata_filter: Optional metadata key/value constraints applied by
                the Optimized metadata pre-filter before vector search. When
                empty (the default), the pre-filter is a no-op pass-through:
                every candidate proceeds to vector search. Supplying
                constraints restricts the candidate set to chunks whose
                metadata matches all entries.
            plugin_id: Identifier reported on the EvaluationResult.
            progress: Optional callback invoked with a human-readable status
                string after each query is answered in :meth:`run`. Lets a
                caller (e.g. the CLI) surface live progress for slow real-model
                runs; ``None`` disables progress reporting.
            embedding_client: Optional swappable embedding provider used for
                chunk and query embeddings. ``None`` uses the default offline
                std-lib hashing embedder; a Bedrock embedding client gives
                real semantic retrieval. Both pipelines should share one
                instance so retrieval is held constant across them.
            faithfulness_judge: Optional opt-in LLM-as-judge. When supplied,
                ``evaluate`` uses it to classify groundedness (faithfulness to
                the retrieved context) instead of the deterministic scorer,
                falling back to the scorer on a judge error/unparseable reply.
                The judge uses its own model client and is never metered, so
                its tokens are excluded from the cost comparison.
        """
        self._config = config
        self._llm = llm_client
        self._metering = metering
        self._golden_dataset = (
            golden_dataset if golden_dataset is not None else build_golden_dataset()
        )
        self._scorer = scorer if scorer is not None else Scorer(self._golden_dataset)
        self._policy: AccessPolicy = (
            policy if policy is not None else AllowlistPolicy({"public"})
        )
        self._metadata_filter: Dict[str, str] = dict(metadata_filter or {})
        self._plugin_id = plugin_id
        self._progress = progress
        self._faithfulness_judge = faithfulness_judge

        # Stateless shared processing engine; the chunk strategy is the variable
        # and is chosen per-config at prepare time. The embedding provider is
        # injected so retrieval can be a real semantic model or the std-lib
        # default, held constant across both pipelines.
        self._processing = ProcessingEngine(embedder=embedding_client)

        # Per-run state, populated by prepare()/run().
        self._index: Dict[str, _IndexedChunk] = {}
        self._store: VectorStore = VectorStore()
        self._governance: Optional[GovernanceEngine] = None
        self._embedding_cache: Optional[Cache] = None
        self._answer_cache: Optional[Cache] = None
        self._reranker: Optional[Reranker] = None
        self._answers: Dict[str, str] = {}
        self._cache_hits: Dict[str, bool] = {}
        self._precision: Dict[str, float] = {}
        self._context_items: Dict[str, int] = {}
        self._retrieved_keys: Dict[str, List[str]] = {}

    # -- Operation 1: prepare ------------------------------------------------

    def prepare(self, ctx: PluginContext) -> PluginContext:
        """Ingest, process, and index the corpus (Requirements 1.6, 1.7).

        Builds the data-platform components selected by the config, ingests the
        Golden_Dataset corpus (raw for Naive; cleaned/deduplicated/normalized
        for Optimized), tags records via governance when enabled, chunks each
        record with the configured strategy, embeds every chunk, and indexes
        the embeddings in an in-memory Vector_Store.

        Args:
            ctx: The incoming plugin context.

        Returns:
            The context enriched with a small, serializable preparation summary.
        """
        # Reset per-run state so prepare is idempotent.
        self._index = {}
        self._store = VectorStore()
        self._answers = {}
        self._cache_hits = {}
        self._precision = {}
        self._context_items = {}
        self._retrieved_keys = {}

        # Construct config-gated data-platform components.
        self._governance = GovernanceEngine() if self._config.governance else None
        self._embedding_cache = Cache() if self._config.cache else None
        self._answer_cache = Cache() if self._config.cache else None
        self._reranker = (
            Reranker(self._config.max_context_items) if self._config.rerank else None
        )

        # 1) Ingest the corpus (config-gated cleaning/dedup/normalization).
        ingestion = IngestionEngine(self._config.ingestion)
        ingest_result = ingestion.ingest(list(self._golden_dataset.corpus))
        records = list(ingest_result.records)

        # 2) Optimized only: tag every record before it can enter model context
        #    (Requirement 6.1). Untaggable records are rejected and excluded
        #    (fail-closed, Requirement 6.2).
        if self._governance is not None:
            tagged: List[Any] = []
            for record in records:
                result = self._governance.tag(record)
                if result.is_ok:
                    tagged.append(result.unwrap())
                # An Err is fail-closed: the record is dropped from the index.
            records = tagged

        # 3) Chunk + embed + index.
        strategy = self._chunk_strategy()
        for record in records:
            chunks = self._processing.chunk(record, strategy)
            for chunk_index, chunk in enumerate(chunks):
                key = f"{record.id}::{chunk_index}"
                embedding = self._embed(chunk.text)
                self._store.add(key, embedding)
                self._index[key] = _IndexedChunk(
                    key=key,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    record=record,
                )

        return ctx.with_values(
            rag_prepared=True,
            rag_indexed_chunks=len(self._index),
            rag_ingested_records=len(records),
            rag_optimized=self._config.is_optimized,
        )

    # -- Operation 2: run ----------------------------------------------------

    def run(self, ctx: PluginContext) -> PluginContext:
        """Answer every golden question through the configured RAG path.

        For each question the plugin retrieves candidates, (Optimized) governs
        and reranks them, assembles a context-grounded prompt, and calls the
        model through the shared LLM_Client. Every model call is recorded in
        the Metering_Engine attributed to ``ctx.pipeline_id`` and the question
        id (Requirement 2.3). On the Optimized path, a repeated identical prompt
        is served from the answer Cache without a new model call
        (Requirements 10.2, 10.3).

        Args:
            ctx: The prepared plugin context. ``ctx.pipeline_id`` is the
                metering attribution for every call made here.

        Returns:
            The context enriched with the produced answers per question.
        """
        pipeline_id = ctx.pipeline_id
        total = len(self._golden_dataset.items)
        for index, item in enumerate(self._golden_dataset.items, start=1):
            self._run_query(pipeline_id, item)
            if self._progress is not None:
                self._progress(
                    f"{pipeline_id}: answered {index}/{total} queries"
                )

        return ctx.with_values(rag_answers=dict(self._answers))

    # -- Operation 3: evaluate ----------------------------------------------

    def evaluate(self, ctx: PluginContext) -> EvaluationResult:
        """Score the produced answers against the Golden_Dataset (Requirement 3.4).

        Applies the shared deterministic :class:`Scorer` to each answer,
        classifying accuracy and groundedness. Returns a generic
        :class:`EvaluationResult` carrying per-query classifications plus
        governance and cache counters for the metrics-collection layer to
        overlay.

        Args:
            ctx: The context produced by :meth:`run`.

        Returns:
            An :class:`EvaluationResult` with per-query and run-level outputs.
        """
        per_query: Dict[str, Dict[str, Any]] = {}
        for item in self._golden_dataset.items:
            qid = item.question_id
            answer = self._answers.get(qid, "")
            # Score groundedness against the context this query actually
            # retrieved (the chunks the model saw), not the whole corpus, so
            # the hallucination metric is a faithfulness check: an answer
            # resting on a record the Optimized pipeline's governance excluded,
            # or on noise the Naive pipeline pulled in, is judged against
            # exactly the text in that pipeline's prompt.
            context_texts = [
                self._index[k].text
                for k in self._retrieved_keys.get(qid, [])
                if k in self._index
            ]
            scoring = self._scorer.score(answer, item.correct_answer, context_texts)
            groundedness = scoring.groundedness
            hallucination = scoring.hallucination
            judge_reason = ""
            # Opt-in LLM-as-judge faithfulness: when a judge is configured, it
            # overrides the deterministic groundedness with a real faithfulness
            # verdict over the retrieved context. A ``None`` verdict (judge
            # error or unparseable reply, including the offline Mock judge)
            # falls back to the deterministic score. Judge tokens are metered
            # only on the judge's own client, never the comparison meter, so
            # they are excluded from cost (Requirement 8.4b).
            if self._faithfulness_judge is not None:
                verdict = self._faithfulness_judge.judge(
                    item.question, answer, context_texts
                )
                judge_reason = verdict.reason
                if verdict.grounded is not None:
                    groundedness = (
                        GROUNDEDNESS_GROUNDED
                        if verdict.grounded
                        else GROUNDEDNESS_HALLUCINATED
                    )
                    hallucination = not verdict.grounded
            per_query[qid] = {
                PQ_ANSWER: answer,
                PQ_ACCURACY: scoring.accuracy,
                PQ_GROUNDEDNESS: groundedness,
                PQ_HALLUCINATION: hallucination,
                PQ_CACHE_HIT: self._cache_hits.get(qid, False),
                PQ_PRECISION_AT_K: self._precision.get(qid, 0.0),
                PQ_CONTEXT_ITEMS: self._context_items.get(qid, 0),
                PQ_RETRIEVED_KEYS: list(self._retrieved_keys.get(qid, [])),
                PQ_RETRIEVED_TEXTS: list(context_texts),
                PQ_JUDGE_REASON: judge_reason,
            }

        values: Dict[str, Any] = {
            RESULT_PER_QUERY: per_query,
            RESULT_GOVERNANCE_BLOCKS: (
                self._governance.governance_blocks if self._governance else 0
            ),
            RESULT_CACHE_HITS: self._answer_cache.hits if self._answer_cache else 0,
            RESULT_CACHE_MISSES: (
                self._answer_cache.misses if self._answer_cache else 0
            ),
        }
        return EvaluationResult(plugin_id=self._plugin_id, values=values)

    # -- Internal helpers ----------------------------------------------------

    def _chunk_strategy(self) -> ChunkStrategy:
        """Return the chunk strategy selected by the config."""
        if self._config.semantic_chunking:
            return SemanticChunkStrategy()
        return FixedSizeChunkStrategy(self._config.chunk_token_length)

    def _embed(self, text: str):
        """Embed text, using the embedding Cache when enabled (Optimized)."""
        if self._embedding_cache is not None:
            return self._embedding_cache.get_or_compute(
                text, lambda: self._processing.embed(text)
            )
        return self._processing.embed(text)

    def _run_query(self, pipeline_id: str, item: GoldenItem) -> None:
        """Retrieve, assemble, and answer one question; record metering."""
        qid = item.question_id
        keys = self._retrieve(item.question)
        chunk_texts = [self._index[k].text for k in keys]
        prompt = self._assemble_prompt(item.question, chunk_texts)

        self._retrieved_keys[qid] = keys
        self._context_items[qid] = len(keys)
        self._precision[qid] = self._precision_at_k(keys, item)

        response, cache_hit = self._answer(pipeline_id, qid, prompt)
        self._answers[qid] = response.text
        self._cache_hits[qid] = cache_hit

    def _retrieve(self, question: str) -> List[str]:
        """Return the ordered chunk keys to include in context for ``question``.

        Naive: top-k = 5 from the full index, all included (Requirement 1.6).
        Optimized: metadata pre-filter -> vector search over the filtered set ->
        governance check per candidate -> rerank to a bounded count
        (Requirements 1.7, 6.3).
        """
        query_embedding = self._embed(question)

        if not self._config.is_optimized:
            hits = self._store.search(query_embedding, self._config.top_k)
            return [key for key, _ in hits]

        # Optimized path.
        # 1) Metadata pre-filter BEFORE vector search (Requirement 1.7).
        candidate_keys = self._prefilter()
        # 2) Vector search restricted to the pre-filtered candidate set.
        search_space = VectorStore()
        for key in candidate_keys:
            search_space.add(key, self._store.get(key))
        hits = search_space.search(query_embedding, self._config.top_k)

        # 3) Governance: evaluate every candidate Data_Record against the active
        #    policy before it may enter model context (Requirement 6.3). Failing
        #    or untagged records are excluded (Requirement 6.4).
        permitted: List[Tuple[str, float]] = []
        if self._governance is not None:
            for key, score in hits:
                record = self._index[key].record
                decision = self._governance.evaluate(record, self._policy)
                if decision.allowed:
                    permitted.append((key, score))
        else:  # pragma: no cover - optimized always has governance
            permitted = list(hits)

        # 4) Rerank down to a bounded number of context items (Requirement 10.1).
        if self._reranker is not None:
            permitted = self._reranker.rerank(permitted)

        return [key for key, _ in permitted]

    def _prefilter(self) -> List[str]:
        """Return candidate keys after the metadata pre-filter.

        With no configured ``metadata_filter`` the pre-filter is a deterministic
        pass-through (every indexed chunk is a candidate). When constraints are
        configured, only chunks whose metadata matches every key/value entry
        proceed to vector search.
        """
        if not self._config.metadata_prefilter or not self._metadata_filter:
            return list(self._index.keys())
        return [
            key
            for key, indexed in self._index.items()
            if all(
                indexed.metadata.get(fk) == fv
                for fk, fv in self._metadata_filter.items()
            )
        ]

    def _answer(
        self, pipeline_id: str, query_id: str, prompt: str
    ) -> Tuple[LLMResponse, bool]:
        """Produce an answer for ``prompt``, metering any actual model call.

        On the Optimized path an answer Cache short-circuits a repeated
        identical prompt: the stored response is returned, a cache hit is
        recorded, and **no** new model call is issued or metered
        (Requirement 10.2). On a miss (and always on the Naive path, which has
        no cache, Requirement 7.2) the model is called and the call is recorded
        in the Metering_Engine attributed to this pipeline and query
        (Requirement 2.3).

        Returns:
            A tuple ``(response, cache_hit)``.
        """
        if self._answer_cache is not None and prompt in self._answer_cache:
            # Cache hit: no model call, no metering (Requirement 10.2).
            cached = self._answer_cache.get_or_compute(
                prompt, lambda: self._llm.generate(prompt)
            )
            return cached, True

        # Cache miss (or no cache): call the model and meter the call.
        response = self._llm.generate(prompt)
        # The LLM_Client may return a typed ModelCallError (e.g. Bedrock
        # timeout/failure, Requirement 5.12) instead of an LLMResponse. Surface
        # its cause as a pipeline failure rather than crashing on a missing
        # token attribute; the harness converts this into a
        # PipelineExecutionError that identifies the failed pipeline (1.8).
        if isinstance(response, ModelCallError):
            raise RuntimeError(response.detail)
        self._metering.meter_response(pipeline_id, query_id, response)
        if self._answer_cache is not None:
            # Store under the prompt so a later identical prompt is a hit. This
            # records the miss in the cache counters (Requirement 10.3).
            self._answer_cache.get_or_compute(prompt, lambda: response)
        return response, False

    @staticmethod
    def _assemble_prompt(question: str, chunk_texts: List[str]) -> str:
        """Assemble a deterministic, context-grounded prompt."""
        lines: List[str] = [f"Question: {question}", "", "Context:"]
        if chunk_texts:
            lines.extend(f"- {text}" for text in chunk_texts)
        else:
            lines.append("- (no supporting context available)")
        lines.extend(["", "Answer:"])
        return "\n".join(lines)

    def _precision_at_k(self, keys: List[str], item: GoldenItem) -> float:
        """Compute precision@k: fraction of retrieved chunks that are relevant.

        A retrieved chunk is relevant when its originating record's content
        contains the labeled correct answer (normalized comparison). Returns
        ``0.0`` when nothing was retrieved.
        """
        if not keys:
            return 0.0
        target = normalize(item.correct_answer)
        relevant = 0
        for key in keys:
            content = normalize(self._index[key].record.content)
            if target and target in content:
                relevant += 1
        return relevant / len(keys)


__all__ = [
    "DEFAULT_PLUGIN_ID",
    "RESULT_PER_QUERY",
    "RESULT_GOVERNANCE_BLOCKS",
    "RESULT_CACHE_HITS",
    "RESULT_CACHE_MISSES",
    "PQ_ANSWER",
    "PQ_ACCURACY",
    "PQ_GROUNDEDNESS",
    "PQ_HALLUCINATION",
    "PQ_CACHE_HIT",
    "PQ_PRECISION_AT_K",
    "PQ_CONTEXT_ITEMS",
    "PQ_RETRIEVED_KEYS",
    "PQ_RETRIEVED_TEXTS",
    "PQ_JUDGE_REASON",
    "RagConfig",
    "RagPlugin",
]
