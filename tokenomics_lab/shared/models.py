"""Core data models for Tokenomics Lab.

All models are frozen dataclasses (immutable, value-equality) defined with the
Python standard library only. Field definitions follow the "Data Models"
section of the design document. Models with non-negativity or shape invariants
validate them in ``__post_init__`` so invalid values fail loudly at
construction time rather than producing a misleading report downstream.

The names here are deliberately use-case-neutral: none contains a
RAG-specific term such as "retrieval" or "query-document". Use-case vocabulary
lives inside plugins, not in these shared models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# --- Use-case-neutral classification labels --------------------------------

ACCURACY_CORRECT = "correct"
ACCURACY_INCORRECT = "incorrect"

GROUNDEDNESS_GROUNDED = "grounded"
GROUNDEDNESS_HALLUCINATED = "hallucinated"


# --- Core records ----------------------------------------------------------


@dataclass(frozen=True)
class DataRecord:
    """A unit of source data with content and metadata.

    Attributes:
        id: Unique identifier for this record.
        content: The record's textual content.
        source_id: Source identity used for lineage tracking.
        access_tag: Access tag assigned by the Governance_Engine. Exactly one
            tag when valid; ``None`` before tagging or when untaggable.
        freshness: Normalized recency signal in ``[0.0, 1.0]``.
        metadata: Arbitrary string-keyed metadata used by Optimized
            pre-filtering.
    """

    id: str
    content: str
    source_id: str
    access_tag: Optional[str] = None
    freshness: float = 0.0
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A processed fragment of a Data_Record.

    Attributes:
        record_id: Identifier of the originating Data_Record.
        text: The chunk's textual content.
        token_length: Token length of ``text`` per the shared Tokenizer; must
            be non-negative.
        metadata: String-keyed metadata carried from the source record.
    """

    record_id: str
    text: str
    token_length: int
    metadata: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.token_length < 0:
            raise ValueError(
                f"token_length must be non-negative, got {self.token_length}"
            )


@dataclass(frozen=True)
class Embedding:
    """A deterministic, fixed-dimension vector representation of text.

    Attributes:
        vector: The embedding components as an immutable tuple of floats.
    """

    vector: Tuple[float, ...]


# --- Metering and pricing models ------------------------------------------


@dataclass(frozen=True)
class CallRecord:
    """A single metered model call.

    Attributes:
        pipeline_id: The single pipeline this call is attributed to.
        query_id: The single query this call is attributed to.
        input_tokens: Non-negative input token count.
        output_tokens: Non-negative output token count.
        cost: Computed cost in the configured currency, or ``None`` until
            priced. Never negative.
    """

    pipeline_id: str
    query_id: str
    input_tokens: int
    output_tokens: int
    cost: Optional[float] = None

    def __post_init__(self) -> None:
        if self.input_tokens < 0:
            raise ValueError(
                f"input_tokens must be non-negative, got {self.input_tokens}"
            )
        if self.output_tokens < 0:
            raise ValueError(
                f"output_tokens must be non-negative, got {self.output_tokens}"
            )
        if self.cost is not None and self.cost < 0:
            raise ValueError(f"cost must be non-negative, got {self.cost}")


@dataclass(frozen=True)
class TokenPriceConfig:
    """Per-token pricing used to compute the cost of model calls.

    Attributes:
        currency: The currency unit cost is expressed in (e.g. ``"USD"``).
        input_price_per_token: Price applied per input token; non-negative.
        output_price_per_token: Price applied per output token; non-negative.
    """

    currency: str
    input_price_per_token: float
    output_price_per_token: float

    def __post_init__(self) -> None:
        if self.input_price_per_token < 0:
            raise ValueError(
                "input_price_per_token must be non-negative, got "
                f"{self.input_price_per_token}"
            )
        if self.output_price_per_token < 0:
            raise ValueError(
                "output_price_per_token must be non-negative, got "
                f"{self.output_price_per_token}"
            )


# --- Golden dataset --------------------------------------------------------


@dataclass(frozen=True)
class GoldenItem:
    """A single labeled question-and-answer item.

    Attributes:
        question_id: Unique identifier for the question.
        question: The question text.
        correct_answer: The single labeled correct answer.
    """

    question_id: str
    question: str
    correct_answer: str


@dataclass(frozen=True)
class GoldenDataset:
    """A small evaluation dataset with labeled answers and a corpus.

    Attributes:
        items: At least 5 labeled question-and-answer items.
        corpus: The document corpus used for groundedness scoring.
    """

    items: List[GoldenItem]
    corpus: List[DataRecord]

    def __post_init__(self) -> None:
        if len(self.items) < 5:
            raise ValueError(
                f"GoldenDataset must contain at least 5 items, got {len(self.items)}"
            )


# --- Metrics models --------------------------------------------------------


@dataclass(frozen=True)
class QueryMetrics:
    """Per-query metrics recorded when a query completes.

    Attributes:
        query_id: The query these metrics belong to.
        input_tokens: Non-negative input token count for the query.
        output_tokens: Non-negative output token count for the query.
        cost: Non-negative cost for the query.
        accuracy: ``correct`` or ``incorrect``.
        groundedness: ``grounded`` or ``hallucinated``.
        hallucination: Whether the answer was hallucinated.
        cache_hit: Whether a cache hit occurred. Always ``False`` (miss) for
            the Naive_Pipeline.
        precision_at_k: Fraction of relevant items among the k retrieved, in
            ``[0.0, 1.0]``.
        latency_ms: Query latency in milliseconds; non-negative.
        failed: Whether the query failed to complete. Failed queries are
            excluded from aggregates.
    """

    query_id: str
    input_tokens: int
    output_tokens: int
    cost: float
    accuracy: str
    groundedness: str
    hallucination: bool
    cache_hit: bool
    precision_at_k: float
    latency_ms: float
    failed: bool = False

    def __post_init__(self) -> None:
        if self.input_tokens < 0:
            raise ValueError(
                f"input_tokens must be non-negative, got {self.input_tokens}"
            )
        if self.output_tokens < 0:
            raise ValueError(
                f"output_tokens must be non-negative, got {self.output_tokens}"
            )
        if self.cost < 0:
            raise ValueError(f"cost must be non-negative, got {self.cost}")
        if not 0.0 <= self.precision_at_k <= 1.0:
            raise ValueError(
                f"precision_at_k must be in [0.0, 1.0], got {self.precision_at_k}"
            )
        if self.latency_ms < 0:
            raise ValueError(
                f"latency_ms must be non-negative, got {self.latency_ms}"
            )


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregate metrics for a pipeline across all completed queries.

    Attributes:
        pipeline_id: The pipeline these aggregates belong to.
        input_tokens: Aggregate non-negative input token count.
        output_tokens: Aggregate non-negative output token count.
        cost: Aggregate non-negative cost.
        cost_per_correct_answer: Cost per correct answer, or ``None`` when the
            pipeline produced zero correct answers (undefined).
        hallucination_rate: Fraction in ``[0.0, 1.0]``.
        cache_hit_rate: Fraction in ``[0.0, 1.0]``.
        precision_at_k: Mean precision at k across completed queries.
        p50_latency_ms: Median latency in milliseconds; non-negative.
        p95_latency_ms: 95th-percentile latency in milliseconds; non-negative.
        governance_blocks: Total number of Data_Records excluded by policy;
            non-negative.
    """

    pipeline_id: str
    input_tokens: int
    output_tokens: int
    cost: float
    cost_per_correct_answer: Optional[float]
    hallucination_rate: float
    cache_hit_rate: float
    precision_at_k: float
    p50_latency_ms: float
    p95_latency_ms: float
    governance_blocks: int

    def __post_init__(self) -> None:
        if self.input_tokens < 0:
            raise ValueError(
                f"input_tokens must be non-negative, got {self.input_tokens}"
            )
        if self.output_tokens < 0:
            raise ValueError(
                f"output_tokens must be non-negative, got {self.output_tokens}"
            )
        if self.cost < 0:
            raise ValueError(f"cost must be non-negative, got {self.cost}")
        if self.cost_per_correct_answer is not None and self.cost_per_correct_answer < 0:
            raise ValueError(
                "cost_per_correct_answer must be non-negative or None, got "
                f"{self.cost_per_correct_answer}"
            )
        if not 0.0 <= self.hallucination_rate <= 1.0:
            raise ValueError(
                f"hallucination_rate must be in [0.0, 1.0], got {self.hallucination_rate}"
            )
        if not 0.0 <= self.cache_hit_rate <= 1.0:
            raise ValueError(
                f"cache_hit_rate must be in [0.0, 1.0], got {self.cache_hit_rate}"
            )
        if not 0.0 <= self.precision_at_k <= 1.0:
            raise ValueError(
                f"precision_at_k must be in [0.0, 1.0], got {self.precision_at_k}"
            )
        if self.p50_latency_ms < 0:
            raise ValueError(
                f"p50_latency_ms must be non-negative, got {self.p50_latency_ms}"
            )
        if self.p95_latency_ms < 0:
            raise ValueError(
                f"p95_latency_ms must be non-negative, got {self.p95_latency_ms}"
            )
        if self.governance_blocks < 0:
            raise ValueError(
                f"governance_blocks must be non-negative, got {self.governance_blocks}"
            )


# --- LLM boundary container ------------------------------------------------


@dataclass(frozen=True)
class LLMResponse:
    """The container returned by every LLM_Client implementation.

    Attributes:
        text: The generated text.
        input_tokens: Non-negative input token count.
        output_tokens: Non-negative output token count.
    """

    text: str
    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if self.input_tokens < 0:
            raise ValueError(
                f"input_tokens must be non-negative, got {self.input_tokens}"
            )
        if self.output_tokens < 0:
            raise ValueError(
                f"output_tokens must be non-negative, got {self.output_tokens}"
            )


__all__ = [
    "ACCURACY_CORRECT",
    "ACCURACY_INCORRECT",
    "GROUNDEDNESS_GROUNDED",
    "GROUNDEDNESS_HALLUCINATED",
    "DataRecord",
    "Chunk",
    "Embedding",
    "CallRecord",
    "TokenPriceConfig",
    "GoldenItem",
    "GoldenDataset",
    "QueryMetrics",
    "AggregateMetrics",
    "LLMResponse",
]
