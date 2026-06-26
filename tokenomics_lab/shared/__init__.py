"""Shared, use-case-neutral building blocks.

This subpackage holds the data models, result type, and explicit error types
used across the platform. Everything here depends only on the Python standard
library.
"""

from tokenomics_lab.shared.errors import (
    ConfigurationError,
    CoreBoundaryViolationError,
    GovernanceError,
    ModelCallError,
    PipelineExecutionError,
    PlatformError,
    PluginOperationError,
    PluginValidationError,
    PricingConfigurationError,
    TokenMeteringError,
)
from tokenomics_lab.shared.models import (
    ACCURACY_CORRECT,
    ACCURACY_INCORRECT,
    GROUNDEDNESS_GROUNDED,
    GROUNDEDNESS_HALLUCINATED,
    AggregateMetrics,
    CallRecord,
    Chunk,
    DataRecord,
    Embedding,
    GoldenDataset,
    GoldenItem,
    LLMResponse,
    QueryMetrics,
    TokenPriceConfig,
)
from tokenomics_lab.shared.cache import Cache
from tokenomics_lab.shared.reranker import (
    DEFAULT_MAX_CONTEXT_ITEMS,
    MAX_CONTEXT_ITEMS_LIMIT,
    Reranker,
)
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.results import Err, Ok, Result
from tokenomics_lab.shared.scoring import (
    GROUNDEDNESS_SUPPORT_THRESHOLD,
    Scorer,
    ScoringResult,
)
from tokenomics_lab.shared.tokenizer import count_tokens, normalize, tokenize

__all__ = [
    # Data models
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
    # Classification labels
    "ACCURACY_CORRECT",
    "ACCURACY_INCORRECT",
    "GROUNDEDNESS_GROUNDED",
    "GROUNDEDNESS_HALLUCINATED",
    # Result types
    "Result",
    "Ok",
    "Err",
    # Tokenizer
    "count_tokens",
    "normalize",
    "tokenize",
    # Golden dataset and scoring
    "build_golden_dataset",
    "Scorer",
    "ScoringResult",
    "GROUNDEDNESS_SUPPORT_THRESHOLD",
    # Optimized-only shared services
    "Cache",
    "Reranker",
    "MAX_CONTEXT_ITEMS_LIMIT",
    "DEFAULT_MAX_CONTEXT_ITEMS",
    # Error types
    "PlatformError",
    "ConfigurationError",
    "PluginValidationError",
    "CoreBoundaryViolationError",
    "PipelineExecutionError",
    "PluginOperationError",
    "ModelCallError",
    "PricingConfigurationError",
    "TokenMeteringError",
    "GovernanceError",
]
