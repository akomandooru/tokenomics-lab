"""Tokenomics Lab.

A self-contained AI data platform that demonstrates that the data platform
layer (not the model) drives the value extracted per token and the cost paid
per token. The default (Mock) path runs entirely on the Python standard
library; AWS access is confined to the ``Bedrock_LLM`` module only.

This top-level package exposes the shared data models, result, and error
types that the rest of the platform builds on.
"""

from tokenomics_lab.shared import (
    AggregateMetrics,
    CallRecord,
    Chunk,
    ConfigurationError,
    CoreBoundaryViolationError,
    DataRecord,
    Embedding,
    Err,
    GoldenDataset,
    GoldenItem,
    GovernanceError,
    LLMResponse,
    ModelCallError,
    Ok,
    PipelineExecutionError,
    PlatformError,
    PluginOperationError,
    PluginValidationError,
    PricingConfigurationError,
    QueryMetrics,
    Result,
    TokenMeteringError,
    TokenPriceConfig,
)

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
    # Result types
    "Result",
    "Ok",
    "Err",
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
