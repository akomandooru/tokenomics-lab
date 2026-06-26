"""Explicit, typed error results for the platform.

Errors are modeled as explicit, typed values that identify the offending
entity rather than as silently swallowed failures or untyped exceptions. Each
error type carries enough context to identify what failed and why, supporting
the fail-closed posture described in the design: when in doubt, exclude data
and halt rather than produce a misleading report.

All error types use only the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class PlatformError:
    """Base type for all explicit platform errors.

    Attributes:
        message: Human-readable description of what went wrong.
    """

    message: str


# --- Configuration errors (pre-execution) ---------------------------------


@dataclass(frozen=True)
class ConfigurationError(PlatformError):
    """A configuration is invalid and no execution should proceed.

    Used for the LLM_Client mismatch case (Requirement 1.5): both pipelines
    must reference the same LLM_Client instance. ``naive_client`` and
    ``optimized_client`` identify the mismatched implementations.
    """

    naive_client: str = ""
    optimized_client: str = ""


@dataclass(frozen=True)
class PluginValidationError(PlatformError):
    """A registered component does not satisfy the Use_Case_Interface.

    ``missing_operations`` names the operations (subset of ``prepare``,
    ``run``, ``evaluate``) that the rejected component failed to implement
    (Requirement 3.6).
    """

    missing_operations: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CoreBoundaryViolationError(PlatformError):
    """A plugin attempted to introduce use-case-specific behavior into the core.

    ``offending_entity`` identifies the component or symbol that attempted the
    violation (Requirement 2.7).
    """

    offending_entity: str = ""


# --- Execution errors (during a run) --------------------------------------


@dataclass(frozen=True)
class PipelineExecutionError(PlatformError):
    """A pipeline failed to complete the submitted workload.

    ``pipeline_id`` identifies the failed pipeline so the comparison can halt
    without producing a misleading report (Requirement 1.8).
    """

    pipeline_id: str = ""


@dataclass(frozen=True)
class PluginOperationError(PlatformError):
    """A plugin operation (prepare/run/evaluate) returned an error.

    ``plugin_id`` and ``operation`` identify which plugin and which of the
    three operations failed (Requirement 3.8).
    """

    plugin_id: str = ""
    operation: str = ""


@dataclass(frozen=True)
class ModelCallError(PlatformError):
    """A model call failed or timed out.

    Used by the Bedrock_LLM path when a call exceeds the configured timeout or
    otherwise fails; no token counts are returned with this error
    (Requirement 5.12). ``cause`` identifies the failure cause.
    """

    cause: str = ""

    @property
    def detail(self) -> str:
        """The message, including the cause when one is present."""
        if self.cause:
            return f"{self.message} (cause: {self.cause})"
        return self.message


# --- Metering errors -------------------------------------------------------


@dataclass(frozen=True)
class PricingConfigurationError(PlatformError):
    """No price was defined for a model call.

    Recorded token counts are preserved even though cost cannot be computed
    (Requirement 4.6). ``model_id`` identifies the model whose price is
    missing.
    """

    model_id: str = ""


@dataclass(frozen=True)
class TokenMeteringError(PlatformError):
    """An LLM response was missing an input or output token count.

    No cost is computed or recorded for the affected call (Requirement 4.7).
    """

    pipeline_id: str = ""
    query_id: str = ""


# --- Governance errors (fail-closed) --------------------------------------


@dataclass(frozen=True)
class GovernanceError(PlatformError):
    """A Data_Record could not be tagged and is excluded from model context.

    ``record_id`` identifies the affected Data_Record (Requirement 6.2).
    """

    record_id: str = ""


__all__ = [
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
