"""The generic Use_Case_Interface and plugin registry.

This module defines the single contract every workload plugs into: the
``UseCasePlugin`` protocol with exactly three operations -- ``prepare``,
``run``, and ``evaluate``. The platform invokes a plugin solely through these
three operations, always in the order ``prepare -> run -> evaluate``
(Requirements 3.1, 3.2, 3.7). New use cases (RAG, agentic, classification, ...)
implement this contract and plug in with zero changes to the Platform_Core
(Requirement 3.3).

The contract is deliberately use-case-neutral. ``PluginContext`` and
``EvaluationResult`` are generic carriers that hold arbitrary workload state in
their ``values`` mapping; no field name here mentions a specific use case, so
RAG-specific vocabulary stays inside plugins rather than leaking into the core
(Requirement 2.6).

``PluginRegistry`` validates registration and drives execution:

* Registration checks that a component implements all three operations and
  rejects (without adding) any component missing one or more, returning a
  :class:`PluginValidationError` that names the missing operations
  (Requirement 3.6).
* Execution invokes ``prepare -> run -> evaluate`` in order. An error from any
  operation halts only that plugin and returns a :class:`PluginOperationError`
  identifying the failed operation, while leaving every other registered
  plugin unaffected (Requirements 3.7, 3.8).

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Protocol, Tuple, runtime_checkable

from tokenomics_lab.shared.errors import (
    PluginOperationError,
    PluginValidationError,
)
from tokenomics_lab.shared.results import Err, Ok, Result

# The Use_Case_Interface defines exactly three operations (Requirement 3.1).
# These are the only operations the platform invokes on a plugin
# (Requirement 3.2), and they are always invoked in this order
# (Requirement 3.7).
REQUIRED_OPERATIONS: Tuple[str, str, str] = ("prepare", "run", "evaluate")


# --- Generic context and result carriers ----------------------------------


@dataclass(frozen=True)
class PluginContext:
    """A use-case-neutral carrier threaded through the three operations.

    The same context type flows ``prepare -> run -> evaluate``; each operation
    receives a context and returns a (typically enriched) context. Workload
    state lives in ``values`` so the contract itself stays generic and exposes
    no use-case-specific vocabulary (Requirement 2.6).

    Attributes:
        pipeline_id: The pipeline this invocation is attributed to. Optional;
            empty when not pipeline-scoped.
        query_id: The query this invocation is attributed to. Optional; empty
            when not query-scoped.
        values: Arbitrary string-keyed state carried between operations. A
            plugin reads what earlier operations produced and adds its own.
    """

    pipeline_id: str = ""
    query_id: str = ""
    values: Mapping[str, Any] = field(default_factory=dict)

    def with_values(self, **updates: Any) -> "PluginContext":
        """Return a new context with ``updates`` merged into ``values``.

        The receiver is left unchanged; this supports the immutable, value-
        oriented style used across the platform's data models.
        """
        merged: Dict[str, Any] = dict(self.values)
        merged.update(updates)
        return replace(self, values=merged)


@dataclass(frozen=True)
class EvaluationResult:
    """The outcome produced by a plugin's ``evaluate`` operation.

    Like :class:`PluginContext`, this is a generic carrier: it holds evaluation
    outputs in ``values`` without committing the contract to any single use
    case's metric vocabulary.

    Attributes:
        plugin_id: Identifier of the plugin that produced this result.
        values: Arbitrary string-keyed evaluation outputs (e.g. per-query
            classifications, scores). Interpreted by the caller, not by the
            interface.
    """

    plugin_id: str = ""
    values: Mapping[str, Any] = field(default_factory=dict)


# --- The generic plugin contract -------------------------------------------


@runtime_checkable
class UseCasePlugin(Protocol):
    """The generic Use_Case_Interface: exactly ``prepare``, ``run``, ``evaluate``.

    A conforming component implements all three operations. ``prepare`` and
    ``run`` transform and return a :class:`PluginContext`; ``evaluate``
    consumes the final context and returns an :class:`EvaluationResult`. The
    platform invokes a plugin only through these operations (Requirement 3.2)
    and always in the order ``prepare -> run -> evaluate`` (Requirement 3.7).

    Being ``runtime_checkable`` allows ``isinstance`` checks for the presence
    of the three methods; :class:`PluginRegistry` additionally reports which
    specific operations are missing when a component does not conform.
    """

    def prepare(self, ctx: PluginContext) -> PluginContext:
        """Set up workload state; return the prepared context."""
        ...

    def run(self, ctx: PluginContext) -> PluginContext:
        """Execute the workload; return the resulting context."""
        ...

    def evaluate(self, ctx: PluginContext) -> EvaluationResult:
        """Score/assess the run; return the evaluation result."""
        ...


def find_missing_operations(component: Any) -> Tuple[str, ...]:
    """Return the required operations a component fails to implement.

    An operation counts as implemented only when the attribute exists and is
    callable. The returned tuple preserves the canonical
    ``prepare -> run -> evaluate`` order and is empty when the component
    satisfies the full contract.
    """
    return tuple(
        op for op in REQUIRED_OPERATIONS if not callable(getattr(component, op, None))
    )


# --- Registration and execution -------------------------------------------


class PluginRegistry:
    """Validates plugin registration and drives plugin execution.

    Registration enforces the Use_Case_Interface: a component is added only if
    it implements all three operations, and is otherwise rejected with a
    :class:`PluginValidationError` naming the missing operations
    (Requirement 3.6). Execution invokes the operations in order and isolates
    failures to the failing plugin (Requirements 3.7, 3.8).
    """

    def __init__(self) -> None:
        # Maps a plugin id to a validated, conforming UseCasePlugin. A
        # component only enters this map after passing registration validation,
        # so every entry is guaranteed to implement all three operations.
        self._plugins: Dict[str, UseCasePlugin] = {}

    # -- Registration -------------------------------------------------------

    def register(
        self, plugin_id: str, component: Any
    ) -> Result[str, PluginValidationError]:
        """Register ``component`` under ``plugin_id`` after validating it.

        Validates that the component implements all three operations
        (``prepare``, ``run``, ``evaluate``). On success the component is added
        to the set of available plugins and ``Ok(plugin_id)`` is returned. If
        any operation is missing, the component is **not** added and an
        ``Err`` carrying a :class:`PluginValidationError` that names the
        missing operations is returned (Requirement 3.6).
        """
        missing = find_missing_operations(component)
        if missing:
            return Err(
                PluginValidationError(
                    message=(
                        f"Component '{plugin_id}' does not implement the "
                        "Use_Case_Interface; missing operations: "
                        f"{', '.join(missing)}"
                    ),
                    missing_operations=missing,
                )
            )
        # Validated: safe to add to the set of available plugins.
        self._plugins[plugin_id] = component
        return Ok(plugin_id)

    def is_registered(self, plugin_id: str) -> bool:
        """Return whether a plugin is registered under ``plugin_id``."""
        return plugin_id in self._plugins

    def registered_ids(self) -> Tuple[str, ...]:
        """Return the ids of all registered plugins in registration order."""
        return tuple(self._plugins.keys())

    # -- Execution ----------------------------------------------------------

    def execute(
        self, plugin_id: str, ctx: PluginContext
    ) -> Result[EvaluationResult, PluginOperationError]:
        """Run one registered plugin via ``prepare -> run -> evaluate``.

        Invokes the three operations strictly in order, threading the
        :class:`PluginContext` from one to the next (Requirement 3.7). If any
        operation raises, execution of this plugin halts immediately and an
        ``Err`` carrying a :class:`PluginOperationError` that identifies the
        failed operation is returned (Requirement 3.8). Because the failure is
        captured and returned rather than propagated, other registered plugins
        are unaffected.

        Raises:
            KeyError: If ``plugin_id`` is not registered. This is a caller
                precondition violation (ask for a plugin that exists), distinct
                from an operation failing during execution.
        """
        if plugin_id not in self._plugins:
            raise KeyError(f"No plugin registered under id '{plugin_id}'")

        plugin = self._plugins[plugin_id]

        # prepare -> run -> evaluate, in that exact order. Each step is guarded
        # so a failure halts only this plugin and names the failed operation.
        prepared = self._invoke_context_op(plugin, "prepare", plugin_id, ctx)
        if prepared.is_err:
            return prepared  # type: ignore[return-value]

        ran = self._invoke_context_op(
            plugin, "run", plugin_id, prepared.unwrap()
        )
        if ran.is_err:
            return ran  # type: ignore[return-value]

        try:
            result = plugin.evaluate(ran.unwrap())
        except Exception as exc:  # noqa: BLE001 - converted to a typed error
            return Err(self._operation_error(plugin_id, "evaluate", exc))
        return Ok(result)

    def execute_all(
        self, ctx: PluginContext
    ) -> Dict[str, Result[EvaluationResult, PluginOperationError]]:
        """Execute every registered plugin independently.

        Each plugin runs in isolation: a failing operation in one plugin yields
        an ``Err`` for that plugin only and never prevents the others from
        running (Requirement 3.8). Returns a mapping of plugin id to its
        individual :class:`Result`.
        """
        return {
            plugin_id: self.execute(plugin_id, ctx)
            for plugin_id in self._plugins
        }

    # -- Internal helpers ---------------------------------------------------

    def _invoke_context_op(
        self,
        plugin: UseCasePlugin,
        operation: str,
        plugin_id: str,
        ctx: PluginContext,
    ) -> Result[PluginContext, PluginOperationError]:
        """Invoke a context-returning operation, converting failure to an error."""
        op = getattr(plugin, operation)
        try:
            return Ok(op(ctx))
        except Exception as exc:  # noqa: BLE001 - converted to a typed error
            return Err(self._operation_error(plugin_id, operation, exc))

    @staticmethod
    def _operation_error(
        plugin_id: str, operation: str, exc: Exception
    ) -> PluginOperationError:
        """Build a typed operation error identifying the failed operation."""
        return PluginOperationError(
            message=(
                f"Plugin '{plugin_id}' failed during '{operation}': {exc}"
            ),
            plugin_id=plugin_id,
            operation=operation,
        )


__all__ = [
    "REQUIRED_OPERATIONS",
    "PluginContext",
    "EvaluationResult",
    "UseCasePlugin",
    "PluginRegistry",
    "find_missing_operations",
]
