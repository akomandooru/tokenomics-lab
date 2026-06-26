"""Orchestrator: the use-case-agnostic step sequencer of the Platform_Core.

The Orchestrator sequences generic processing steps and drives a registered
use-case plugin through the generic ``prepare -> run -> evaluate`` contract. It
is the layer that ties everything together *without* knowing what workload is
running: it never inspects or interprets the semantic content flowing through
it (Requirement 2.5).

Three ideas anchor this module:

* **A uniform node contract (2.5).** Every processing step is a :class:`Node`
  exposing exactly one operation, ``process(NodeContext) -> NodeContext``. The
  same input/output contract holds regardless of the use case, so the core can
  sequence steps it knows nothing about.

* **An opaque carrier.** :class:`NodeContext` is a frozen, use-case-neutral
  container around an opaque ``payload`` mapping. The core threads the context
  from one step to the next but never reads a use-case-specific key out of it;
  the payload's meaning belongs entirely to the plugin that produced it.

* **A hard core boundary (2.6, 2.7).** Use-case-specific behavior lives in
  plugins, never in the core. A plugin may interact with the core only through
  the generic node contract and the three plugin operations. Any attempt to
  inject use-case-specific behavior into the core's node sequence is rejected
  with a typed :class:`~tokenomics_lab.shared.errors.CoreBoundaryViolationError`
  (Requirement 2.7).

Boundary notes:

* Use-case-neutral by construction: nothing here names a RAG/use-case concept
  (no "retrieval", "chunk", "rerank", "query-document"); the boundary guard
  below treats those very terms as forbidden when they appear on a step that is
  being introduced into the core.
* The plugin contract (the ``UseCasePlugin`` interface, registration, and
  plugin-validation/operation errors) is owned by a separate layer. To stay
  decoupled, the Orchestrator depends only on a minimal *structural*
  expectation -- an object that exposes callable ``prepare``, ``run``, and
  ``evaluate`` -- and never imports a concrete plugin type.
* Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    Any,
    Iterable,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

from tokenomics_lab.shared.errors import CoreBoundaryViolationError
from tokenomics_lab.shared.results import Err, Ok, Result

# ---------------------------------------------------------------------------
# Core boundary vocabulary (Requirements 2.6, 2.7)
# ---------------------------------------------------------------------------
#
# The core exposes no use-case-specific vocabulary. These are the terms that
# mark a processing step as use-case-specific: if a step being introduced into
# the core's node sequence names any of them (in its type name or a public
# member), it is attempting to push workload-specific behavior into the core
# and is rejected. The list intentionally centers on the Retrieval-Augmented
# Generation and agentic vocabulary the requirements call out; it is a single,
# extendable source of truth so new use cases can add their markers here
# without touching the guard logic.

#: Whole-word identifier tokens that are use-case-specific and therefore
#: forbidden on anything introduced into the core.
USE_CASE_SPECIFIC_TERMS: frozenset = frozenset(
    {
        "retrieval",
        "retrieve",
        "retriever",
        "chunk",
        "chunks",
        "chunking",
        "rerank",
        "reranker",
        "reranking",
        "rag",
        "agentic",
    }
)

#: Compound phrases that are use-case-specific but do not survive tokenization
#: into a single forbidden token (e.g. "query-document"). Checked against the
#: separator-stripped, lowercased identifier so generic tokens like "query" and
#: "document" on their own are not falsely flagged.
USE_CASE_SPECIFIC_COMPOUNDS: frozenset = frozenset({"querydocument"})

#: Attribute name a step may set truthy to explicitly declare that it carries
#: use-case-specific behavior. Such a step is, by its own admission, not
#: generic and is rejected from the core.
CORE_USE_CASE_MARKER: str = "__use_case_specific__"

#: Generic operation names that are always permitted on core-facing objects.
_GENERIC_OPERATIONS: frozenset = frozenset({"process", "prepare", "run", "evaluate"})

# Split an identifier into lowercase word tokens, honoring snake_case,
# kebab-case, and camelCase boundaries (e.g. "RetrievalNode" -> retrieval, node).
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM_RE = re.compile(r"[^0-9a-zA-Z]+")


def _identifier_tokens(name: str) -> Tuple[str, ...]:
    """Tokenize ``name`` into lowercase word units for boundary checks."""
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", name)
    spaced = _NON_ALNUM_RE.sub(" ", spaced)
    return tuple(token.lower() for token in spaced.split() if token)


def _use_case_terms_in(name: str) -> set:
    """Return the use-case-specific terms an identifier ``name`` exposes.

    Matching is whole-token (so ``storage`` does not match ``rag``) plus an
    explicit compound-phrase check on the separator-stripped identifier (so
    ``query_document`` matches even though ``query`` and ``document`` are each
    generic).
    """
    tokens = _identifier_tokens(name)
    found = {token for token in tokens if token in USE_CASE_SPECIFIC_TERMS}
    collapsed = "".join(tokens)
    for compound in USE_CASE_SPECIFIC_COMPOUNDS:
        if compound in collapsed:
            found.add(compound)
    return found


def assert_core_boundary(
    entity: Any, entity_name: Optional[str] = None
) -> Result[None, CoreBoundaryViolationError]:
    """Check that ``entity`` may be introduced into the Platform_Core.

    This is the concrete, testable mechanism enforcing Requirement 2.7. An
    object is rejected when it tries to bring use-case-specific behavior into
    the core, detected two ways:

    1. **Explicit marker.** The object sets :data:`CORE_USE_CASE_MARKER`
       truthy, declaring itself use-case-specific.
    2. **Use-case vocabulary.** The object's type name or any of its public
       members (other than the generic operation names) names a
       use-case-specific term from :data:`USE_CASE_SPECIFIC_TERMS` or
       :data:`USE_CASE_SPECIFIC_COMPOUNDS`.

    The check is deliberately conservative and structural; it inspects only the
    surface the core would touch, never the object's internal logic. Plugins
    are free to use whatever vocabulary they like internally -- this guard
    governs what is allowed to enter the core's generic node sequence.

    Args:
        entity: The object (typically a :class:`Node`) being introduced into
            the core.
        entity_name: Optional human-readable name for error messages; defaults
            to the entity's type name.

    Returns:
        ``Ok(None)`` when the entity is use-case-neutral and may be admitted, or
        ``Err(CoreBoundaryViolationError)`` identifying the offending entity
        otherwise.
    """
    name = entity_name or type(entity).__name__

    if getattr(entity, CORE_USE_CASE_MARKER, False):
        return Err(
            CoreBoundaryViolationError(
                message=(
                    f"'{name}' declares use-case-specific behavior and cannot be "
                    "introduced into the Platform_Core; keep workload-specific "
                    "behavior inside a Use_Case_Plugin."
                ),
                offending_entity=name,
            )
        )

    offending: set = set()
    offending |= _use_case_terms_in(type(entity).__name__)
    if entity_name:
        offending |= _use_case_terms_in(entity_name)
    for attr in dir(entity):
        if attr.startswith("_") or attr in _GENERIC_OPERATIONS:
            continue
        offending |= _use_case_terms_in(attr)

    if offending:
        terms = ", ".join(sorted(offending))
        return Err(
            CoreBoundaryViolationError(
                message=(
                    f"'{name}' exposes use-case-specific vocabulary ({terms}) and "
                    "cannot be introduced into the Platform_Core; the core exposes "
                    "no use-case-specific terms. Move this behavior into a "
                    "Use_Case_Plugin behind prepare/run/evaluate."
                ),
                offending_entity=name,
            )
        )

    return Ok(None)


# ---------------------------------------------------------------------------
# NodeContext: the opaque, use-case-neutral carrier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeContext:
    """An immutable, use-case-neutral carrier threaded between processing steps.

    ``NodeContext`` wraps an opaque ``payload`` mapping. The core moves the
    context from one :class:`Node` to the next and into the plugin operations,
    but never interprets the payload's contents: the keys and values mean
    whatever the producing plugin intends and nothing to the core
    (Requirement 2.5). Treating the payload as opaque is what keeps the
    Orchestrator independent of any use case.

    The context is immutable: the stored payload is wrapped in a read-only view,
    and the :meth:`with_value` / :meth:`with_payload` helpers return new
    contexts rather than mutating in place. This makes a step's effect a pure
    function of its input context, which preserves Mock-path determinism.

    Attributes:
        payload: An opaque, read-only mapping of string keys to arbitrary
            values. Defaults to empty.
    """

    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Wrap the payload in a read-only view so the carrier is effectively
        # immutable without copying values the core must not interpret.
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    def get(self, key: str, default: Any = None) -> Any:
        """Return the opaque value stored under ``key``, or ``default``.

        This is a neutral accessor: the core offers it for plugins to read back
        their own values; the core itself never calls it with a
        use-case-specific key.
        """
        return self.payload.get(key, default)

    def keys(self) -> Tuple[str, ...]:
        """Return the payload keys, in insertion order."""
        return tuple(self.payload.keys())

    def with_value(self, key: str, value: Any) -> "NodeContext":
        """Return a new context with ``key`` set to ``value``.

        The current context is left unchanged.
        """
        updated = dict(self.payload)
        updated[key] = value
        return NodeContext(payload=updated)

    def with_payload(self, payload: Mapping[str, Any]) -> "NodeContext":
        """Return a new context whose payload is merged with ``payload``.

        Keys in ``payload`` overwrite existing keys; the current context is left
        unchanged.
        """
        merged = dict(self.payload)
        merged.update(payload)
        return NodeContext(payload=merged)


# ---------------------------------------------------------------------------
# Node: the uniform processing-step contract (Requirement 2.5)
# ---------------------------------------------------------------------------


@runtime_checkable
class Node(Protocol):
    """A generic processing step with a uniform input/output contract.

    Every step in the core, regardless of the use case, exposes exactly this
    one operation. Because the contract is uniform, the Orchestrator can
    sequence an arbitrary chain of nodes without knowing what any of them does
    (Requirement 2.5).

    Conformance is structural: any object providing a compatible ``process``
    method is a ``Node``.
    """

    def process(self, ctx: NodeContext) -> NodeContext:
        """Transform an input context into an output context."""
        ...


@dataclass(frozen=True)
class FunctionNode:
    """A :class:`Node` adapter around a plain ``NodeContext -> NodeContext`` callable.

    Convenience for composing a step from a function without declaring a class.
    The wrapped callable must honor the node contract (accept a
    :class:`NodeContext`, return a :class:`NodeContext`). The adapter exposes
    only the generic ``process`` operation, so it remains use-case-neutral.

    Attributes:
        fn: The callable implementing the step's transformation.
    """

    fn: Any

    def process(self, ctx: NodeContext) -> NodeContext:
        return self.fn(ctx)


# ---------------------------------------------------------------------------
# Structural plugin expectation (decoupled from the concrete plugin type)
# ---------------------------------------------------------------------------


@runtime_checkable
class _SupportsUseCaseOperations(Protocol):
    """The minimal structural contract the Orchestrator needs from a plugin.

    The Orchestrator drives a use-case plugin purely through the three generic
    operations ``prepare``, ``run``, and ``evaluate`` (Requirements 3.2, 3.7),
    threading a :class:`NodeContext` through each. This private protocol
    captures exactly that expectation so the core stays decoupled from the
    concrete ``UseCasePlugin`` interface, registration, and plugin-error types,
    which are owned by the plugin layer. The Orchestrator never accesses any
    plugin behavior beyond these three operations.
    """

    def prepare(self, ctx: NodeContext) -> NodeContext: ...

    def run(self, ctx: NodeContext) -> NodeContext: ...

    def evaluate(self, ctx: NodeContext) -> NodeContext: ...


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """Sequences generic nodes and drives a plugin via prepare -> run -> evaluate.

    The Orchestrator holds an ordered sequence of generic :class:`Node` steps
    and, on :meth:`run`, threads a :class:`NodeContext` first through the
    plugin's ``prepare``, then through every registered node in order, then
    through the plugin's ``run`` and ``evaluate`` (Requirements 2.5, 3.7). It
    interprets none of the content it threads.

    Core boundary enforcement (Requirement 2.7): only use-case-neutral nodes may
    be sequenced inside the core. :meth:`register_node` validates a node with
    :func:`assert_core_boundary` and refuses to add a use-case-specific one,
    returning a typed :class:`CoreBoundaryViolationError`; :meth:`run`
    re-validates the whole sequence as a defensive backstop and returns the same
    typed error rather than executing. The plugin itself is *not* boundary
    checked -- it is expected to be use-case-specific and is reached only
    through the three generic operations, so it introduces no use-case behavior
    into the core.
    """

    def __init__(self) -> None:
        """Create an Orchestrator with an empty node sequence.

        Add steps with :meth:`register_node`, which enforces the core boundary
        before admitting each node.
        """
        self._nodes: list = []

    @property
    def nodes(self) -> Tuple[Node, ...]:
        """An immutable snapshot of the registered node sequence, in order."""
        return tuple(self._nodes)

    def register_node(
        self, node: Node, node_name: Optional[str] = None
    ) -> Result[None, CoreBoundaryViolationError]:
        """Register a generic node into the core's processing sequence.

        The node is admitted only if it is use-case-neutral. A node that
        declares or names use-case-specific behavior is rejected and *not*
        added, honoring the rule that workload-specific behavior must live in a
        plugin rather than the core (Requirements 2.6, 2.7).

        Args:
            node: The generic processing step to add.
            node_name: Optional name used in a rejection message; defaults to
                the node's type name.

        Returns:
            ``Ok(None)`` when the node is admitted, or
            ``Err(CoreBoundaryViolationError)`` identifying the offending node
            when it is rejected (in which case the node is not added).
        """
        guard = assert_core_boundary(node, node_name)
        if guard.is_err:
            return guard
        self._nodes.append(node)
        return Ok(None)

    def run(
        self, plugin: "_SupportsUseCaseOperations", ctx: NodeContext
    ) -> Result[NodeContext, CoreBoundaryViolationError]:
        """Drive ``plugin`` over ``ctx``, sequencing the registered nodes.

        Execution order (Requirements 2.5, 3.7):

        1. ``ctx = plugin.prepare(ctx)``
        2. for each registered node, in order: ``ctx = node.process(ctx)``
        3. ``ctx = plugin.run(ctx)``
        4. ``ctx = plugin.evaluate(ctx)``

        Every step receives and returns a :class:`NodeContext`; the Orchestrator
        threads the carrier through without interpreting its contents.

        Before executing, every registered node is re-validated against the core
        boundary. If any node is use-case-specific, the run is rejected before
        invoking the plugin and an ``Err`` carrying a
        :class:`CoreBoundaryViolationError` is returned (Requirement 2.7).

        The plugin is assumed to satisfy the generic three-operation contract;
        validating that a registered plugin implements ``prepare``, ``run``, and
        ``evaluate`` (Requirement 3.6) is the responsibility of the plugin
        registration layer. The Orchestrator invokes only those three operations
        and nothing else (Requirement 3.2).

        Args:
            plugin: An object exposing callable ``prepare``, ``run``, and
                ``evaluate``, each ``NodeContext -> NodeContext``.
            ctx: The initial, opaque context to thread through the pipeline.

        Returns:
            ``Ok(NodeContext)`` carrying the final context after ``evaluate``,
            or ``Err(CoreBoundaryViolationError)`` if a registered node violates
            the core boundary.
        """
        # Defensive backstop: enforce the core boundary across the whole
        # sequence before any execution begins (fail-closed).
        for node in self._nodes:
            guard = assert_core_boundary(node)
            if guard.is_err:
                return guard

        # Drive the plugin through the generic contract, threading the opaque
        # context. The core never reads the payload's use-case meaning.
        ctx = plugin.prepare(ctx)
        for node in self._nodes:
            ctx = node.process(ctx)
        ctx = plugin.run(ctx)
        ctx = plugin.evaluate(ctx)
        return Ok(ctx)


__all__ = [
    "USE_CASE_SPECIFIC_TERMS",
    "USE_CASE_SPECIFIC_COMPOUNDS",
    "CORE_USE_CASE_MARKER",
    "assert_core_boundary",
    "NodeContext",
    "Node",
    "FunctionNode",
    "Orchestrator",
]
