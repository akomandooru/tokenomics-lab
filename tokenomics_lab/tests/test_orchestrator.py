"""Unit tests for the Orchestrator and the core boundary guard.

These example-based tests exercise the two behaviors task 8.2 calls out:

* **Uniform node contract (Requirement 2.5).** Every processing step shares the
  same ``process(NodeContext) -> NodeContext`` contract, and a sequence of nodes
  transforms an opaque context. ``Orchestrator.run`` threads the carrier through
  the plugin and nodes in exactly one order: ``prepare`` first, then each
  registered node in registration order, then ``run``, then ``evaluate``.

* **Core boundary violation is rejected (Requirement 2.7).** A node that names
  use-case-specific vocabulary (e.g. a ``RetrievalNode``) or explicitly declares
  itself use-case-specific via the ``__use_case_specific__`` marker is refused by
  ``register_node`` with an ``Err(CoreBoundaryViolationError)`` and is not added,
  while a use-case-neutral node is admitted with ``Ok``. ``run`` re-validates the
  whole sequence as a fail-closed backstop.

They use only the standard-library ``unittest`` framework and run fully offline.
"""

import unittest

from tokenomics_lab.core.orchestrator import (
    CORE_USE_CASE_MARKER,
    FunctionNode,
    Node,
    NodeContext,
    Orchestrator,
    assert_core_boundary,
)
from tokenomics_lab.shared.errors import CoreBoundaryViolationError
from tokenomics_lab.shared.results import Err, Ok


def _appender(label):
    """Return a NodeContext->NodeContext callable that records ``label``.

    Each step reads the opaque ``trace`` tuple from the context and returns a
    new context with ``label`` appended, so the final trace witnesses the exact
    order in which steps ran. The core never interprets this payload; the test
    owns its meaning, mirroring how a plugin owns its payload's meaning.
    """

    def _process(ctx):
        trace = ctx.get("trace", ())
        return ctx.with_value("trace", trace + (label,))

    return _process


class _RecordingPlugin:
    """A minimal structural plugin: prepare/run/evaluate each record a marker.

    It satisfies only the generic three-operation contract the Orchestrator
    depends on; it is deliberately not a registered core node.
    """

    def prepare(self, ctx):
        return _appender("prepare")(ctx)

    def run(self, ctx):
        return _appender("run")(ctx)

    def evaluate(self, ctx):
        return _appender("evaluate")(ctx)


# A node whose type name carries use-case-specific vocabulary ("retrieval").
class RetrievalNode:
    def process(self, ctx):  # pragma: no cover - never executed (rejected)
        return ctx


# A use-case-neutral node whose name names nothing workload-specific.
class StorageNode:
    def __init__(self):
        self.calls = 0

    def process(self, ctx):
        self.calls += 1
        return ctx.with_value("storage_seen", True)


# A neutral-named node that nonetheless declares itself use-case-specific.
class DeclaredSpecificNode:
    __use_case_specific__ = True

    def process(self, ctx):  # pragma: no cover - never executed (rejected)
        return ctx


class TestNodeContext(unittest.TestCase):
    """The opaque carrier is immutable and threads values without mutation."""

    def test_with_value_returns_new_context_and_leaves_original_unchanged(self):
        original = NodeContext()
        updated = original.with_value("k", 1)

        self.assertEqual(updated.get("k"), 1)
        # Original is untouched: a step's effect is a pure function of its input.
        self.assertEqual(original.keys(), ())
        self.assertIsNone(original.get("k"))

    def test_with_payload_merges_and_overwrites(self):
        ctx = NodeContext(payload={"a": 1, "b": 2})
        merged = ctx.with_payload({"b": 20, "c": 3})

        self.assertEqual(merged.get("a"), 1)
        self.assertEqual(merged.get("b"), 20)
        self.assertEqual(merged.get("c"), 3)
        # Source context is unchanged.
        self.assertEqual(ctx.get("b"), 2)
        self.assertIsNone(ctx.get("c"))

    def test_keys_preserve_insertion_order(self):
        ctx = NodeContext().with_value("first", 1).with_value("second", 2)
        self.assertEqual(ctx.keys(), ("first", "second"))

    def test_get_returns_default_for_missing_key(self):
        self.assertEqual(NodeContext().get("missing", "fallback"), "fallback")


class TestUniformNodeContract(unittest.TestCase):
    """A node sequence transforms the context with a uniform contract (2.5)."""

    def test_function_node_conforms_to_node_protocol(self):
        node = FunctionNode(_appender("x"))
        # Conformance is structural via the runtime-checkable Protocol.
        self.assertIsInstance(node, Node)
        self.assertIsInstance(StorageNode(), Node)

    def test_function_node_process_transforms_context(self):
        node = FunctionNode(_appender("only"))
        out = node.process(NodeContext())
        self.assertEqual(out.get("trace"), ("only",))

    def test_registered_nodes_transform_the_context_in_order(self):
        orch = Orchestrator()
        self.assertIsInstance(
            orch.register_node(FunctionNode(_appender("node1"))), Ok
        )
        self.assertIsInstance(
            orch.register_node(FunctionNode(_appender("node2"))), Ok
        )

        result = orch.run(_RecordingPlugin(), NodeContext())

        self.assertIsInstance(result, Ok)
        final = result.unwrap()
        self.assertIsInstance(final, NodeContext)
        # prepare -> each node in registration order -> run -> evaluate (2.5).
        self.assertEqual(
            final.get("trace"),
            ("prepare", "node1", "node2", "run", "evaluate"),
        )

    def test_run_with_no_nodes_threads_plugin_only(self):
        orch = Orchestrator()
        result = orch.run(_RecordingPlugin(), NodeContext())

        self.assertIsInstance(result, Ok)
        self.assertEqual(
            result.unwrap().get("trace"), ("prepare", "run", "evaluate")
        )

    def test_run_invokes_each_node_exactly_once(self):
        orch = Orchestrator()
        node = StorageNode()
        orch.register_node(node)

        result = orch.run(_RecordingPlugin(), NodeContext())

        self.assertIsInstance(result, Ok)
        self.assertEqual(node.calls, 1)
        self.assertTrue(result.unwrap().get("storage_seen"))

    def test_nodes_snapshot_reflects_registration_order(self):
        orch = Orchestrator()
        n1 = FunctionNode(_appender("a"))
        n2 = FunctionNode(_appender("b"))
        orch.register_node(n1)
        orch.register_node(n2)

        self.assertEqual(orch.nodes, (n1, n2))


class TestCoreBoundaryRejection(unittest.TestCase):
    """Use-case-specific behavior is refused at the core boundary (2.7)."""

    def test_register_rejects_node_named_for_a_use_case_term(self):
        orch = Orchestrator()
        result = orch.register_node(RetrievalNode())

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, CoreBoundaryViolationError)
        self.assertEqual(result.error.offending_entity, "RetrievalNode")
        # Rejected nodes are not added to the sequence.
        self.assertEqual(orch.nodes, ())

    def test_register_rejects_node_declaring_use_case_marker(self):
        orch = Orchestrator()
        result = orch.register_node(DeclaredSpecificNode())

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, CoreBoundaryViolationError)
        self.assertEqual(orch.nodes, ())

    def test_register_admits_use_case_neutral_node(self):
        orch = Orchestrator()
        result = orch.register_node(StorageNode())

        self.assertIsInstance(result, Ok)
        self.assertEqual(len(orch.nodes), 1)

    def test_register_admits_neutral_function_node(self):
        orch = Orchestrator()
        result = orch.register_node(FunctionNode(_appender("neutral")))
        self.assertIsInstance(result, Ok)

    def test_assert_core_boundary_flags_use_case_vocabulary(self):
        # Whole-token matching: "retrieval" is flagged...
        rejected = assert_core_boundary(RetrievalNode())
        self.assertIsInstance(rejected, Err)
        self.assertIn("retrieval", rejected.error.message)

    def test_assert_core_boundary_does_not_flag_generic_token(self):
        # ...while a generic name like "Storage" is admitted (no "rag" substring
        # false-positive on whole-token matching).
        self.assertIsInstance(assert_core_boundary(StorageNode()), Ok)

    def test_assert_core_boundary_uses_entity_name_override(self):
        neutral = FunctionNode(_appender("x"))
        result = assert_core_boundary(neutral, entity_name="ChunkingNode")

        self.assertIsInstance(result, Err)
        self.assertEqual(result.error.offending_entity, "ChunkingNode")

    def test_run_backstop_rejects_use_case_node_injected_post_registration(self):
        # Fail-closed: run re-validates the whole sequence before executing, so
        # a node that bypassed register_node is still refused and the plugin is
        # never invoked.
        orch = Orchestrator()
        orch._nodes.append(RetrievalNode())

        result = orch.run(_RecordingPlugin(), NodeContext())

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, CoreBoundaryViolationError)


if __name__ == "__main__":
    unittest.main()
