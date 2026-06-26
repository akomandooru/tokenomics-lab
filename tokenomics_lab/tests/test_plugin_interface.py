"""Unit tests for plugin registration and execution order.

These example-based tests exercise the generic Use_Case_Interface and the
``PluginRegistry`` that validates registration and drives execution. They cover
the three behaviors called out in the design and Requirement 3:

* Registration validation: a component missing one or more of the three
  operations (``prepare``, ``run``, ``evaluate``) is rejected, is NOT added to
  the set of available plugins, and a ``PluginValidationError`` naming the
  missing operations is returned (Requirement 3.6).
* Execution order: ``execute`` invokes ``prepare`` first, then ``run``, then
  ``evaluate``, in that exact order (Requirement 3.7).
* Per-plugin failure isolation: when one plugin's operation fails, that plugin
  returns ``Err(PluginOperationError)`` identifying the failed operation while
  every other registered plugin runs unaffected (Requirement 3.8).

Standard-library ``unittest`` only; the suite runs fully offline.
"""

import unittest

from tokenomics_lab.plugins.interface import (
    REQUIRED_OPERATIONS,
    EvaluationResult,
    PluginContext,
    PluginRegistry,
    UseCasePlugin,
    find_missing_operations,
)
from tokenomics_lab.shared.errors import (
    PluginOperationError,
    PluginValidationError,
)
from tokenomics_lab.shared.results import Err, Ok


# --- Test plugin doubles ---------------------------------------------------


class RecordingPlugin:
    """A conforming plugin that records the order its operations are called.

    Each operation appends its own name to a shared ``calls`` list and also
    threads a marker through the ``PluginContext.values`` so order can be
    asserted from either the external log or the context itself.
    """

    def __init__(self, plugin_id="recorder", calls=None):
        self.plugin_id = plugin_id
        self.calls = calls if calls is not None else []

    def prepare(self, ctx: PluginContext) -> PluginContext:
        self.calls.append("prepare")
        return ctx.with_values(prepared=True, order=("prepare",))

    def run(self, ctx: PluginContext) -> PluginContext:
        self.calls.append("run")
        prior = ctx.values.get("order", ())
        return ctx.with_values(ran=True, order=prior + ("run",))

    def evaluate(self, ctx: PluginContext) -> EvaluationResult:
        self.calls.append("evaluate")
        prior = ctx.values.get("order", ())
        return EvaluationResult(
            plugin_id=self.plugin_id,
            values={"order": prior + ("evaluate",), "context_values": dict(ctx.values)},
        )


class BoomRunPlugin:
    """A conforming plugin whose ``run`` operation raises."""

    def __init__(self, plugin_id="boom"):
        self.plugin_id = plugin_id
        self.evaluated = False

    def prepare(self, ctx: PluginContext) -> PluginContext:
        return ctx.with_values(prepared=True)

    def run(self, ctx: PluginContext) -> PluginContext:
        raise RuntimeError("run blew up")

    def evaluate(self, ctx: PluginContext) -> EvaluationResult:
        # Should never be reached: run halts execution first.
        self.evaluated = True
        return EvaluationResult(plugin_id=self.plugin_id)


class GoodPlugin:
    """A minimal conforming plugin that succeeds through all three operations."""

    def __init__(self, plugin_id="good"):
        self.plugin_id = plugin_id

    def prepare(self, ctx: PluginContext) -> PluginContext:
        return ctx.with_values(prepared=True)

    def run(self, ctx: PluginContext) -> PluginContext:
        return ctx.with_values(ran=True)

    def evaluate(self, ctx: PluginContext) -> EvaluationResult:
        return EvaluationResult(plugin_id=self.plugin_id, values={"ok": True})


class MissingEvaluatePlugin:
    """A non-conforming component: implements prepare and run but not evaluate."""

    def prepare(self, ctx: PluginContext) -> PluginContext:
        return ctx

    def run(self, ctx: PluginContext) -> PluginContext:
        return ctx


class OnlyPreparePlugin:
    """A non-conforming component implementing only ``prepare``."""

    def prepare(self, ctx: PluginContext) -> PluginContext:
        return ctx


# --- Registration validation (Requirement 3.6) ----------------------------


class TestRegistrationValidation(unittest.TestCase):
    """Missing-operation components are rejected and not added (3.6)."""

    def test_conforming_plugin_registers_ok(self):
        registry = PluginRegistry()
        result = registry.register("good", GoodPlugin())

        self.assertIsInstance(result, Ok)
        self.assertEqual(result.unwrap(), "good")
        self.assertTrue(registry.is_registered("good"))
        self.assertIn("good", registry.registered_ids())

    def test_missing_operation_component_is_rejected(self):
        registry = PluginRegistry()
        result = registry.register("incomplete", MissingEvaluatePlugin())

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, PluginValidationError)

    def test_validation_error_names_missing_operations(self):
        registry = PluginRegistry()
        result = registry.register("incomplete", MissingEvaluatePlugin())

        error = result.error
        # The missing operation is identified, by both the typed field and text.
        self.assertEqual(error.missing_operations, ("evaluate",))
        self.assertIn("evaluate", error.message)

    def test_rejected_component_is_not_added(self):
        registry = PluginRegistry()
        registry.register("incomplete", MissingEvaluatePlugin())

        # SHALL NOT add the component to the set of available plugins (3.6).
        self.assertFalse(registry.is_registered("incomplete"))
        self.assertNotIn("incomplete", registry.registered_ids())

    def test_validation_names_all_missing_operations_in_order(self):
        registry = PluginRegistry()
        result = registry.register("barely", OnlyPreparePlugin())

        self.assertIsInstance(result, Err)
        # Canonical prepare -> run -> evaluate order is preserved.
        self.assertEqual(result.error.missing_operations, ("run", "evaluate"))
        self.assertIn("run", result.error.message)
        self.assertIn("evaluate", result.error.message)

    def test_find_missing_operations_helper(self):
        self.assertEqual(find_missing_operations(GoodPlugin()), ())
        self.assertEqual(
            find_missing_operations(MissingEvaluatePlugin()), ("evaluate",)
        )
        self.assertEqual(
            find_missing_operations(OnlyPreparePlugin()), ("run", "evaluate")
        )

    def test_required_operations_are_exactly_three_in_order(self):
        # Guards the contract the registry validates against.
        self.assertEqual(REQUIRED_OPERATIONS, ("prepare", "run", "evaluate"))

    def test_conforming_plugin_satisfies_runtime_protocol(self):
        self.assertIsInstance(GoodPlugin(), UseCasePlugin)
        self.assertNotIsInstance(MissingEvaluatePlugin(), UseCasePlugin)


# --- Execution order (Requirement 3.7) -------------------------------------


class TestExecutionOrder(unittest.TestCase):
    """``execute`` invokes prepare -> run -> evaluate in that order (3.7)."""

    def test_operations_invoked_in_canonical_order(self):
        registry = PluginRegistry()
        recorder = RecordingPlugin("recorder")
        registry.register("recorder", recorder)

        result = registry.execute("recorder", PluginContext())

        self.assertIsInstance(result, Ok)
        # External call log records the exact invocation order.
        self.assertEqual(recorder.calls, ["prepare", "run", "evaluate"])

    def test_context_threaded_through_operations_in_order(self):
        registry = PluginRegistry()
        registry.register("recorder", RecordingPlugin("recorder"))

        result = registry.execute("recorder", PluginContext())

        # The order marker, accumulated as the context is threaded between
        # operations, reflects prepare -> run -> evaluate.
        self.assertEqual(
            result.unwrap().values["order"], ("prepare", "run", "evaluate")
        )

    def test_evaluate_sees_state_from_prepare_and_run(self):
        registry = PluginRegistry()
        registry.register("recorder", RecordingPlugin("recorder"))

        result = registry.execute("recorder", PluginContext())

        context_values = result.unwrap().values["context_values"]
        self.assertTrue(context_values["prepared"])
        self.assertTrue(context_values["ran"])

    def test_result_carries_originating_plugin_id(self):
        registry = PluginRegistry()
        registry.register("recorder", RecordingPlugin("recorder"))

        result = registry.execute("recorder", PluginContext())
        self.assertEqual(result.unwrap().plugin_id, "recorder")


# --- Per-plugin failure isolation (Requirement 3.8) ------------------------


class TestFailureIsolation(unittest.TestCase):
    """A failing operation halts only its plugin and names the operation (3.8)."""

    def test_failing_operation_returns_operation_error(self):
        registry = PluginRegistry()
        registry.register("boom", BoomRunPlugin("boom"))

        result = registry.execute("boom", PluginContext())

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, PluginOperationError)

    def test_operation_error_identifies_failed_operation_and_plugin(self):
        registry = PluginRegistry()
        registry.register("boom", BoomRunPlugin("boom"))

        error = registry.execute("boom", PluginContext()).error
        # SHALL identify the failed operation (3.8).
        self.assertEqual(error.operation, "run")
        self.assertEqual(error.plugin_id, "boom")
        self.assertIn("run", error.message)

    def test_failure_halts_before_later_operations(self):
        registry = PluginRegistry()
        boom = BoomRunPlugin("boom")
        registry.register("boom", boom)

        registry.execute("boom", PluginContext())
        # run raised, so evaluate must not have been reached.
        self.assertFalse(boom.evaluated)

    def test_one_plugin_failure_leaves_others_unaffected(self):
        registry = PluginRegistry()
        registry.register("good", GoodPlugin("good"))
        registry.register("boom", BoomRunPlugin("boom"))

        results = registry.execute_all(PluginContext())

        # The good plugin succeeds independently of the boom plugin's failure.
        self.assertIsInstance(results["good"], Ok)
        self.assertEqual(results["good"].unwrap().plugin_id, "good")

        # The boom plugin reports its own typed failure on the failed operation.
        self.assertIsInstance(results["boom"], Err)
        self.assertEqual(results["boom"].error.operation, "run")
        self.assertEqual(results["boom"].error.plugin_id, "boom")

    def test_execute_all_runs_every_registered_plugin(self):
        registry = PluginRegistry()
        registry.register("good", GoodPlugin("good"))
        registry.register("boom", BoomRunPlugin("boom"))

        results = registry.execute_all(PluginContext())
        self.assertEqual(set(results.keys()), {"good", "boom"})

    def test_execute_unknown_plugin_raises_key_error(self):
        # Asking for a plugin that was never registered is a caller error,
        # distinct from an operation failing during execution.
        registry = PluginRegistry()
        with self.assertRaises(KeyError):
            registry.execute("nope", PluginContext())


if __name__ == "__main__":
    unittest.main()
