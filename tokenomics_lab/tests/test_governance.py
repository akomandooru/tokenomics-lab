"""Unit tests for the Governance_Engine behavior.

These example-based tests verify the fail-closed governance semantics described
in the design and Requirement 6:

* Untaggable-record rejection: ``tag`` returns ``Err(GovernanceError)``
  identifying the record, and a lineage entry marks it ``untaggable``
  (Requirements 6.1, 6.2).
* Policy exclusion: records that fail the active policy (or carry no tag) are
  excluded, increment the governance-blocks count, and passing records are
  retained (Requirements 6.4).
* Lineage contents: every processed record contributes a lineage entry
  capturing the source identifier, assigned access tag, and policy evaluation
  result (Requirement 6.5).

They use only the standard-library ``unittest`` framework and run fully offline.
"""

import unittest

from tokenomics_lab.core.governance import (
    POLICY_DENIED,
    POLICY_MISSING_TAG,
    POLICY_PERMITTED,
    POLICY_UNTAGGABLE,
    AllowlistPolicy,
    GovernanceEngine,
    MetadataTaggingStrategy,
)
from tokenomics_lab.shared.errors import GovernanceError
from tokenomics_lab.shared.models import DataRecord
from tokenomics_lab.shared.results import Err, Ok


def _record(rec_id, *, source_id=None, access_tag=None, classification=None):
    """Build a DataRecord, optionally carrying a classification metadata tag."""
    metadata = {}
    if classification is not None:
        metadata["classification"] = classification
    return DataRecord(
        id=rec_id,
        content=f"content for {rec_id}",
        source_id=source_id if source_id is not None else f"src-{rec_id}",
        access_tag=access_tag,
        metadata=metadata,
    )


class TestTaggingRejection(unittest.TestCase):
    """Tagging assigns exactly one tag, and fails closed when it cannot (6.1, 6.2)."""

    def test_tag_assigns_single_tag_from_metadata(self):
        engine = GovernanceEngine()
        result = engine.tag(_record("r1", classification="public"))

        self.assertIsInstance(result, Ok)
        tagged = result.unwrap()
        self.assertEqual(tagged.access_tag, "public")
        # Identity fields are preserved on the re-tagged record.
        self.assertEqual(tagged.id, "r1")
        self.assertEqual(tagged.source_id, "src-r1")

    def test_untaggable_record_returns_err_identifying_record(self):
        engine = GovernanceEngine()
        # No classification metadata and no pre-assigned tag -> untaggable.
        result = engine.tag(_record("r-bad"))

        self.assertIsInstance(result, Err)
        self.assertIsInstance(result.error, GovernanceError)
        # The error must identify the affected record (6.2).
        self.assertEqual(result.error.record_id, "r-bad")
        self.assertIn("r-bad", result.error.message)

    def test_untaggable_record_records_untaggable_lineage(self):
        engine = GovernanceEngine()
        engine.tag(_record("r-bad", source_id="origin-9"))

        self.assertEqual(len(engine.lineage), 1)
        entry = engine.lineage[0]
        self.assertEqual(entry.record_id, "r-bad")
        self.assertEqual(entry.source_id, "origin-9")
        self.assertIsNone(entry.assigned_tag)
        self.assertEqual(entry.policy_result, POLICY_UNTAGGABLE)

    def test_blank_classification_is_untaggable(self):
        engine = GovernanceEngine()
        result = engine.tag(_record("r-blank", classification="   "))

        self.assertIsInstance(result, Err)
        self.assertEqual(engine.lineage[0].policy_result, POLICY_UNTAGGABLE)

    def test_untaggable_record_is_excluded_no_tag_assigned(self):
        # A rejected record never becomes available with a tag: the engine
        # surfaces an error rather than an Ok record (fail-closed, 6.2).
        engine = GovernanceEngine()
        result = engine.tag(_record("r-bad"))
        self.assertTrue(result.is_err)


class TestPolicyExclusion(unittest.TestCase):
    """Policy evaluation excludes failing records and counts blocks (6.4)."""

    def test_permitted_record_is_retained_without_block(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        decision = engine.evaluate(_record("r1", access_tag="public"), policy)

        self.assertTrue(decision.allowed)
        self.assertEqual(decision.tag, "public")
        self.assertEqual(decision.reason, POLICY_PERMITTED)
        self.assertEqual(engine.governance_blocks, 0)

    def test_denied_record_is_excluded_and_increments_blocks(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        decision = engine.evaluate(_record("r2", access_tag="secret"), policy)

        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, POLICY_DENIED)
        self.assertEqual(engine.governance_blocks, 1)

    def test_untagged_record_is_excluded_and_increments_blocks(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        decision = engine.evaluate(_record("r3", access_tag=None), policy)

        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.tag)
        self.assertEqual(decision.reason, POLICY_MISSING_TAG)
        self.assertEqual(engine.governance_blocks, 1)

    def test_assemble_retains_passing_and_excludes_failing(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        records = [
            _record("ok1", access_tag="public"),
            _record("deny", access_tag="secret"),
            _record("untagged", access_tag=None),
            _record("ok2", access_tag="public"),
        ]

        retained, decisions = engine.assemble(records, policy)

        # Only the permitted records are retained, in input order (6.4).
        self.assertEqual([r.id for r in retained], ["ok1", "ok2"])
        # A decision is produced for every candidate.
        self.assertEqual(len(decisions), 4)
        # Two records excluded -> two governance blocks.
        self.assertEqual(engine.governance_blocks, 2)

    def test_blocks_accumulate_across_calls(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        engine.evaluate(_record("a", access_tag="secret"), policy)
        engine.evaluate(_record("b", access_tag="public"), policy)
        engine.evaluate(_record("c", access_tag=None), policy)

        self.assertEqual(engine.governance_blocks, 2)


class TestLineageContents(unittest.TestCase):
    """Every processed record contributes a lineage entry (6.5)."""

    def test_lineage_captures_source_tag_and_result_for_each_record(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        records = [
            _record("ok1", source_id="s-ok1", access_tag="public"),
            _record("deny", source_id="s-deny", access_tag="secret"),
            _record("untagged", source_id="s-untagged", access_tag=None),
        ]

        engine.assemble(records, policy)

        lineage = engine.lineage
        self.assertEqual(len(lineage), 3)

        by_id = {entry.record_id: entry for entry in lineage}

        permitted = by_id["ok1"]
        self.assertEqual(permitted.source_id, "s-ok1")
        self.assertEqual(permitted.assigned_tag, "public")
        self.assertEqual(permitted.policy_result, POLICY_PERMITTED)

        denied = by_id["deny"]
        self.assertEqual(denied.source_id, "s-deny")
        self.assertEqual(denied.assigned_tag, "secret")
        self.assertEqual(denied.policy_result, POLICY_DENIED)

        missing = by_id["untagged"]
        self.assertEqual(missing.source_id, "s-untagged")
        self.assertIsNone(missing.assigned_tag)
        self.assertEqual(missing.policy_result, POLICY_MISSING_TAG)

    def test_lineage_snapshot_is_immutable_tuple(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})
        engine.evaluate(_record("r1", access_tag="public"), policy)

        snapshot = engine.lineage
        self.assertIsInstance(snapshot, tuple)
        # A later evaluation does not mutate a previously taken snapshot.
        engine.evaluate(_record("r2", access_tag="public"), policy)
        self.assertEqual(len(snapshot), 1)
        self.assertEqual(len(engine.lineage), 2)

    def test_tag_then_evaluate_produces_full_lineage_trail(self):
        engine = GovernanceEngine()
        policy = AllowlistPolicy({"public"})

        tagged = engine.tag(_record("r1", classification="public")).unwrap()
        engine.evaluate(tagged, policy)

        # tag() records no lineage on success; evaluate() records the outcome.
        self.assertEqual(len(engine.lineage), 1)
        entry = engine.lineage[0]
        self.assertEqual(entry.record_id, "r1")
        self.assertEqual(entry.assigned_tag, "public")
        self.assertEqual(entry.policy_result, POLICY_PERMITTED)


class TestCustomTaggingStrategy(unittest.TestCase):
    """The engine honors an injected tagging strategy with a custom key."""

    def test_metadata_strategy_with_custom_key(self):
        engine = GovernanceEngine(MetadataTaggingStrategy(key="tier"))
        result = engine.tag(
            DataRecord(
                id="r1",
                content="c",
                source_id="s1",
                metadata={"tier": "internal"},
            )
        )

        self.assertIsInstance(result, Ok)
        self.assertEqual(result.unwrap().access_tag, "internal")


if __name__ == "__main__":
    unittest.main()
