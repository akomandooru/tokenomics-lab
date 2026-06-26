"""Governance_Engine: access tagging, policy evaluation, and lineage.

The Governance_Engine is the Platform_Core layer responsible for keeping
unauthorized data out of model context. It enforces the fail-closed posture
described in the design: when a record cannot be tagged it is rejected and
excluded rather than passed along, and any record that lacks a tag or fails the
active policy is excluded from context.

Two hard boundaries are honored here:

* **Governance tags Data_Records, not retrieval chunks** (Requirement 2.4).
  Every operation in this module accepts and returns
  :class:`~tokenomics_lab.shared.models.DataRecord` values; nothing in this
  module knows about chunks, retrieval, or any use-case vocabulary.
* **Errors are explicit, typed results** (no silent failures). Tagging returns
  a :data:`~tokenomics_lab.shared.results.Result`; an untaggable record yields
  an :class:`~tokenomics_lab.shared.errors.GovernanceError` that identifies the
  affected record.

This module uses only the Python standard library.

Responsibilities (Requirement 6):

* ``tag`` assigns exactly one access tag to a Data_Record before it can become
  available for model context (6.1); a record that cannot be tagged is rejected
  with an identifying error indication (6.2).
* ``evaluate`` checks a candidate record against the active access policy during
  context assembly (6.3); records that fail the policy or carry no tag are
  excluded and counted as governance blocks while passing records are retained
  (6.4).
* Every processed record contributes a lineage entry capturing its source
  identifier, assigned access tag, and policy evaluation result (6.5).
* The running governance-blocks count is exposed for the Metrics_Report (6.6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple, runtime_checkable

from tokenomics_lab.shared.errors import GovernanceError
from tokenomics_lab.shared.models import DataRecord
from tokenomics_lab.shared.results import Err, Ok, Result

# --- Policy evaluation result labels --------------------------------------
#
# Use-case-neutral labels describing how a record fared against governance.
# They double as the ``policy_result`` recorded in lineage so a single
# vocabulary is used for both the decision reason and the lineage trail.

POLICY_PERMITTED = "permitted"
POLICY_DENIED = "denied"
POLICY_MISSING_TAG = "missing_tag"
POLICY_UNTAGGABLE = "untaggable"


# --- Tagging strategy ------------------------------------------------------


@runtime_checkable
class TaggingStrategy(Protocol):
    """Maps a Data_Record to exactly one access tag, or signals untaggable.

    A strategy returns the access tag to assign, or ``None`` when the record
    cannot be tagged. Returning ``None`` (or an empty string) drives the
    fail-closed rejection in :meth:`GovernanceEngine.tag`.

    Implementations MUST be deterministic: identical records always produce the
    identical tag so Mock-path runs are reproducible.
    """

    def assign(self, record: DataRecord) -> Optional[str]:
        """Return the single access tag for ``record``, or ``None``."""
        ...


@dataclass(frozen=True)
class MetadataTaggingStrategy:
    """Derive a record's access tag from one of its metadata fields.

    The tag is read from ``record.metadata[key]``. If the key is absent or maps
    to an empty/whitespace value, the record is considered untaggable and the
    strategy returns ``None`` so the engine can reject it (Requirement 6.2).

    A record that already carries an ``access_tag`` is treated as pre-tagged and
    that tag is preserved, which keeps tagging idempotent.

    Attributes:
        key: The metadata field that holds the access tag. Defaults to
            ``"classification"``.
    """

    key: str = "classification"

    def assign(self, record: DataRecord) -> Optional[str]:
        # Preserve an already-assigned tag so tagging is idempotent.
        if record.access_tag is not None and record.access_tag.strip():
            return record.access_tag
        raw = record.metadata.get(self.key)
        if raw is None:
            return None
        tag = raw.strip()
        return tag or None


# --- Access policy ---------------------------------------------------------


@runtime_checkable
class AccessPolicy(Protocol):
    """The active access policy applied during context assembly.

    A policy decides whether a single, already-assigned access tag is permitted
    into model context. The engine handles the untagged case before consulting
    the policy, so ``permits`` only ever receives a concrete tag string.

    Implementations MUST be deterministic.
    """

    def permits(self, access_tag: str) -> bool:
        """Return ``True`` if ``access_tag`` is allowed into model context."""
        ...


@dataclass(frozen=True)
class AllowlistPolicy:
    """Permit only the access tags named in an explicit allowlist.

    Any tag not present in ``allowed_tags`` is denied. This is the fail-closed
    default: a tag is permitted only when it is explicitly allowed.

    Attributes:
        allowed_tags: The set of access tags permitted into model context.
    """

    allowed_tags: frozenset

    def __init__(self, allowed_tags) -> None:
        # Normalize any iterable of tags into an immutable frozenset so the
        # policy stays hashable and frozen.
        object.__setattr__(self, "allowed_tags", frozenset(allowed_tags))

    def permits(self, access_tag: str) -> bool:
        return access_tag in self.allowed_tags


# --- Lineage and decision records -----------------------------------------


@dataclass(frozen=True)
class LineageEntry:
    """The lineage recorded for a single processed Data_Record (6.5).

    Attributes:
        record_id: Identifier of the processed Data_Record.
        source_id: The record's source identity.
        assigned_tag: The access tag assigned to the record, or ``None`` when
            the record was untaggable or untagged.
        policy_result: The governance outcome, one of ``permitted``,
            ``denied``, ``missing_tag``, or ``untaggable``.
    """

    record_id: str
    source_id: str
    assigned_tag: Optional[str]
    policy_result: str


@dataclass(frozen=True)
class GovernanceDecision:
    """The outcome of evaluating one candidate record against the policy.

    Attributes:
        record: The candidate Data_Record that was evaluated.
        allowed: Whether the record is retained for model context.
        tag: The record's assigned access tag, or ``None`` when untagged.
        reason: The governance outcome label, mirroring
            :attr:`LineageEntry.policy_result`.
    """

    record: DataRecord
    allowed: bool
    tag: Optional[str]
    reason: str


# --- Governance engine -----------------------------------------------------


class GovernanceEngine:
    """Assigns access tags, evaluates policy, and records lineage.

    The engine is stateful: it accumulates lineage entries and a running count
    of governance blocks across the records it processes. Construct one engine
    per pipeline run so the block count and lineage describe a single workload.

    Note on the ``tag`` signature: the design sketches ``tag`` as returning a
    ``DataRecord``. To honor the platform's "no silent failures" rule and the
    fail-closed rejection of untaggable records (Requirement 6.2), ``tag``
    returns an explicit :data:`Result`, surfacing a typed
    :class:`GovernanceError` instead of returning a record that was never
    actually tagged.
    """

    def __init__(self, tagging_strategy: Optional[TaggingStrategy] = None) -> None:
        """Create an engine.

        Args:
            tagging_strategy: Strategy used to assign access tags. Defaults to a
                :class:`MetadataTaggingStrategy` reading the ``classification``
                metadata field.
        """
        self._tagging_strategy: TaggingStrategy = (
            tagging_strategy if tagging_strategy is not None else MetadataTaggingStrategy()
        )
        self._lineage: List[LineageEntry] = []
        self._governance_blocks: int = 0

    # -- Read-only state ----------------------------------------------------

    @property
    def governance_blocks(self) -> int:
        """Total Data_Records excluded by the active policy (Requirement 6.6).

        Non-negative and equal to the number of records excluded across all
        :meth:`evaluate` calls on this engine.
        """
        return self._governance_blocks

    @property
    def lineage(self) -> Tuple[LineageEntry, ...]:
        """An immutable snapshot of recorded lineage entries (Requirement 6.5)."""
        return tuple(self._lineage)

    # -- Tagging (6.1, 6.2) -------------------------------------------------

    def tag(self, record: DataRecord) -> Result[DataRecord, GovernanceError]:
        """Assign exactly one access tag to ``record`` (Requirement 6.1).

        On success, returns ``Ok`` carrying a copy of ``record`` with its
        ``access_tag`` set to the single tag chosen by the tagging strategy.

        If the strategy cannot determine a tag, the record is rejected and
        excluded from availability for model context: a lineage entry is
        recorded with policy result ``untaggable`` and an ``Err`` carrying a
        :class:`GovernanceError` that identifies the affected record is returned
        (Requirement 6.2).

        Args:
            record: The Data_Record to tag.

        Returns:
            ``Ok(DataRecord)`` with exactly one access tag assigned, or
            ``Err(GovernanceError)`` identifying an untaggable record.
        """
        assigned = self._tagging_strategy.assign(record)
        if assigned is None or not assigned.strip():
            # Fail closed: record the rejection in lineage and surface a typed
            # error that names the offending record.
            self._record_lineage(
                record_id=record.id,
                source_id=record.source_id,
                assigned_tag=None,
                policy_result=POLICY_UNTAGGABLE,
            )
            return Err(
                GovernanceError(
                    message=(
                        f"Data_Record '{record.id}' could not be assigned an access "
                        "tag and was excluded from model context."
                    ),
                    record_id=record.id,
                )
            )

        tag = assigned.strip()
        # DataRecord is frozen; produce a new record carrying the single tag.
        tagged = DataRecord(
            id=record.id,
            content=record.content,
            source_id=record.source_id,
            access_tag=tag,
            freshness=record.freshness,
            metadata=record.metadata,
        )
        return Ok(tagged)

    # -- Policy evaluation (6.3, 6.4, 6.5) ----------------------------------

    def evaluate(self, record: DataRecord, policy: AccessPolicy) -> GovernanceDecision:
        """Evaluate a candidate ``record`` against the active ``policy``.

        Used during context assembly before any candidate is admitted to model
        context (Requirement 6.3). A record is excluded when it has no assigned
        access tag or when the policy denies its tag; each exclusion increments
        the governance-blocks count by one (Requirement 6.4). Passing records
        are retained. Either way a lineage entry capturing the source
        identifier, assigned tag, and policy result is recorded
        (Requirement 6.5).

        Args:
            record: The candidate Data_Record to evaluate.
            policy: The active access policy.

        Returns:
            A :class:`GovernanceDecision` describing whether the record is
            retained and why.
        """
        tag = record.access_tag

        # Untagged records are excluded regardless of policy (fail-closed, 6.4).
        if tag is None or not tag.strip():
            self._governance_blocks += 1
            self._record_lineage(
                record_id=record.id,
                source_id=record.source_id,
                assigned_tag=None,
                policy_result=POLICY_MISSING_TAG,
            )
            return GovernanceDecision(
                record=record, allowed=False, tag=None, reason=POLICY_MISSING_TAG
            )

        if policy.permits(tag):
            self._record_lineage(
                record_id=record.id,
                source_id=record.source_id,
                assigned_tag=tag,
                policy_result=POLICY_PERMITTED,
            )
            return GovernanceDecision(
                record=record, allowed=True, tag=tag, reason=POLICY_PERMITTED
            )

        # Tagged but denied by policy: exclude and count the block (6.4).
        self._governance_blocks += 1
        self._record_lineage(
            record_id=record.id,
            source_id=record.source_id,
            assigned_tag=tag,
            policy_result=POLICY_DENIED,
        )
        return GovernanceDecision(
            record=record, allowed=False, tag=tag, reason=POLICY_DENIED
        )

    def assemble(
        self, records: List[DataRecord], policy: AccessPolicy
    ) -> Tuple[List[DataRecord], Tuple[GovernanceDecision, ...]]:
        """Evaluate every candidate and return only the retained records.

        Convenience over :meth:`evaluate` for the context-assembly step: it
        evaluates each candidate against ``policy``, retains every passing
        record in order, excludes failing or untagged records, and increments
        the governance-blocks count per exclusion (Requirement 6.4).

        Args:
            records: Candidate Data_Records under consideration for context.
            policy: The active access policy.

        Returns:
            A tuple ``(retained, decisions)`` where ``retained`` is the list of
            permitted records (input order preserved) and ``decisions`` is the
            full per-record decision trail.
        """
        retained: List[DataRecord] = []
        decisions: List[GovernanceDecision] = []
        for record in records:
            decision = self.evaluate(record, policy)
            decisions.append(decision)
            if decision.allowed:
                retained.append(decision.record)
        return retained, tuple(decisions)

    # -- Internal -----------------------------------------------------------

    def _record_lineage(
        self,
        *,
        record_id: str,
        source_id: str,
        assigned_tag: Optional[str],
        policy_result: str,
    ) -> None:
        """Append a lineage entry for a processed record (Requirement 6.5)."""
        self._lineage.append(
            LineageEntry(
                record_id=record_id,
                source_id=source_id,
                assigned_tag=assigned_tag,
                policy_result=policy_result,
            )
        )


__all__ = [
    "POLICY_PERMITTED",
    "POLICY_DENIED",
    "POLICY_MISSING_TAG",
    "POLICY_UNTAGGABLE",
    "TaggingStrategy",
    "MetadataTaggingStrategy",
    "AccessPolicy",
    "AllowlistPolicy",
    "LineageEntry",
    "GovernanceDecision",
    "GovernanceEngine",
]
