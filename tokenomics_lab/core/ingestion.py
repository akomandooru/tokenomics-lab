"""Ingestion_Engine: config-gated loading, cleaning, deduplication, normalization.

The Ingestion_Engine is the Platform_Core layer that loads Data_Records and
optionally cleans, deduplicates, and normalizes them. Whether each
transformation runs is decided entirely by an :class:`IngestionConfig`, which
is the platform's expression of the "only variable" thesis at the ingestion
layer:

* The **Naive_Pipeline** ingests records raw — every flag is off, so records
  pass through untouched and in order (Requirement 1.6).
* The **Optimized_Pipeline** applies the full set — cleaning, deduplication,
  and normalization are all on (Requirement 1.7).

Two boundaries are honored here:

* **Use-case-neutral by construction.** The engine accepts and returns
  :class:`~tokenomics_lab.shared.models.DataRecord` values and contains no
  RAG/use-case vocabulary (no "retrieval", "chunk", or "query-document").
* **Deterministic.** Every transformation is a pure function of its input with
  no wall-clock reads and no randomness. Identical input records under an
  identical config always yield an identical :class:`IngestionResult`, so
  Mock-path runs are reproducible.

This module uses only the Python standard library.

Transformation order when multiple flags are enabled: cleaning first (remove
noise and drop empty records), then normalization (canonicalize text form),
then deduplication (drop records whose now-canonical content repeats). Running
cleaning and normalization before deduplication lets dedup collapse records
that differ only in noise or surface form. Order among the input records is
always preserved, and deduplication keeps the first occurrence.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from tokenomics_lab.shared.models import DataRecord

# Control characters to strip during cleaning: the C0 set and DEL, excluding
# the ordinary whitespace characters (tab, newline, carriage return) so that
# legitimate line structure survives cleaning and is handled by normalization.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Any run of whitespace, collapsed to a single space during normalization.
_WHITESPACE_RE = re.compile(r"\s+")


# --- Configuration ---------------------------------------------------------


@dataclass(frozen=True)
class IngestionConfig:
    """Flags that gate each optional ingestion transformation.

    Each flag independently enables one transformation. The two reference
    pipelines correspond to the two extremes: :meth:`naive` (all off) and
    :meth:`optimized` (all on). Intermediate combinations are permitted for
    testing and experimentation.

    Attributes:
        cleaning: When ``True``, strip control characters and surrounding
            whitespace from each record's content and drop records whose
            content is empty after cleaning.
        deduplication: When ``True``, remove records whose (post-cleaning,
            post-normalization) content duplicates an earlier record's,
            keeping the first occurrence.
        normalization: When ``True``, canonicalize each record's content
            (Unicode NFC, whitespace collapsed to single spaces, trimmed, and
            lowercased).
    """

    cleaning: bool = False
    deduplication: bool = False
    normalization: bool = False

    @classmethod
    def naive(cls) -> "IngestionConfig":
        """Return the Naive_Pipeline config: ingest raw, all flags off (1.6)."""
        return cls(cleaning=False, deduplication=False, normalization=False)

    @classmethod
    def optimized(cls) -> "IngestionConfig":
        """Return the Optimized_Pipeline config: full set, all flags on (1.7)."""
        return cls(cleaning=True, deduplication=True, normalization=True)


# --- Result ----------------------------------------------------------------


@dataclass(frozen=True)
class IngestionResult:
    """The outcome of an :meth:`IngestionEngine.ingest` call.

    Carries the resulting records plus a small, deterministic trail describing
    what the configured transformations did. The counts make the effect of the
    config observable without re-deriving it from the records.

    Attributes:
        records: The ingested Data_Records, in input order (deduplication
            preserves the first occurrence).
        input_count: Number of records supplied to ``ingest``.
        output_count: Number of records in ``records`` (equals
            ``len(records)``).
        empty_removed: Records dropped by cleaning because their content was
            empty after control-character and whitespace stripping. ``0`` when
            cleaning is disabled.
        duplicates_removed: Records dropped by deduplication. ``0`` when
            deduplication is disabled.
        cleaning_applied: Whether cleaning ran for this result.
        deduplication_applied: Whether deduplication ran for this result.
        normalization_applied: Whether normalization ran for this result.
    """

    records: Tuple[DataRecord, ...]
    input_count: int
    output_count: int
    empty_removed: int
    duplicates_removed: int
    cleaning_applied: bool
    deduplication_applied: bool
    normalization_applied: bool

    def __post_init__(self) -> None:
        if self.input_count < 0:
            raise ValueError(
                f"input_count must be non-negative, got {self.input_count}"
            )
        if self.output_count < 0:
            raise ValueError(
                f"output_count must be non-negative, got {self.output_count}"
            )
        if self.empty_removed < 0:
            raise ValueError(
                f"empty_removed must be non-negative, got {self.empty_removed}"
            )
        if self.duplicates_removed < 0:
            raise ValueError(
                f"duplicates_removed must be non-negative, got {self.duplicates_removed}"
            )
        if self.output_count != len(self.records):
            raise ValueError(
                "output_count must equal len(records), got "
                f"{self.output_count} != {len(self.records)}"
            )


# --- Engine ----------------------------------------------------------------


class IngestionEngine:
    """Loads and conditionally transforms Data_Records per its configuration.

    The engine is constructed with an :class:`IngestionConfig` that fixes which
    transformations run, so a single engine instance describes a single
    pipeline's ingestion behavior. Construct one with
    :meth:`IngestionConfig.naive` for the Naive_Pipeline and one with
    :meth:`IngestionConfig.optimized` for the Optimized_Pipeline.

    The engine is stateless across calls: ``ingest`` is a pure function of its
    argument and the fixed config, with no wall-clock or random inputs.
    """

    def __init__(self, config: IngestionConfig) -> None:
        """Create an engine.

        Args:
            config: The flags gating cleaning, deduplication, and
                normalization. Defaults can be obtained from
                :meth:`IngestionConfig.naive` or
                :meth:`IngestionConfig.optimized`.
        """
        self._config = config

    @property
    def config(self) -> IngestionConfig:
        """The active ingestion configuration."""
        return self._config

    def ingest(self, records: List[DataRecord]) -> IngestionResult:
        """Load ``records`` and apply only the configured transformations.

        With the Naive config (all flags off) the records are returned raw and
        in order (Requirement 1.6). With the Optimized config (all flags on)
        cleaning, normalization, and deduplication are applied in that order
        (Requirement 1.7). Each transformation is deterministic, so identical
        input under an identical config always produces an identical result.

        Args:
            records: The Data_Records to ingest, in source order.

        Returns:
            An :class:`IngestionResult` carrying the resulting records and a
            deterministic trail of what each configured transformation did.
        """
        input_count = len(records)
        working: List[DataRecord] = list(records)

        empty_removed = 0
        if self._config.cleaning:
            working, empty_removed = self._clean(working)

        if self._config.normalization:
            working = self._normalize(working)

        duplicates_removed = 0
        if self._config.deduplication:
            working, duplicates_removed = self._deduplicate(working)

        return IngestionResult(
            records=tuple(working),
            input_count=input_count,
            output_count=len(working),
            empty_removed=empty_removed,
            duplicates_removed=duplicates_removed,
            cleaning_applied=self._config.cleaning,
            deduplication_applied=self._config.deduplication,
            normalization_applied=self._config.normalization,
        )

    # -- Transformations ----------------------------------------------------

    def _clean(self, records: List[DataRecord]) -> Tuple[List[DataRecord], int]:
        """Strip control characters and surrounding whitespace; drop empties.

        Records whose content is empty after cleaning carry no information and
        are dropped. Returns the cleaned records (input order preserved) and
        the number of empty records removed.
        """
        cleaned: List[DataRecord] = []
        empty_removed = 0
        for record in records:
            content = _CONTROL_CHARS_RE.sub("", record.content).strip()
            if not content:
                empty_removed += 1
                continue
            cleaned.append(_with_content(record, content))
        return cleaned, empty_removed

    def _normalize(self, records: List[DataRecord]) -> List[DataRecord]:
        """Canonicalize each record's content deterministically.

        Applies Unicode NFC normalization, collapses any whitespace run to a
        single space, trims, and lowercases so that records differing only in
        surface form become identical (which deduplication can then collapse).
        """
        normalized: List[DataRecord] = []
        for record in records:
            content = unicodedata.normalize("NFC", record.content)
            content = _WHITESPACE_RE.sub(" ", content).strip().lower()
            normalized.append(_with_content(record, content))
        return normalized

    def _deduplicate(
        self, records: List[DataRecord]
    ) -> Tuple[List[DataRecord], int]:
        """Drop records whose content repeats, keeping the first occurrence.

        Deduplication keys on record content (after any cleaning and
        normalization). Order is preserved and the earliest record for each
        distinct content is retained. Returns the deduplicated records and the
        number of duplicates removed.
        """
        seen: Dict[str, None] = {}
        deduped: List[DataRecord] = []
        duplicates_removed = 0
        for record in records:
            if record.content in seen:
                duplicates_removed += 1
                continue
            seen[record.content] = None
            deduped.append(record)
        return deduped, duplicates_removed


# --- Helpers ---------------------------------------------------------------


def _with_content(record: DataRecord, content: str) -> DataRecord:
    """Return a copy of ``record`` with replaced ``content``.

    DataRecord is frozen, so transformations produce new records rather than
    mutating in place. All other fields are carried through unchanged.
    """
    return DataRecord(
        id=record.id,
        content=content,
        source_id=record.source_id,
        access_tag=record.access_tag,
        freshness=record.freshness,
        metadata=record.metadata,
    )


__all__ = [
    "IngestionConfig",
    "IngestionResult",
    "IngestionEngine",
]
