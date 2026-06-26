"""Unit tests for the Ingestion_Engine and Processing_Engine chunk strategies.

These example-based tests verify the "only variable" thesis at the ingestion
and processing layers (Requirements 1.6, 1.7):

* Config-gated ingestion: with ``IngestionConfig.naive`` every flag is off, so
  records pass through raw and in order with no cleaning, deduplication, or
  normalization applied (Requirement 1.6). With ``IngestionConfig.optimized``
  the full set runs: empty records are cleaned away, content is normalized, and
  duplicates (after normalization) are removed (Requirement 1.7).
* Chunk output shapes: ``FixedSizeChunkStrategy`` emits constant-token-length
  windows whose ``token_length`` reflects the shared Tokenizer (Requirement
  1.6), while ``SemanticChunkStrategy`` emits sentence-level chunks carrying
  positional metadata (Requirement 1.7).

They use only the standard-library ``unittest`` framework and run fully offline.
"""

import unittest

from tokenomics_lab.core.ingestion import (
    IngestionConfig,
    IngestionEngine,
    IngestionResult,
)
from tokenomics_lab.core.processing import (
    BOUNDARY_SENTENCE,
    META_BOUNDARY,
    META_CHUNK_INDEX,
    META_PARAGRAPH_INDEX,
    META_STRATEGY,
    STRATEGY_FIXED_SIZE,
    STRATEGY_SEMANTIC,
    FixedSizeChunkStrategy,
    ProcessingEngine,
    SemanticChunkStrategy,
)
from tokenomics_lab.shared.models import Chunk, DataRecord
from tokenomics_lab.shared.tokenizer import count_tokens


def _record(rec_id, content, **kwargs):
    """Build a DataRecord with sensible defaults for these tests."""
    return DataRecord(
        id=rec_id,
        content=content,
        source_id=kwargs.get("source_id", f"src-{rec_id}"),
        access_tag=kwargs.get("access_tag"),
        freshness=kwargs.get("freshness", 0.0),
        metadata=kwargs.get("metadata", {}),
    )


# --- Ingestion: Naive (raw pass-through) -----------------------------------


class NaiveIngestionTests(unittest.TestCase):
    """The Naive config ingests records raw, all transformations disabled (1.6)."""

    def setUp(self):
        self.engine = IngestionEngine(IngestionConfig.naive())

    def test_naive_flags_all_disabled(self):
        config = IngestionConfig.naive()
        self.assertFalse(config.cleaning)
        self.assertFalse(config.deduplication)
        self.assertFalse(config.normalization)

    def test_naive_passes_records_through_unchanged(self):
        # Messy content, duplicates, and an empty record are all kept as-is.
        records = [
            _record("r1", "Hello   World"),
            _record("r2", "Hello   World"),  # duplicate content
            _record("r3", "   "),  # empty-ish content
            _record("r4", "  Mixed CASE \t text "),
        ]

        result = self.engine.ingest(records)

        self.assertIsInstance(result, IngestionResult)
        # Same number of records out as in, in the same order, byte-for-byte.
        self.assertEqual(result.records, tuple(records))
        self.assertEqual([r.content for r in result.records],
                         [r.content for r in records])

    def test_naive_counts_and_applied_flags(self):
        records = [_record("r1", "a"), _record("r2", "a"), _record("r3", "")]

        result = self.engine.ingest(records)

        self.assertEqual(result.input_count, 3)
        self.assertEqual(result.output_count, 3)
        self.assertEqual(result.empty_removed, 0)
        self.assertEqual(result.duplicates_removed, 0)
        self.assertFalse(result.cleaning_applied)
        self.assertFalse(result.deduplication_applied)
        self.assertFalse(result.normalization_applied)

    def test_naive_empty_input(self):
        result = self.engine.ingest([])

        self.assertEqual(result.input_count, 0)
        self.assertEqual(result.output_count, 0)
        self.assertEqual(result.records, ())


# --- Ingestion: Optimized (full transformation set) ------------------------


class OptimizedIngestionTests(unittest.TestCase):
    """The Optimized config applies cleaning, normalization, dedup (1.7)."""

    def setUp(self):
        self.engine = IngestionEngine(IngestionConfig.optimized())

    def test_optimized_flags_all_enabled(self):
        config = IngestionConfig.optimized()
        self.assertTrue(config.cleaning)
        self.assertTrue(config.deduplication)
        self.assertTrue(config.normalization)

    def test_optimized_removes_empty_normalizes_and_dedups(self):
        records = [
            _record("r1", "Hello World"),
            _record("r2", "hello   world"),  # dup of r1 after normalization
            _record("r3", "   "),  # empty after cleaning -> removed
            _record("r4", "Unique Content"),
        ]

        result = self.engine.ingest(records)

        self.assertTrue(result.cleaning_applied)
        self.assertTrue(result.deduplication_applied)
        self.assertTrue(result.normalization_applied)

        self.assertEqual(result.input_count, 4)
        self.assertEqual(result.empty_removed, 1)
        self.assertEqual(result.duplicates_removed, 1)
        self.assertEqual(result.output_count, 2)

        # First occurrence kept; order preserved; content normalized.
        ids = [r.id for r in result.records]
        self.assertEqual(ids, ["r1", "r4"])
        contents = [r.content for r in result.records]
        self.assertEqual(contents, ["hello world", "unique content"])

    def test_optimized_normalization_lowercases_and_collapses_whitespace(self):
        result = self.engine.ingest([_record("r1", "  MiXeD\tCASE\n text ")])

        self.assertEqual(result.output_count, 1)
        self.assertEqual(result.records[0].content, "mixed case text")

    def test_optimized_dedup_keeps_first_occurrence(self):
        records = [
            _record("first", "Repeat ME"),
            _record("second", "repeat me"),
            _record("third", "repeat me"),
        ]

        result = self.engine.ingest(records)

        self.assertEqual(result.output_count, 1)
        self.assertEqual(result.duplicates_removed, 2)
        self.assertEqual(result.records[0].id, "first")


# --- Ingestion: Naive vs Optimized contrast --------------------------------


class IngestionContrastTests(unittest.TestCase):
    """Same input, different config -> different outcome (the only variable)."""

    def test_only_config_changes_outcome(self):
        records = [
            _record("r1", "Same Text"),
            _record("r2", "same   text"),
            _record("r3", "   "),
        ]

        naive = IngestionEngine(IngestionConfig.naive()).ingest(records)
        optimized = IngestionEngine(IngestionConfig.optimized()).ingest(records)

        # Naive keeps everything raw; Optimized collapses to one record.
        self.assertEqual(naive.output_count, 3)
        self.assertEqual(optimized.output_count, 1)
        self.assertEqual([r.content for r in naive.records],
                         ["Same Text", "same   text", "   "])
        self.assertEqual([r.content for r in optimized.records], ["same text"])


# --- Processing: fixed-size chunk strategy ---------------------------------


class FixedSizeChunkStrategyTests(unittest.TestCase):
    """Constant-token-length windows reflecting the shared Tokenizer (1.6)."""

    def test_windows_have_constant_token_length(self):
        # Ten single-token words; windows of 4 -> 4, 4, 2.
        content = " ".join(f"word{i}" for i in range(10))
        record = _record("r1", content)

        chunks = FixedSizeChunkStrategy(token_length=4).chunk(record)

        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(isinstance(c, Chunk) for c in chunks))
        # All but the (possibly shorter) final window are exactly token_length.
        self.assertEqual([c.token_length for c in chunks], [4, 4, 2])
        # Token lengths come from the shared Tokenizer over the chunk text.
        for chunk in chunks:
            self.assertEqual(chunk.token_length, count_tokens(chunk.text))
        # Total tokens are conserved across the windows.
        self.assertEqual(sum(c.token_length for c in chunks),
                         count_tokens(content))

    def test_chunk_metadata_and_record_id(self):
        content = " ".join(f"tok{i}" for i in range(6))
        record = _record("rec-7", content, metadata={"origin": "doc"})

        chunks = FixedSizeChunkStrategy(token_length=2).chunk(record)

        self.assertEqual(len(chunks), 3)
        for index, chunk in enumerate(chunks):
            self.assertEqual(chunk.record_id, "rec-7")
            self.assertEqual(chunk.metadata[META_STRATEGY], STRATEGY_FIXED_SIZE)
            self.assertEqual(chunk.metadata[META_CHUNK_INDEX], str(index))
            # Source metadata is carried through.
            self.assertEqual(chunk.metadata["origin"], "doc")

    def test_default_token_length_single_window_for_short_text(self):
        record = _record("r1", "short bit of text here")

        chunks = FixedSizeChunkStrategy(token_length=64).chunk(record)

        # Fewer tokens than the window -> exactly one chunk.
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].token_length, count_tokens(record.content))

    def test_empty_content_yields_no_chunks(self):
        self.assertEqual(FixedSizeChunkStrategy().chunk(_record("r1", "   ")), [])

    def test_non_positive_token_length_rejected(self):
        with self.assertRaises(ValueError):
            FixedSizeChunkStrategy(token_length=0)


# --- Processing: semantic chunk strategy -----------------------------------


class SemanticChunkStrategyTests(unittest.TestCase):
    """Self-contained sentence-level chunks with positional metadata (1.7)."""

    def test_plain_sentence_chunks_when_no_title_like_lead(self):
        # A long opening sentence is prose, not a title, so no subject prefix
        # is applied and each sentence becomes its own chunk verbatim.
        content = (
            "This opening sentence is intentionally long enough to exceed the "
            "configured subject token threshold value. Second sentence."
            "\n\nThird paragraph sentence."
        )
        record = _record("r1", content)

        chunks = SemanticChunkStrategy().chunk(record)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(
            [c.text for c in chunks],
            [
                "This opening sentence is intentionally long enough to exceed "
                "the configured subject token threshold value.",
                "Second sentence.",
                "Third paragraph sentence.",
            ],
        )
        self.assertEqual([c.metadata[META_CHUNK_INDEX] for c in chunks],
                         ["0", "1", "2"])
        self.assertEqual([c.metadata[META_PARAGRAPH_INDEX] for c in chunks],
                         ["0", "0", "1"])
        for chunk in chunks:
            self.assertEqual(chunk.metadata[META_STRATEGY], STRATEGY_SEMANTIC)
            self.assertEqual(chunk.metadata[META_BOUNDARY], BOUNDARY_SENTENCE)
            self.assertEqual(chunk.record_id, "r1")
            self.assertEqual(chunk.token_length, count_tokens(chunk.text))

    def test_short_lead_is_prepended_as_subject_to_every_chunk(self):
        # A short, title-like opening (e.g. an entity name) becomes a context
        # prefix on every chunk so each chunk is self-contained, and the bare
        # subject sentence is not emitted as its own chunk. This prevents
        # subject-less fragments like "Note: largest West European nation."
        content = (
            "France. Total area: 547,030 km2. Note: largest West European nation."
        )
        record = _record("r1", content)

        chunks = SemanticChunkStrategy().chunk(record)

        self.assertEqual(
            [c.text for c in chunks],
            [
                "France. Total area: 547,030 km2.",
                "France. Note: largest West European nation.",
            ],
        )
        # Sequential index, and every chunk names its subject.
        self.assertEqual([c.metadata[META_CHUNK_INDEX] for c in chunks], ["0", "1"])
        for chunk in chunks:
            self.assertTrue(chunk.text.lower().startswith("france"))
            self.assertEqual(chunk.metadata[META_STRATEGY], STRATEGY_SEMANTIC)

    def test_single_subject_only_record_still_yields_a_chunk(self):
        # A record that is just a short subject must not be dropped entirely.
        chunks = SemanticChunkStrategy().chunk(_record("r1", "France."))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "France.")

    def test_empty_content_yields_no_chunks(self):
        self.assertEqual(SemanticChunkStrategy().chunk(_record("r1", "  \n\n ")), [])


# --- Processing: strategy shape contrast -----------------------------------


class ChunkStrategyContrastTests(unittest.TestCase):
    """Fixed-size vs. semantic produce distinct output shapes for the same record."""

    def test_strategies_differ_in_shape(self):
        # A long lead means no subject prefix, so semantic splits per sentence.
        content = (
            "This first sentence is long enough that it is not treated as a "
            "title prefix. Delta epsilon zeta."
        )
        record = _record("r1", content)
        engine = ProcessingEngine()

        fixed = engine.chunk(record, FixedSizeChunkStrategy(token_length=64))
        semantic = engine.chunk(record, SemanticChunkStrategy())

        # Fixed-size groups everything into one constant-length window here.
        self.assertEqual(len(fixed), 1)
        self.assertEqual(fixed[0].metadata[META_STRATEGY], STRATEGY_FIXED_SIZE)
        self.assertNotIn(META_PARAGRAPH_INDEX, fixed[0].metadata)

        # Semantic splits into one chunk per sentence with positional metadata.
        self.assertEqual(len(semantic), 2)
        for chunk in semantic:
            self.assertEqual(chunk.metadata[META_STRATEGY], STRATEGY_SEMANTIC)
            self.assertIn(META_PARAGRAPH_INDEX, chunk.metadata)


if __name__ == "__main__":
    unittest.main()
