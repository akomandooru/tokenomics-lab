"""Processing_Engine: chunking and deterministic embedding.

The Processing_Engine is the Platform_Core layer that turns a
:class:`~tokenomics_lab.shared.models.DataRecord` into one or more
:class:`~tokenomics_lab.shared.models.Chunk` values and produces deterministic
:class:`~tokenomics_lab.shared.models.Embedding` vectors for text. It exposes
the two operations sketched in the design's "Processing_Engine" section:

* ``chunk(record, strategy)`` splits a record into chunks using a pluggable
  :class:`ChunkStrategy`.
* ``embed(text)`` delegates to the deterministic, standard-library hashing
  vectorizer in :mod:`tokenomics_lab.shared.embeddings`.

The chunking strategy is the platform's "only variable" thesis expressed at the
processing layer (Requirements 1.6, 1.7):

* The **Naive_Pipeline** uses :class:`FixedSizeChunkStrategy` — fixed-size
  windows of a constant token length (Requirement 1.6).
* The **Optimized_Pipeline** uses :class:`SemanticChunkStrategy` — splitting on
  semantic boundaries (paragraphs then sentences) with positional metadata
  attached to each chunk (Requirement 1.7).

Two boundaries are honored here:

* **Deterministic.** Every strategy is a pure function of its input record with
  no wall-clock reads and no randomness. Token lengths come from the shared
  :mod:`tokenomics_lab.shared.tokenizer`, and embeddings from the shared
  hashing vectorizer, so identical input always yields identical output
  (Requirement 9.4).
* **Standard library only.** This module imports only the Python standard
  library and other std-lib-only shared modules.

Every produced :class:`Chunk` carries the originating ``record_id``, its
``text``, a ``token_length`` computed by the shared Tokenizer, and a
``metadata`` mapping.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Protocol, runtime_checkable

from tokenomics_lab.shared.embedding_client import EmbeddingClient
from tokenomics_lab.shared.embeddings import embed_text
from tokenomics_lab.shared.models import Chunk, DataRecord, Embedding
from tokenomics_lab.shared.tokenizer import count_tokens, tokenize

# Default constant token length for fixed-size chunking. Chosen as a realistic
# first-implementation window for the Naive_Pipeline baseline (Requirement 1.6)
# rather than a strawman value.
DEFAULT_CHUNK_TOKEN_LENGTH = 64

# Metadata keys attached to produced chunks so downstream layers can trace a
# chunk back to its position and the strategy that produced it. Values are
# always strings to satisfy the ``Chunk.metadata`` ``dict[str, str]`` contract.
META_STRATEGY = "chunk_strategy"
META_CHUNK_INDEX = "chunk_index"
META_PARAGRAPH_INDEX = "paragraph_index"
META_BOUNDARY = "boundary"

STRATEGY_FIXED_SIZE = "fixed_size"
STRATEGY_SEMANTIC = "semantic"

BOUNDARY_SENTENCE = "sentence"

# Maximum token length of a record's leading sentence for it to be treated as a
# short, title-like "subject" (e.g. the country name in a Factbook entry).
# Sentence-level semantic chunks are otherwise self-contained on their own; when
# a record opens with such a lead, that subject is prepended to every chunk so a
# chunk retrieved in isolation still names what it is about ("contextual
# chunking"). This keeps chunks small for retrieval precision while preventing
# subject-less fragments (e.g. "Note: largest West European nation.") that a
# reader — or an LLM faithfulness judge — cannot attribute to the right entity.
_SUBJECT_MAX_TOKENS = 12

# Splits text into paragraphs on one or more blank lines. Deterministic.
_PARAGRAPH_RE = re.compile(r"\n\s*\n+")

# Splits a paragraph into sentences after sentence-ending punctuation followed
# by whitespace. Uses a zero-width lookbehind so the punctuation stays with the
# preceding sentence. Deterministic and dependency-free.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _strip_terminal_punctuation(text: str) -> str:
    """Return ``text`` without trailing sentence punctuation/whitespace."""
    return text.rstrip(" .!?")


def _derive_subject(content: str) -> Optional[str]:
    """Return a record's short, title-like leading subject, or ``None``.

    The subject is the record's first sentence when that sentence is short
    enough to read as a title/entity label (at most ``_SUBJECT_MAX_TOKENS``
    tokens), e.g. ``"France"`` or ``"Europa Island (French possession)"``. A
    longer opening sentence is real prose, not a title, so no subject is
    derived and chunking falls back to plain sentence chunks.

    Args:
        content: The record's full text.

    Returns:
        The subject string (terminal punctuation stripped) or ``None``.
    """
    stripped = content.strip()
    if not stripped:
        return None
    first_sentence = _SENTENCE_RE.split(stripped, maxsplit=1)[0]
    subject = _strip_terminal_punctuation(first_sentence.strip())
    if subject and count_tokens(subject) <= _SUBJECT_MAX_TOKENS:
        return subject
    return None


# --- Chunk strategy abstraction --------------------------------------------


@runtime_checkable
class ChunkStrategy(Protocol):
    """Splits a Data_Record into a list of Chunks.

    A strategy is the single point of variation between the Naive and Optimized
    processing paths. Implementations MUST be deterministic: identical records
    always produce an identical list of chunks so Mock-path runs are
    reproducible. Each produced :class:`Chunk` MUST carry the record's id, the
    chunk text, a ``token_length`` from the shared Tokenizer, and a metadata
    mapping.
    """

    def chunk(self, record: DataRecord) -> List[Chunk]:
        """Return the chunks for ``record``."""
        ...


@dataclass(frozen=True)
class FixedSizeChunkStrategy:
    """Split a record into fixed-size windows of a constant token length.

    This is the Naive_Pipeline strategy (Requirement 1.6). The record's content
    is tokenized with the shared Tokenizer and grouped into consecutive windows
    of ``token_length`` tokens; the final window may be shorter when the token
    count is not an exact multiple. Each window's text is reconstructed by
    joining its token units with single spaces, and the chunk's ``token_length``
    is recomputed from that text with the shared Tokenizer so it reflects the
    shared token count.

    Because the text is rebuilt from normalized token units, chunk text is in
    the Tokenizer's normalized form (lowercased, whitespace-collapsed). This is
    an intentional, deterministic property of token-window chunking and keeps
    token lengths exactly aligned with the shared Tokenizer.

    Attributes:
        token_length: The constant number of tokens per chunk window. Must be a
            positive integer. Defaults to :data:`DEFAULT_CHUNK_TOKEN_LENGTH`.
    """

    token_length: int = DEFAULT_CHUNK_TOKEN_LENGTH

    def __post_init__(self) -> None:
        if self.token_length <= 0:
            raise ValueError(
                f"token_length must be positive, got {self.token_length}"
            )

    def chunk(self, record: DataRecord) -> List[Chunk]:
        """Window ``record`` content into constant-token-length chunks.

        Args:
            record: The Data_Record to split.

        Returns:
            The fixed-size chunks in order. Empty when the record has no tokens
            (empty or whitespace-only content).
        """
        tokens = tokenize(record.content)
        if not tokens:
            return []

        chunks: List[Chunk] = []
        index = 0
        for start in range(0, len(tokens), self.token_length):
            window = tokens[start : start + self.token_length]
            text = " ".join(window)
            metadata = dict(record.metadata)
            metadata[META_STRATEGY] = STRATEGY_FIXED_SIZE
            metadata[META_CHUNK_INDEX] = str(index)
            chunks.append(
                Chunk(
                    record_id=record.id,
                    text=text,
                    token_length=count_tokens(text),
                    metadata=metadata,
                )
            )
            index += 1
        return chunks


@dataclass(frozen=True)
class SemanticChunkStrategy:
    """Split a record on semantic boundaries into self-contained chunks.

    This is the Optimized_Pipeline strategy (Requirement 1.7). Content is first
    split into paragraphs on blank lines, then each paragraph into sentences on
    sentence-ending punctuation. Each sentence becomes one small chunk (for
    retrieval precision), but when the record opens with a short, title-like
    **subject** (e.g. the country name in a Factbook entry), that subject is
    prepended to every chunk so a chunk retrieved in isolation still names what
    it is about. This "contextual chunking" prevents subject-less fragments
    (e.g. ``"Note: largest West European nation."``) that cannot be attributed
    to the right entity once separated from the opening sentence. The lone
    subject sentence is not emitted as its own chunk when it would only repeat
    the prefix.

    Every chunk carries the record's metadata plus deterministic positional
    metadata identifying the strategy, the global chunk index, the paragraph
    index, and the boundary type, so the Optimized path can pre-filter on
    metadata. The split is fully deterministic and uses only the standard
    library; no sentence-detection model or third-party dependency is involved.
    """

    def chunk(self, record: DataRecord) -> List[Chunk]:
        """Split ``record`` into self-contained sentence-level chunks.

        Args:
            record: The Data_Record to split.

        Returns:
            The semantic chunks in document order, each prefixed with the
            record's subject when one is derived. Empty when the record has no
            non-whitespace content.
        """
        subject = _derive_subject(record.content)

        # Flatten the record into (paragraph_index, sentence) pairs first so we
        # know whether more than one sentence exists (which decides whether the
        # lone subject sentence is dropped in favor of the prefix).
        sentences: List[tuple[int, str]] = []
        for paragraph_index, paragraph in enumerate(_PARAGRAPH_RE.split(record.content)):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            for sentence in _SENTENCE_RE.split(paragraph):
                text = sentence.strip()
                if text:
                    sentences.append((paragraph_index, text))

        multi = len(sentences) > 1
        chunks: List[Chunk] = []
        index = 0
        for ordinal, (paragraph_index, sentence) in enumerate(sentences):
            # Drop the opening subject sentence as a standalone chunk when it
            # only repeats what is prepended to every other chunk anyway.
            is_subject_sentence = (
                subject is not None
                and ordinal == 0
                and _strip_terminal_punctuation(sentence).lower() == subject.lower()
            )
            if is_subject_sentence and multi:
                continue

            text = sentence
            if subject is not None and not text.lower().startswith(subject.lower()):
                text = f"{subject}. {text}"

            metadata = dict(record.metadata)
            metadata[META_STRATEGY] = STRATEGY_SEMANTIC
            metadata[META_CHUNK_INDEX] = str(index)
            metadata[META_PARAGRAPH_INDEX] = str(paragraph_index)
            metadata[META_BOUNDARY] = BOUNDARY_SENTENCE
            chunks.append(
                Chunk(
                    record_id=record.id,
                    text=text,
                    token_length=count_tokens(text),
                    metadata=metadata,
                )
            )
            index += 1
        return chunks


# --- Processing engine -----------------------------------------------------


class ProcessingEngine:
    """Chunks Data_Records and produces deterministic embeddings.

    The engine is stateless across calls: ``chunk`` is a pure function of its
    record and the supplied strategy, and ``embed`` is a pure function of its
    text. A single engine instance can serve both pipelines because the
    behavioral difference is carried entirely by the :class:`ChunkStrategy`
    passed to ``chunk`` (Requirements 1.6, 1.7).
    """

    def __init__(self, embedder: Optional[EmbeddingClient] = None) -> None:
        """Create an engine.

        Args:
            embedder: Optional swappable embedding provider used by
                :meth:`embed` (any object exposing ``embed(text) -> Embedding``,
                e.g. the std-lib hashing embedder or a Bedrock embedding
                client). Defaults to the shared module-level std-lib embedder
                via :func:`tokenomics_lab.shared.embeddings.embed_text`.
        """
        self._embedder = embedder

    def chunk(self, record: DataRecord, strategy: ChunkStrategy) -> List[Chunk]:
        """Split ``record`` into chunks using ``strategy``.

        The engine does not interpret the record's content; it delegates wholly
        to the supplied strategy, which is the single point of variation between
        the Naive and Optimized processing paths (Requirements 1.6, 1.7).

        Args:
            record: The Data_Record to split.
            strategy: The chunking strategy to apply.

        Returns:
            The chunks produced by ``strategy`` for ``record``.
        """
        return strategy.chunk(record)

    def embed(self, text: str) -> Embedding:
        """Return the deterministic embedding for ``text`` (Requirement 9.4).

        Delegates to the shared standard-library hashing vectorizer. Identical
        input always yields an identical vector.

        Args:
            text: The text to embed.

        Returns:
            A deterministic, L2-normalized :class:`Embedding` (or the all-zero
            vector for token-free input).
        """
        if self._embedder is not None:
            return self._embedder.embed(text)
        return embed_text(text)


__all__ = [
    "DEFAULT_CHUNK_TOKEN_LENGTH",
    "META_STRATEGY",
    "META_CHUNK_INDEX",
    "META_PARAGRAPH_INDEX",
    "META_BOUNDARY",
    "STRATEGY_FIXED_SIZE",
    "STRATEGY_SEMANTIC",
    "BOUNDARY_SENTENCE",
    "ChunkStrategy",
    "FixedSizeChunkStrategy",
    "SemanticChunkStrategy",
    "ProcessingEngine",
]
