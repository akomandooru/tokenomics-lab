"""Deterministic, standard-library-only embeddings.

This module implements the "Embedding Model (deterministic, std-lib)" section
of the design: a fixed-dimension hashing vectorizer that maps text to an
:class:`~tokenomics_lab.shared.models.Embedding`. The algorithm is fully
deterministic, so identical input always yields an identical vector across
repeated runs and across processes (Requirement 9.4).

Determinism notes:
    * Tokenization is a fixed normalize-and-split with no randomness.
    * Hashing uses :mod:`hashlib` (SHA-256), which is stable across runs and
      platforms. The built-in ``hash()`` is deliberately avoided because it is
      salted per-process and would break reproducibility.
    * No wall-clock or environment-dependent logic is used.

Tokenization here is intentionally self-contained and mirrors the shared
Tokenizer concept (lowercase, collapse whitespace, split on a fixed
word/punctuation boundary). When the shared ``Tokenizer`` module is available
it can be substituted for :func:`tokenize` without changing the vectorizer's
behavior, since both apply the same normalization and splitting rules.

Everything here depends only on the Python standard library.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List

from tokenomics_lab.shared.models import Embedding

# Fixed embedding dimensionality. Chosen small enough to keep the std-lib math
# fast and large enough to keep hash collisions between distinct tokens rare.
DEFAULT_DIMENSIONS = 64

# Fixed word/punctuation boundary: runs of word characters, or a single
# non-word/non-space character. Mirrors the deterministic Tokenizer split so
# embedding tokens line up with token counts.
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> List[str]:
    """Split ``text`` into deterministic tokens.

    Normalizes by lowercasing and collapsing whitespace (implicit in the
    boundary regex), then splits on a fixed word/punctuation pattern. The same
    input always produces the same token list.

    Args:
        text: The text to tokenize.

    Returns:
        The ordered list of token strings (possibly empty).
    """
    return _TOKEN_PATTERN.findall(text.lower())


class HashingEmbedder:
    """A deterministic hashing-based text vectorizer.

    For each token, a stable SHA-256 digest selects a dimension index and a
    sign; the signed unit is accumulated into that dimension. The resulting
    vector is L2-normalized unless it is all-zero (e.g. empty input), in which
    case the zero vector is returned unchanged.

    Attributes:
        dimensions: The fixed output dimensionality.
    """

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS) -> None:
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self.dimensions = dimensions

    def embed(self, text: str) -> Embedding:
        """Map ``text`` to a deterministic, L2-normalized embedding.

        Args:
            text: The text to embed.

        Returns:
            An :class:`Embedding` whose ``vector`` has ``dimensions``
            components. Identical input yields an identical vector. An empty or
            token-free input yields the all-zero vector (not normalized).
        """
        accumulator = [0.0] * self.dimensions
        for token in tokenize(text):
            index, sign = self._project(token)
            accumulator[index] += sign

        magnitude = math.sqrt(sum(component * component for component in accumulator))
        if magnitude == 0.0:
            # All-zero vector: leave unnormalized to avoid division by zero.
            return Embedding(vector=tuple(accumulator))

        normalized = tuple(component / magnitude for component in accumulator)
        return Embedding(vector=normalized)

    def _project(self, token: str) -> tuple[int, float]:
        """Map a token to a (dimension index, sign) pair via a stable hash.

        Args:
            token: The token to project.

        Returns:
            A tuple of the target dimension index in ``[0, dimensions)`` and a
            sign of ``+1.0`` or ``-1.0``.
        """
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        # First 8 bytes select the dimension; a later byte's low bit sets sign.
        index = int.from_bytes(digest[:8], "big") % self.dimensions
        sign = 1.0 if (digest[8] & 1) == 0 else -1.0
        return index, sign


# A module-level default embedder and convenience function so callers (e.g. the
# Processing_Engine) can embed without managing instances. Both are
# deterministic and share the default dimensionality.
_DEFAULT_EMBEDDER = HashingEmbedder(DEFAULT_DIMENSIONS)


def embed_text(text: str, dimensions: int = DEFAULT_DIMENSIONS) -> Embedding:
    """Embed ``text`` using the deterministic hashing vectorizer.

    Args:
        text: The text to embed.
        dimensions: Output dimensionality. Defaults to
            :data:`DEFAULT_DIMENSIONS`; the module-level default embedder is
            reused for that common case.

    Returns:
        A deterministic, L2-normalized :class:`Embedding` (or the all-zero
        vector for token-free input).
    """
    if dimensions == DEFAULT_DIMENSIONS:
        return _DEFAULT_EMBEDDER.embed(text)
    return HashingEmbedder(dimensions).embed(text)


__all__ = [
    "DEFAULT_DIMENSIONS",
    "tokenize",
    "HashingEmbedder",
    "embed_text",
]
