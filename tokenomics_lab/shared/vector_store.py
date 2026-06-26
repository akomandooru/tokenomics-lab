"""In-memory Vector_Store with standard-library cosine similarity.

Implements the shared ``Vector_Store`` service from the design: embeddings are
held in memory and compared with cosine similarity computed using only
standard-library arithmetic. The similarity is clamped to the inclusive range
``[-1.0, 1.0]`` (Requirement 9.3) and returns exactly ``0.0`` whenever either
operand has zero magnitude, rather than raising a division error
(Requirement 9.6).

This module depends only on the Python standard library.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from tokenomics_lab.shared.models import Embedding


def cosine_similarity(a: Embedding, b: Embedding) -> float:
    """Compute cosine similarity between two embeddings.

    Cosine similarity is the dot product of the two vectors divided by the
    product of their magnitudes, clamped to ``[-1.0, 1.0]`` to absorb
    floating-point error. If either vector has zero magnitude, the similarity
    is defined as ``0.0``.

    Args:
        a: The first embedding.
        b: The second embedding.

    Returns:
        A similarity value in the inclusive range ``[-1.0, 1.0]``.

    Raises:
        ValueError: If the two embeddings have different dimensionality.
    """
    va = a.vector
    vb = b.vector
    if len(va) != len(vb):
        raise ValueError(
            f"embeddings must share dimensionality, got {len(va)} and {len(vb)}"
        )

    magnitude_a = math.sqrt(sum(x * x for x in va))
    magnitude_b = math.sqrt(sum(y * y for y in vb))
    if magnitude_a == 0.0 or magnitude_b == 0.0:
        # Zero-magnitude vector: similarity is undefined, return 0.0 instead of
        # dividing by zero (Requirement 9.6).
        return 0.0

    dot = sum(x * y for x, y in zip(va, vb))
    similarity = dot / (magnitude_a * magnitude_b)
    # Clamp to the inclusive range to absorb floating-point drift past +/-1.0.
    return max(-1.0, min(1.0, similarity))


class VectorStore:
    """An in-memory store of embeddings keyed by string identifier.

    Supports adding embeddings and ranking stored embeddings by cosine
    similarity to a query. Ordering is deterministic: results are sorted by
    descending similarity with the key as a stable tie-breaker.
    """

    def __init__(self) -> None:
        self._embeddings: Dict[str, Embedding] = {}

    def add(self, key: str, embedding: Embedding) -> None:
        """Store ``embedding`` under ``key``, replacing any existing entry.

        Args:
            key: Identifier for the embedding.
            embedding: The embedding to store.
        """
        self._embeddings[key] = embedding

    def get(self, key: str) -> Embedding:
        """Return the embedding stored under ``key``.

        Args:
            key: Identifier to look up.

        Returns:
            The stored :class:`Embedding`.

        Raises:
            KeyError: If no embedding is stored under ``key``.
        """
        return self._embeddings[key]

    def __contains__(self, key: str) -> bool:
        return key in self._embeddings

    def __len__(self) -> int:
        return len(self._embeddings)

    def keys(self) -> List[str]:
        """Return the stored keys in insertion order."""
        return list(self._embeddings.keys())

    def search(self, query: Embedding, top_k: int) -> List[Tuple[str, float]]:
        """Rank stored embeddings by cosine similarity to ``query``.

        Args:
            query: The query embedding.
            top_k: Maximum number of results to return. Values ``<= 0`` yield
                an empty list.

        Returns:
            A list of ``(key, similarity)`` pairs sorted by descending
            similarity, with the key as a deterministic tie-breaker, truncated
            to ``top_k`` entries.
        """
        if top_k <= 0:
            return []

        scored = [
            (key, cosine_similarity(query, embedding))
            for key, embedding in self._embeddings.items()
        ]
        # Descending similarity; ascending key breaks ties deterministically.
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


__all__ = [
    "cosine_similarity",
    "VectorStore",
]
