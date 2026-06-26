"""The swappable Embedding_Client boundary.

Retrieval quality depends on how text is turned into vectors. The platform
exposes a single ``EmbeddingClient`` interface so the embedding provider can be
swapped the same way the ``LLMClient`` is:

* :class:`~tokenomics_lab.shared.embeddings.HashingEmbedder` (the default) is a
  deterministic, standard-library-only hashing vectorizer. It is offline and
  reproducible, but carries no semantic signal — it is a stand-in, not a real
  embedding model.
* ``BedrockEmbeddingClient`` (in :mod:`tokenomics_lab.llm.bedrock_embeddings`)
  calls a real Amazon Bedrock embedding model (Amazon Titan) for genuine
  semantic retrieval. Like ``Bedrock_LLM`` it is the only kind of component
  permitted to touch AWS, and it is imported lazily only when selected.

Any object exposing ``embed(text) -> Embedding`` satisfies this protocol;
``HashingEmbedder`` already conforms structurally, so it doubles as the default
implementation.

This module depends only on the Python standard library.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from tokenomics_lab.shared.embeddings import HashingEmbedder
from tokenomics_lab.shared.models import Embedding

#: Selection name for the default standard-library embedder.
DEFAULT_EMBEDDING_NAME = "mock"


@runtime_checkable
class EmbeddingClient(Protocol):
    """The single swappable interface for turning text into an Embedding.

    A conforming client exposes exactly one operation, :meth:`embed`, which maps
    text to a fixed-dimension :class:`Embedding`. The default offline
    implementation is the deterministic std-lib hashing vectorizer; the real
    path uses an AWS Bedrock embedding model.
    """

    def embed(self, text: str) -> Embedding:
        """Return the embedding vector for ``text``."""
        ...


def default_embedding_client() -> EmbeddingClient:
    """Return the default offline embedding client (std-lib hashing vectorizer).

    Returns:
        A :class:`~tokenomics_lab.shared.embeddings.HashingEmbedder`, which is
        deterministic, offline, and structurally an :class:`EmbeddingClient`.
    """
    return HashingEmbedder()


__all__ = [
    "DEFAULT_EMBEDDING_NAME",
    "EmbeddingClient",
    "default_embedding_client",
]
