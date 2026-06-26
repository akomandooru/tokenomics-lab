"""Embedding_Client selection factory.

Mirrors :mod:`tokenomics_lab.llm.factory` for embeddings: the platform defaults
to the offline, deterministic std-lib hashing embedder and lets the operator
select the real AWS Bedrock embedding model. The Bedrock implementation is a
lazy name slot so the AWS SDK is imported only when selected, keeping the
default path offline and dependency-free (Requirements 5.9, 9.5).

This module imports only the Python standard library; the Bedrock import is
performed lazily inside the factory function.
"""

from __future__ import annotations

import importlib
from typing import Optional

from tokenomics_lab.shared.embedding_client import (
    DEFAULT_EMBEDDING_NAME,
    EmbeddingClient,
    default_embedding_client,
)


def available_embedding_names() -> tuple[str, ...]:
    """Return the registered embedding implementation names, sorted."""
    return ("bedrock", "mock")


def select_embedding_client(
    name: Optional[str] = None,
    *,
    region_name: Optional[str] = None,
    model_id: Optional[str] = None,
) -> EmbeddingClient:
    """Select an EmbeddingClient implementation by name.

    Args:
        name: ``"mock"`` (default, offline std-lib hashing embedder) or
            ``"bedrock"`` (real Amazon Titan embeddings). ``None`` selects the
            default. Matching is case-insensitive and ignores surrounding
            whitespace.
        region_name: Optional AWS region, honored by the Bedrock embedder and
            ignored by the offline default.
        model_id: Optional Bedrock embedding model id override; ignored by the
            offline default.

    Returns:
        An :class:`EmbeddingClient` for the selected implementation.

    Raises:
        ValueError: If ``name`` is not a registered implementation, or the
            Bedrock implementation is unavailable (AWS SDK not installed).
    """
    key = DEFAULT_EMBEDDING_NAME if name is None else name.strip().lower()

    if key in ("mock", "hashing", "stdlib"):
        return default_embedding_client()

    if key == "bedrock":
        try:
            module = importlib.import_module(
                "tokenomics_lab.llm.bedrock_embeddings"
            )
        except ImportError as exc:  # pragma: no cover - needs AWS SDK absent
            raise ValueError(
                "The 'bedrock' embedding implementation is unavailable "
                "(the AWS SDK could not be imported)."
            ) from exc
        kwargs = {}
        if region_name is not None:
            kwargs["region_name"] = region_name
        if model_id is not None:
            kwargs["model_id"] = model_id
        return module.BedrockEmbeddingClient(**kwargs)

    known = ", ".join(available_embedding_names())
    raise ValueError(
        f"Unknown embedding implementation {name!r}. Available: {known}."
    )


__all__ = [
    "available_embedding_names",
    "select_embedding_client",
]
