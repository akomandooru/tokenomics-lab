"""Bedrock_Embeddings: the real, AWS-backed Embedding_Client implementation.

``BedrockEmbeddingClient`` produces genuine semantic embeddings by calling an
Amazon Bedrock embedding model (Amazon Titan Text Embeddings). Together with
:mod:`tokenomics_lab.llm.bedrock_llm` it is one of the only modules permitted to
import the AWS SDK or touch AWS services (Requirements 5.9, 9.5); every other
module depends solely on the Python standard library. To preserve that
boundary, ``boto3`` is imported *lazily inside this module* — never at import
time — so merely importing :mod:`tokenomics_lab` (the default offline path with
the std-lib hashing embedder) never requires ``boto3``.

Why this exists: the default std-lib hashing embedder carries no semantic
signal, so retrieval over it is essentially lexical noise. A real embedding
model maps a question and the passage that answers it close together in vector
space even without shared tokens, which is what makes the retrieval — and
therefore the Naive-vs-Optimized comparison — realistic.

This module depends on the AWS SDK only; it is the embedding counterpart to
``Bedrock_LLM``.
"""

from __future__ import annotations

import json
from typing import Callable, Optional

from tokenomics_lab.shared.models import Embedding

#: Default Bedrock embedding model: Amazon Titan Text Embeddings V2.
DEFAULT_EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"

#: Per-call timeout in seconds, matching the Bedrock_LLM convention.
DEFAULT_TIMEOUT_SECONDS = 30

_BEDROCK_RUNTIME_SERVICE = "bedrock-runtime"


class BedrockEmbeddingClient:
    """AWS Bedrock-backed implementation of the ``EmbeddingClient`` protocol.

    Conforms structurally to
    :class:`~tokenomics_lab.shared.embedding_client.EmbeddingClient`: it exposes
    a single :meth:`embed` operation returning a fixed-dimension
    :class:`Embedding`. The AWS SDK is imported lazily when an instance is
    constructed, keeping AWS out of the default offline path entirely
    (Requirements 5.9, 9.5).
    """

    name = "bedrock"

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
        *,
        region_name: Optional[str] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        client: Optional[object] = None,
    ) -> None:
        """Construct a Bedrock embedding client.

        Args:
            model_id: The Bedrock embedding model identifier. Defaults to
                Amazon Titan Text Embeddings V2.
            region_name: Optional AWS region; when omitted the SDK resolves it
                from the standard environment/configuration chain.
            timeout_seconds: Per-call connect/read timeout.
            client: An optional pre-built Bedrock Runtime client (a test seam);
                when provided the AWS SDK is not imported here.
        """
        self._model_id = model_id
        self._region_name = region_name
        self._timeout_seconds = timeout_seconds
        self._client = client if client is not None else self._build_client()
        #: Optional callback invoked with the service-reported input token count
        #: of each embed call, so a caller can meter embedding token usage. The
        #: std-lib embedder reports no tokens; this is Bedrock-only.
        self.token_listener: Optional[Callable[[int], None]] = None

    @property
    def model_id(self) -> str:
        """The configured Bedrock embedding model identifier."""
        return self._model_id

    def _build_client(self) -> object:
        """Create a Bedrock Runtime client (lazy, module-confined AWS import)."""
        import boto3  # Lazy AWS import (Requirements 5.9, 9.5).
        from botocore.config import Config

        config = Config(
            connect_timeout=self._timeout_seconds,
            read_timeout=self._timeout_seconds,
            retries={"max_attempts": 1, "mode": "standard"},
        )
        return boto3.client(
            _BEDROCK_RUNTIME_SERVICE,
            region_name=self._region_name,
            config=config,
        )

    def embed(self, text: str) -> Embedding:
        """Return a real semantic embedding for ``text`` via Bedrock Titan.

        Args:
            text: The text to embed.

        Returns:
            An :class:`Embedding` whose vector is the model-reported embedding.

        Raises:
            RuntimeError: If the Bedrock call fails or the response lacks an
                embedding. Raising (rather than returning a typed error) lets
                the failure propagate as a pipeline execution error, since a
                run cannot proceed without embeddings.
        """
        body = json.dumps({"inputText": text})
        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                body=body,
                accept="application/json",
                contentType="application/json",
            )
            payload = json.loads(response["body"].read())
            vector = payload["embedding"]
            input_tokens = int(payload.get("inputTextTokenCount", 0))
        except Exception as exc:  # noqa: BLE001 - surface as a pipeline failure
            raise RuntimeError(
                f"Bedrock embedding call failed for model {self._model_id!r}: {exc}"
            ) from exc

        if self.token_listener is not None:
            self.token_listener(input_tokens)
        return Embedding(vector=tuple(float(component) for component in vector))


__all__ = [
    "BedrockEmbeddingClient",
    "DEFAULT_EMBEDDING_MODEL_ID",
    "DEFAULT_TIMEOUT_SECONDS",
]
