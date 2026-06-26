"""Unit tests for the swappable Embedding_Client boundary.

Covers the default offline std-lib embedder, the selection factory, and the
AWS-backed Bedrock embedding client (exercised offline via an injected fake
Bedrock Runtime client, so no AWS access or SDK install is required).
"""

import json
import unittest

from tokenomics_lab.llm.bedrock_embeddings import (
    DEFAULT_EMBEDDING_MODEL_ID,
    BedrockEmbeddingClient,
)
from tokenomics_lab.llm.embedding_factory import (
    available_embedding_names,
    select_embedding_client,
)
from tokenomics_lab.shared.embedding_client import (
    EmbeddingClient,
    default_embedding_client,
)
from tokenomics_lab.shared.embeddings import HashingEmbedder
from tokenomics_lab.shared.models import Embedding


class _FakeBody:
    """Mimics the StreamingBody returned in a Bedrock invoke_model response."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class _FakeBedrockClient:
    """A minimal stand-in for a boto3 bedrock-runtime client."""

    def __init__(self, payload=None, error=None) -> None:
        self._payload = payload if payload is not None else {"embedding": [0.1, 0.2, 0.3]}
        self._error = error
        self.calls = []

    def invoke_model(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return {"body": _FakeBody(self._payload)}


class DefaultEmbeddingClientTests(unittest.TestCase):
    """The default offline client is the std-lib hashing embedder."""

    def test_default_is_hashing_embedder(self):
        client = default_embedding_client()
        self.assertIsInstance(client, HashingEmbedder)
        self.assertIsInstance(client, EmbeddingClient)

    def test_default_embed_is_deterministic(self):
        client = default_embedding_client()
        self.assertEqual(client.embed("hello world"), client.embed("hello world"))
        self.assertIsInstance(client.embed("hello world"), Embedding)


class FactorySelectionTests(unittest.TestCase):
    """select_embedding_client maps names to implementations (Req 5.9, 9.5)."""

    def test_none_and_mock_select_the_offline_default(self):
        self.assertIsInstance(select_embedding_client(None), HashingEmbedder)
        self.assertIsInstance(select_embedding_client("mock"), HashingEmbedder)
        self.assertIsInstance(select_embedding_client("  MOCK "), HashingEmbedder)

    def test_available_names_include_mock_and_bedrock(self):
        self.assertIn("mock", available_embedding_names())
        self.assertIn("bedrock", available_embedding_names())

    def test_unknown_name_raises(self):
        with self.assertRaises(ValueError):
            select_embedding_client("nope")


class BedrockEmbeddingClientTests(unittest.TestCase):
    """The Bedrock embedder parses Titan responses (offline via a fake client)."""

    def test_default_model_id_is_titan_v2(self):
        client = BedrockEmbeddingClient(client=_FakeBedrockClient())
        self.assertEqual(client.model_id, DEFAULT_EMBEDDING_MODEL_ID)

    def test_embed_returns_model_vector(self):
        fake = _FakeBedrockClient(payload={"embedding": [1.0, -2.0, 3.5]})
        client = BedrockEmbeddingClient(client=fake)
        result = client.embed("the capital of France")
        self.assertIsInstance(result, Embedding)
        self.assertEqual(result.vector, (1.0, -2.0, 3.5))

    def test_embed_sends_input_text_to_the_model(self):
        fake = _FakeBedrockClient()
        BedrockEmbeddingClient(client=fake).embed("hello")
        self.assertEqual(len(fake.calls), 1)
        body = json.loads(fake.calls[0]["body"])
        self.assertEqual(body, {"inputText": "hello"})
        self.assertEqual(fake.calls[0]["modelId"], DEFAULT_EMBEDDING_MODEL_ID)

    def test_failure_raises_runtime_error(self):
        fake = _FakeBedrockClient(error=RuntimeError("boom"))
        client = BedrockEmbeddingClient(client=fake)
        with self.assertRaises(RuntimeError):
            client.embed("hello")

    def test_missing_embedding_key_raises_runtime_error(self):
        fake = _FakeBedrockClient(payload={"not_embedding": []})
        client = BedrockEmbeddingClient(client=fake)
        with self.assertRaises(RuntimeError):
            client.embed("hello")

    def test_conforms_to_embedding_client_protocol(self):
        client = BedrockEmbeddingClient(client=_FakeBedrockClient())
        self.assertIsInstance(client, EmbeddingClient)

    def test_token_listener_receives_input_token_count(self):
        fake = _FakeBedrockClient(payload={"embedding": [0.1, 0.2], "inputTextTokenCount": 7})
        client = BedrockEmbeddingClient(client=fake)
        seen = []
        client.token_listener = seen.append
        client.embed("hello world")
        self.assertEqual(seen, [7])

    def test_token_listener_defaults_to_zero_when_absent(self):
        fake = _FakeBedrockClient(payload={"embedding": [0.1]})  # no token count
        client = BedrockEmbeddingClient(client=fake)
        seen = []
        client.token_listener = seen.append
        client.embed("hello")
        self.assertEqual(seen, [0])


if __name__ == "__main__":
    unittest.main()
