"""Unit tests for Bedrock_LLM behavior, fully offline with a mocked AWS client.

These tests cover the supporting-example items from the design's testing
strategy for the AWS-backed LLM_Client:

* The model identifier defaults to **Anthropic Claude Sonnet 4.6**
  (Requirement 5.10).
* On success, :meth:`BedrockLLM.generate` returns an
  :class:`~tokenomics_lab.shared.models.LLMResponse` carrying the input and
  output token counts **reported by the model service** (Requirements 5.10,
  5.11) -- mirroring the Mock_LLM success shape.
* On timeout or any other failure, and on a response missing token usage,
  :meth:`generate` returns a typed
  :class:`~tokenomics_lab.shared.errors.ModelCallError` with **no token
  counts** -- an explicit returned value rather than a raised exception
  (Requirement 5.12).

The AWS dependency is never exercised: a fake Bedrock Runtime client is
injected through the ``client=`` constructor seam, so ``boto3`` is neither
required nor imported (the lazy ``_build_client`` path is never reached). All
tests use only the standard-library ``unittest`` framework and run fully
offline.

Requirements exercised: 5.10, 5.12.
"""

import unittest
from typing import Optional

from tokenomics_lab.llm.bedrock_llm import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_NAME,
    DEFAULT_TIMEOUT_SECONDS,
    BedrockLLM,
)
from tokenomics_lab.shared.errors import ModelCallError
from tokenomics_lab.shared.models import LLMResponse


def _converse_response(
    text: str = "The capital of France is Paris.",
    input_tokens: Optional[int] = 12,
    output_tokens: Optional[int] = 7,
) -> dict:
    """Build a well-formed Bedrock ``Converse`` response payload.

    Mirrors the shape Bedrock_LLM reads from: ``response["usage"]`` for token
    counts and ``response["output"]["message"]["content"][..]["text"]`` for the
    generated text.
    """
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": text}],
            }
        },
        "usage": {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "totalTokens": (input_tokens or 0) + (output_tokens or 0),
        },
        "stopReason": "end_turn",
    }


class _RecordingFakeClient:
    """A fake Bedrock Runtime client whose ``converse`` returns a fixed payload.

    Records the keyword arguments of the last call so tests can assert that
    Bedrock_LLM passed through the configured ``modelId`` and a well-formed
    ``messages`` structure.
    """

    def __init__(self, response: dict) -> None:
        self._response = response
        self.calls = []

    def converse(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return self._response


class _RaisingFakeClient:
    """A fake client whose ``converse`` always raises a given exception."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.calls = []

    def converse(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        raise self._exc


class _ReadTimeoutError(Exception):
    """Stand-in for botocore's ReadTimeoutError.

    Bedrock_LLM detects timeouts by checking whether the exception's type name
    contains ``"Timeout"`` (so it need not import the botocore hierarchy). This
    custom type reproduces that signal without depending on AWS libraries.
    """


class TestDefaultModelId(unittest.TestCase):
    """The model id defaults to Anthropic Claude Sonnet 4.6 (5.10)."""

    def test_default_model_name_is_claude_sonnet_4_6(self):
        self.assertEqual(DEFAULT_MODEL_NAME, "Anthropic Claude Sonnet 4.6")

    def test_instance_default_model_id_matches_constant(self):
        # Pass a fake client so the lazy boto3-importing _build_client path is
        # never reached: the default model id is verified entirely offline.
        llm = BedrockLLM(client=_RecordingFakeClient(_converse_response()))
        self.assertEqual(llm.model_id, DEFAULT_MODEL_ID)

    def test_default_model_id_is_the_sonnet_4_6_handle(self):
        # The default is the cross-region inference profile id (``us.`` prefix),
        # which is how Bedrock invokes Claude Sonnet 4.6.
        self.assertEqual(DEFAULT_MODEL_ID, "us.anthropic.claude-sonnet-4-6")

    def test_default_timeout_is_thirty_seconds(self):
        llm = BedrockLLM(client=_RecordingFakeClient(_converse_response()))
        self.assertEqual(DEFAULT_TIMEOUT_SECONDS, 30)
        self.assertEqual(llm.timeout_seconds, 30)

    def test_explicit_model_id_overrides_default(self):
        custom = "anthropic.some-other-model-v1:0"
        llm = BedrockLLM(custom, client=_RecordingFakeClient(_converse_response()))
        self.assertEqual(llm.model_id, custom)

    def test_generate_uses_default_model_id_in_converse_call(self):
        fake = _RecordingFakeClient(_converse_response())
        llm = BedrockLLM(client=fake)
        llm.generate("What is the capital of France?")
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["modelId"], DEFAULT_MODEL_ID)


class TestGenerateSuccess(unittest.TestCase):
    """Success returns an LLMResponse with service-reported token counts (5.11)."""

    def test_success_returns_llm_response(self):
        fake = _RecordingFakeClient(_converse_response())
        llm = BedrockLLM(client=fake)
        result = llm.generate("hello")
        self.assertIsInstance(result, LLMResponse)

    def test_success_carries_service_reported_token_counts(self):
        fake = _RecordingFakeClient(
            _converse_response(text="Paris.", input_tokens=21, output_tokens=4)
        )
        llm = BedrockLLM(client=fake)
        result = llm.generate("Where is Paris?")
        self.assertIsInstance(result, LLMResponse)
        self.assertEqual(result.text, "Paris.")
        self.assertEqual(result.input_tokens, 21)
        self.assertEqual(result.output_tokens, 4)

    def test_success_concatenates_multiple_text_blocks(self):
        response = _converse_response()
        response["output"]["message"]["content"] = [
            {"text": "Hello, "},
            {"text": "world."},
        ]
        llm = BedrockLLM(client=_RecordingFakeClient(response))
        result = llm.generate("greet")
        self.assertIsInstance(result, LLMResponse)
        self.assertEqual(result.text, "Hello, world.")

    def test_success_passes_prompt_as_user_message(self):
        fake = _RecordingFakeClient(_converse_response())
        llm = BedrockLLM(client=fake)
        llm.generate("a prompt")
        messages = fake.calls[0]["messages"]
        self.assertEqual(messages, [{"role": "user", "content": [{"text": "a prompt"}]}])


class TestGenerateTimeout(unittest.TestCase):
    """A timeout returns a ModelCallError with no token counts (5.12)."""

    def test_timeout_returns_model_call_error(self):
        fake = _RaisingFakeClient(_ReadTimeoutError("read timed out"))
        llm = BedrockLLM(client=fake)
        result = llm.generate("slow prompt")
        self.assertIsInstance(result, ModelCallError)

    def test_timeout_error_carries_no_token_counts(self):
        fake = _RaisingFakeClient(_ReadTimeoutError("read timed out"))
        llm = BedrockLLM(client=fake)
        result = llm.generate("slow prompt")
        self.assertIsInstance(result, ModelCallError)
        # The typed error has no token-count fields at all -- the only carried
        # context is the human message and the failure cause.
        self.assertFalse(hasattr(result, "input_tokens"))
        self.assertFalse(hasattr(result, "output_tokens"))

    def test_timeout_error_is_returned_not_raised(self):
        fake = _RaisingFakeClient(_ReadTimeoutError("read timed out"))
        llm = BedrockLLM(client=fake)
        try:
            result = llm.generate("slow prompt")
        except Exception as exc:  # pragma: no cover - defensive
            self.fail(f"generate raised instead of returning an error: {exc!r}")
        self.assertIsInstance(result, ModelCallError)

    def test_timeout_error_identifies_timeout_cause(self):
        fake = _RaisingFakeClient(_ReadTimeoutError("read timed out"))
        llm = BedrockLLM(client=fake)
        result = llm.generate("slow prompt")
        self.assertIsInstance(result, ModelCallError)
        # The message names the timeout and the cause records the exception.
        self.assertIn("timeout", result.message.lower())
        self.assertIn("_ReadTimeoutError", result.cause)


class TestGenerateFailure(unittest.TestCase):
    """Generic failures and missing usage return a ModelCallError (5.12)."""

    def test_generic_exception_returns_model_call_error(self):
        fake = _RaisingFakeClient(RuntimeError("service unavailable"))
        llm = BedrockLLM(client=fake)
        result = llm.generate("a prompt")
        self.assertIsInstance(result, ModelCallError)
        self.assertFalse(hasattr(result, "input_tokens"))
        self.assertFalse(hasattr(result, "output_tokens"))
        self.assertIn("RuntimeError", result.cause)

    def test_missing_usage_block_returns_model_call_error(self):
        response = _converse_response()
        del response["usage"]
        llm = BedrockLLM(client=_RecordingFakeClient(response))
        result = llm.generate("a prompt")
        self.assertIsInstance(result, ModelCallError)
        self.assertFalse(hasattr(result, "input_tokens"))
        self.assertFalse(hasattr(result, "output_tokens"))

    def test_missing_token_count_returns_model_call_error(self):
        # Usage block present but a count is None -> treated as a failed call.
        response = _converse_response(input_tokens=None)
        llm = BedrockLLM(client=_RecordingFakeClient(response))
        result = llm.generate("a prompt")
        self.assertIsInstance(result, ModelCallError)

    def test_missing_content_returns_model_call_error(self):
        response = _converse_response()
        del response["output"]
        llm = BedrockLLM(client=_RecordingFakeClient(response))
        result = llm.generate("a prompt")
        self.assertIsInstance(result, ModelCallError)

    def test_failure_error_message_references_model_id(self):
        fake = _RaisingFakeClient(RuntimeError("boom"))
        llm = BedrockLLM(client=fake)
        result = llm.generate("a prompt")
        self.assertIsInstance(result, ModelCallError)
        self.assertIn(DEFAULT_MODEL_ID, result.message)


if __name__ == "__main__":
    unittest.main()
