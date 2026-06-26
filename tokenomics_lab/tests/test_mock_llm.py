"""Unit tests for Mock_LLM and LLM_Client default selection.

These tests cover the "default to Mock_LLM when none selected (5.3); both
implementations exist (5.2)" supporting-example items from the design's
testing strategy, together with Mock_LLM determinism (5.6).

Specifically they verify:

* Mock_LLM determinism -- two identical prompts yield identical generated text
  and identical input and output token counts (Requirement 5.6).
* Default selection -- ``default_llm_client`` and ``select_llm_client(None)``
  both return a Mock_LLM, so the platform uses Mock_LLM when no implementation
  is explicitly selected (Requirement 5.3).
* Both implementations registered/available -- ``available_llm_names`` exposes
  both ``"mock"`` and ``"bedrock"`` (Requirement 5.2). ``Bedrock_LLM`` is a
  lazy slot: its AWS dependency is reached only when it is actually
  constructed, so selecting it never degrades to a Mock_LLM and never touches
  AWS on the default offline path.

All tests use only the standard-library ``unittest`` framework and run fully
offline.

Requirements exercised: 5.2, 5.3, 5.6.
"""

import unittest

from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.llm.factory import (
    DEFAULT_LLM_NAME,
    available_llm_names,
    default_llm_client,
    select_llm_client,
)
from tokenomics_lab.llm.mock_llm import MockLLM
from tokenomics_lab.shared.models import LLMResponse


# A representative spread of prompts: empty, whitespace, short, punctuation,
# multiline, unicode, and longer prose. Reused across determinism checks so the
# guarantees are exercised uniformly.
SAMPLE_PROMPTS = (
    "",
    "   ",
    "hello",
    "What is the capital of France?",
    "Summarize the document in one sentence.",
    "tokens=42; cost: $0.50 (per-call)",
    "line one\nline two\tline three",
    "café déjà vu — em dash and ellipsis…",
    "The quick brown fox jumps over the lazy dog.",
    "naive_pipeline vs optimized_pipeline comparison prompt",
)


class TestMockLLMDeterminism(unittest.TestCase):
    """Identical prompts yield identical text and token counts (5.6)."""

    def test_identical_prompts_produce_identical_text(self):
        llm = MockLLM()
        for prompt in SAMPLE_PROMPTS:
            with self.subTest(prompt=prompt):
                first = llm.generate(prompt)
                for _ in range(10):
                    self.assertEqual(llm.generate(prompt).text, first.text)

    def test_identical_prompts_produce_identical_token_counts(self):
        llm = MockLLM()
        for prompt in SAMPLE_PROMPTS:
            with self.subTest(prompt=prompt):
                first = llm.generate(prompt)
                for _ in range(10):
                    response = llm.generate(prompt)
                    self.assertEqual(response.input_tokens, first.input_tokens)
                    self.assertEqual(response.output_tokens, first.output_tokens)

    def test_determinism_holds_across_separate_instances(self):
        # Generation depends only on the prompt-derived seed, so two distinct
        # Mock_LLM instances must agree for the same prompt.
        first_llm = MockLLM()
        second_llm = MockLLM()
        for prompt in SAMPLE_PROMPTS:
            with self.subTest(prompt=prompt):
                a = first_llm.generate(prompt)
                b = second_llm.generate(prompt)
                self.assertEqual(a, b)

    def test_response_is_llm_response_with_non_negative_counts(self):
        llm = MockLLM()
        for prompt in SAMPLE_PROMPTS:
            with self.subTest(prompt=prompt):
                response = llm.generate(prompt)
                self.assertIsInstance(response, LLMResponse)
                self.assertIsInstance(response.input_tokens, int)
                self.assertIsInstance(response.output_tokens, int)
                self.assertGreaterEqual(response.input_tokens, 0)
                self.assertGreaterEqual(response.output_tokens, 0)

    def test_different_prompts_generally_differ(self):
        # Not a hard requirement, but a sanity check that generation actually
        # depends on the prompt rather than returning a constant.
        llm = MockLLM()
        texts = {llm.generate(p).text for p in SAMPLE_PROMPTS}
        self.assertGreater(len(texts), 1)


class TestDefaultSelection(unittest.TestCase):
    """Mock_LLM is the default when none is selected (5.3)."""

    def test_default_llm_client_is_mock(self):
        client = default_llm_client()
        self.assertIsInstance(client, MockLLM)

    def test_select_with_none_returns_mock(self):
        client = select_llm_client(None)
        self.assertIsInstance(client, MockLLM)

    def test_select_with_no_argument_returns_mock(self):
        client = select_llm_client()
        self.assertIsInstance(client, MockLLM)

    def test_default_name_is_mock(self):
        self.assertEqual(DEFAULT_LLM_NAME, "mock")

    def test_explicit_mock_selection_returns_mock(self):
        # Name matching is case-insensitive and whitespace-insensitive.
        for name in ("mock", "MOCK", "  Mock  "):
            with self.subTest(name=name):
                self.assertIsInstance(select_llm_client(name), MockLLM)

    def test_default_client_satisfies_llm_client_protocol(self):
        # The protocol is runtime_checkable, so the default must structurally
        # satisfy the single-operation LLM_Client interface.
        client = default_llm_client()
        self.assertIsInstance(client, LLMClient)


class TestImplementationsRegistered(unittest.TestCase):
    """Both Mock_LLM and Bedrock_LLM are registered/available (5.2)."""

    def test_available_names_include_mock_and_bedrock(self):
        names = available_llm_names()
        self.assertIn("mock", names)
        self.assertIn("bedrock", names)

    def test_available_names_are_unique_and_sorted(self):
        names = available_llm_names()
        self.assertEqual(list(names), sorted(names))
        self.assertEqual(len(names), len(set(names)))

    def test_bedrock_is_a_lazy_slot_not_a_mock_fallback(self):
        # "bedrock" is a registered selection name (Requirement 5.2). The AWS
        # SDK is touched only when Bedrock is actually constructed, never on
        # the default offline path (AWS isolation). Selecting it must NOT
        # silently fall back to a Mock_LLM: it either yields a real
        # Bedrock_LLM (when boto3 is importable) or raises while reaching the
        # AWS dependency (ImportError/ValueError when boto3 is absent). This
        # assertion is deterministic and offline -- it does not require boto3
        # to be installed and never issues an AWS request.
        self.assertIn("bedrock", available_llm_names())

        try:
            client = select_llm_client("bedrock")
        except (ImportError, ValueError):
            # boto3 unavailable: the lazy AWS dependency was reached only on
            # construction, exactly as the isolation boundary intends.
            pass
        else:
            # boto3 available: a real Bedrock_LLM is constructed, and crucially
            # selection did not degrade into the Mock default.
            self.assertNotIsInstance(client, MockLLM)
            self.assertEqual(getattr(client, "name", None), "bedrock")

    def test_unknown_implementation_is_rejected(self):
        with self.assertRaises(ValueError):
            select_llm_client("does-not-exist")


if __name__ == "__main__":
    unittest.main()
