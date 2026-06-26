"""Unit tests for Tokenizer determinism.

These tests cover the "Tokenizer determinism (9.2)" item from the design's
testing strategy: the same input yields the same token count across repeated
calls, and the count is identical whether the tokenizer is invoked from the
Naive_Pipeline or the Optimized_Pipeline path.

The Tokenizer exposes a single deterministic, standard-library-only algorithm
(``normalize`` / ``tokenize`` / ``count_tokens``) that is shared by both
pipelines. Because the algorithm is a pure function with no caller-specific
state, "Naive vs. Optimized invocation" is modeled here as invoking the same
shared functions from two independent call sites and asserting that the
results are identical regardless of caller.

All tests use only the standard-library ``unittest`` framework and run fully
offline.

Requirements exercised: 9.2 (deterministic, identical counts across repeated
runs and identical across the Naive and Optimized pipelines).
"""

import unittest

from tokenomics_lab.shared import count_tokens, normalize, tokenize


# A representative spread of inputs: empty, whitespace-only, words, mixed
# case, punctuation, numbers, unicode whitespace, and longer prose. The same
# set is reused by every determinism check so the guarantees are exercised
# uniformly.
SAMPLE_INPUTS = (
    "",
    "   ",
    "\t\n  \r",
    "hello",
    "Hello",
    "HELLO",
    "hello world",
    "  hello   world  ",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "tokens=42; cost: $0.50 (per-call)",
    "line one\nline two\tline three",
    "naive_pipeline vs optimized_pipeline",
    "Repeated repeated REPEATED words words",
    "café déjà vu — em dash and ellipsis…",
)


def _naive_pipeline_invocation(text):
    """Count tokens the way a Naive_Pipeline caller would.

    The Naive and Optimized paths both reach the identical shared tokenizer;
    this helper exists only to represent a distinct call site so the test can
    assert caller-independence.
    """
    return count_tokens(text)


def _optimized_pipeline_invocation(text):
    """Count tokens the way an Optimized_Pipeline caller would.

    Mirror of :func:`_naive_pipeline_invocation` from a separate call site.
    """
    return count_tokens(text)


class TestTokenizerRepeatedCallDeterminism(unittest.TestCase):
    """Identical input yields identical counts across repeated calls (9.2)."""

    def test_count_tokens_is_stable_across_repeated_calls(self):
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                first = count_tokens(text)
                # Call many times to surface any hidden mutable state or
                # nondeterminism; every call must return the same value.
                for _ in range(50):
                    self.assertEqual(count_tokens(text), first)

    def test_tokenize_is_stable_across_repeated_calls(self):
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                first = tokenize(text)
                for _ in range(50):
                    self.assertEqual(tokenize(text), first)

    def test_normalize_is_stable_across_repeated_calls(self):
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                first = normalize(text)
                for _ in range(50):
                    self.assertEqual(normalize(text), first)

    def test_count_matches_token_list_length(self):
        # The count is defined as the number of token units, so it must equal
        # the length of the tokenized list for every input.
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                self.assertEqual(count_tokens(text), len(tokenize(text)))

    def test_counts_are_non_negative_integers(self):
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                count = count_tokens(text)
                self.assertIsInstance(count, int)
                self.assertGreaterEqual(count, 0)


class TestTokenizerCrossPipelineDeterminism(unittest.TestCase):
    """Counts are identical across Naive vs. Optimized invocation (9.2)."""

    def test_naive_and_optimized_invocations_match(self):
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                naive = _naive_pipeline_invocation(text)
                optimized = _optimized_pipeline_invocation(text)
                self.assertEqual(naive, optimized)

    def test_cross_pipeline_match_holds_under_repetition(self):
        # Interleave the two call sites repeatedly to ensure ordering of calls
        # never affects the shared algorithm's output.
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                for _ in range(25):
                    self.assertEqual(
                        _naive_pipeline_invocation(text),
                        _optimized_pipeline_invocation(text),
                    )

    def test_same_algorithm_for_input_and_output_token_roles(self):
        # The single algorithm is reused for prompt input tokens, mock output
        # tokens, and chunk token lengths. Counting the same text in any role
        # must yield the same value, since there is one shared function.
        for text in SAMPLE_INPUTS:
            with self.subTest(text=text):
                as_prompt = count_tokens(text)
                as_output = count_tokens(text)
                as_chunk_length = count_tokens(text)
                self.assertEqual(as_prompt, as_output)
                self.assertEqual(as_output, as_chunk_length)


class TestTokenizerKnownExamples(unittest.TestCase):
    """Concrete expected counts pin down the algorithm's behavior."""

    def test_empty_and_whitespace_only_count_zero(self):
        self.assertEqual(count_tokens(""), 0)
        self.assertEqual(count_tokens("   "), 0)
        self.assertEqual(count_tokens("\t\n  \r"), 0)

    def test_case_and_whitespace_insensitivity(self):
        # Normalization lowercases and collapses whitespace, so these variants
        # all produce identical counts.
        variants = ["hello world", "Hello World", "  hello   world  ", "HELLO\tWORLD"]
        counts = {count_tokens(v) for v in variants}
        self.assertEqual(counts, {2})

    def test_punctuation_counts_as_individual_units(self):
        # "hello" + "," + "world" + "!" -> 4 units.
        self.assertEqual(count_tokens("Hello, world!"), 4)

    def test_words_and_numbers(self):
        self.assertEqual(count_tokens("the quick brown fox"), 4)
        self.assertEqual(count_tokens("abc 123 def"), 3)


if __name__ == "__main__":
    unittest.main()
