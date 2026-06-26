"""Deterministic approximate tokenizer for Tokenomics Lab.

This module implements the Tokenizer described in the "Tokenizer Model"
section of the design document. Tokenization is an approximate, standard-
library-only estimate: text is normalized (lowercased and whitespace-
collapsed) and split on a fixed regex of word and punctuation boundaries; the
token count is the number of resulting units.

A single deterministic algorithm is exposed and reused everywhere a token
count is needed -- prompt input tokens, mock output tokens, and chunk token
lengths -- so identical input always yields identical counts and the count is
identical whether invoked from the Naive_Pipeline or the Optimized_Pipeline
(Requirements 9.1, 9.2).

Determinism discipline: there is no wall-clock-dependent logic and no
randomness here. The module imports only the Python standard library.
"""

from __future__ import annotations

import re
from typing import List

# Fixed token boundary regex. Each match is one token unit:
#   * ``\w+`` captures runs of word characters (letters, digits, underscore),
#     covering words and numbers; and
#   * ``[^\w\s]`` captures a single non-word, non-whitespace character,
#     treating each punctuation mark as its own unit.
# The pattern is a module-level constant compiled once so the same fixed
# algorithm is shared by every caller. Whitespace is never a token because it
# is excluded by both alternatives.
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")

# Collapses any run of Unicode whitespace into a single space during
# normalization.
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Normalize text for deterministic tokenization.

    Normalization lowercases the text and collapses every run of whitespace
    into a single space, then strips leading and trailing whitespace. This
    makes token counts insensitive to case and to incidental whitespace
    differences while remaining fully deterministic.

    Args:
        text: The input text to normalize.

    Returns:
        The lowercased, whitespace-collapsed text.
    """
    return _WHITESPACE_PATTERN.sub(" ", text.lower()).strip()


def tokenize(text: str) -> List[str]:
    """Split text into deterministic token units.

    The text is normalized and then split on the fixed word/punctuation
    boundary regex. Word runs and individual punctuation marks each count as a
    single unit; whitespace is never a unit.

    Args:
        text: The input text to tokenize.

    Returns:
        The ordered list of token units. Empty for empty or whitespace-only
        input.
    """
    return _TOKEN_PATTERN.findall(normalize(text))


def count_tokens(text: str) -> int:
    """Return the deterministic token count for ``text``.

    This is the single algorithm reused for prompt input tokens, mock output
    tokens, and chunk token lengths. Identical input always yields an
    identical, non-negative count across repeated calls and across both
    pipelines (Requirements 9.1, 9.2).

    Args:
        text: The input text to count tokens for.

    Returns:
        The number of token units as a non-negative integer.
    """
    return len(tokenize(text))


__all__ = ["normalize", "tokenize", "count_tokens"]
