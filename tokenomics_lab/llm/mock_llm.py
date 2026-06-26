"""Mock_LLM: the default, offline, deterministic LLM_Client.

``Mock_LLM`` is the standard-library-only default implementation of
:class:`~tokenomics_lab.llm.client.LLMClient`. It runs entirely offline with
no network access (Requirements 5.4) and is fully deterministic: two identical
prompts always yield identical generated text and identical input and output
token counts (Requirement 5.6).

Determinism is achieved without any wall-clock or unseeded randomness. The
generated text is derived from a stable :mod:`hashlib` digest of the prompt:
that digest seeds a :class:`random.Random` instance which then selects words
from a fixed vocabulary. Because the seed is a pure function of the prompt, the
output is reproducible across processes and runs. Token counts are produced by
the shared deterministic :func:`~tokenomics_lab.shared.tokenizer.count_tokens`
-- over the prompt for ``input_tokens`` and over the generated text for
``output_tokens`` (Requirement 5.5).

This module imports only the Python standard library.
"""

from __future__ import annotations

import hashlib
import random
from typing import Sequence

from tokenomics_lab.shared.models import LLMResponse
from tokenomics_lab.shared.tokenizer import count_tokens

# A small fixed vocabulary used to synthesize plausible-looking answer text.
# The contents are arbitrary; what matters is that the list is constant so that
# generation depends only on the prompt-derived seed and never on anything
# external. Keeping it module-level ensures every Mock_LLM instance draws from
# the same words.
_VOCABULARY: Sequence[str] = (
    "platform",
    "data",
    "token",
    "context",
    "pipeline",
    "model",
    "answer",
    "signal",
    "vector",
    "record",
    "policy",
    "result",
    "value",
    "cost",
    "quality",
    "metric",
    "source",
    "cache",
    "evidence",
    "summary",
)

# Bounds on the number of words in the generated text. Both endpoints are
# inclusive. The actual length within this range is itself derived from the
# prompt seed, so it is deterministic per prompt while still varying across
# different prompts.
_MIN_WORDS = 12
_MAX_WORDS = 48


def _seed_from_prompt(prompt: str) -> int:
    """Derive a stable integer seed from ``prompt``.

    Uses a SHA-256 digest so the mapping from prompt to seed is deterministic
    and stable across processes and Python runs (unlike the salted built-in
    ``hash``). The full digest is interpreted as a big-endian integer.

    Args:
        prompt: The prompt text.

    Returns:
        A non-negative integer seed determined solely by ``prompt``.
    """
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return int.from_bytes(digest, byteorder="big")


def _generate_text(prompt: str) -> str:
    """Produce deterministic generated text for ``prompt``.

    The prompt seeds a local :class:`random.Random` instance (never the global
    RNG), which selects a deterministic number of words from the fixed
    vocabulary. Identical prompts therefore always yield identical text.

    Args:
        prompt: The prompt text.

    Returns:
        The synthesized generated text.
    """
    rng = random.Random(_seed_from_prompt(prompt))
    word_count = rng.randint(_MIN_WORDS, _MAX_WORDS)
    words = [rng.choice(_VOCABULARY) for _ in range(word_count)]
    return " ".join(words)


class MockLLM:
    """Deterministic, offline, standard-library-only LLM_Client.

    Implements the :class:`~tokenomics_lab.llm.client.LLMClient` protocol. For
    a given prompt it returns the same text and the same token counts every
    time (Requirement 5.6). Input tokens are counted over the prompt and output
    tokens over the generated text using the shared Tokenizer (Requirement
    5.5), so the counts are consistent with the rest of the platform.
    """

    #: Stable identifier for this implementation, used by the selection factory.
    name = "mock"

    def generate(self, prompt: str) -> LLMResponse:
        """Generate deterministic text and token counts for ``prompt``.

        Args:
            prompt: The prompt text to "send" to the mock model.

        Returns:
            An :class:`LLMResponse` whose ``text`` is deterministically derived
            from ``prompt`` and whose ``input_tokens`` / ``output_tokens`` are
            the shared-tokenizer counts of the prompt and the generated text
            respectively. Both counts are non-negative integers.
        """
        text = _generate_text(prompt)
        input_tokens = count_tokens(prompt)
        output_tokens = count_tokens(text)
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


__all__ = ["MockLLM"]
