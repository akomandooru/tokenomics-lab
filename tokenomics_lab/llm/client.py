"""The single swappable LLM_Client interface.

Every model call in the platform flows through one operation defined here:
``generate(prompt) -> LLMResponse``. The :class:`LLMClient` protocol captures
that contract structurally so any conforming implementation -- ``Mock_LLM``
(default, standard-library-only) or ``Bedrock_LLM`` (real AWS path) -- can be
swapped in without the rest of the platform knowing which one is active
(Requirement 5.1).

The protocol returns an :class:`~tokenomics_lab.shared.models.LLMResponse`
carrying the generated text and the input/output token counts, each a
non-negative integer (enforced by ``LLMResponse`` itself).

This module imports only the Python standard library.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from tokenomics_lab.shared.models import LLMResponse


@runtime_checkable
class LLMClient(Protocol):
    """The single swappable interface for language model calls.

    An ``LLMClient`` exposes exactly one operation, :meth:`generate`, which
    accepts a prompt and returns the generated text together with non-negative
    input and output token counts (Requirement 5.1). The platform defaults to
    ``Mock_LLM`` when no implementation is explicitly selected (Requirement
    5.3) and supports ``Bedrock_LLM`` as the real evaluation path
    (Requirement 5.2).

    The protocol is ``runtime_checkable`` so the selection factory and tests
    can confirm an object satisfies the interface, but conformance is
    structural: any object providing a compatible ``generate`` method is an
    ``LLMClient``.
    """

    def generate(self, prompt: str) -> LLMResponse:
        """Accept a prompt and return generated text plus token counts.

        Args:
            prompt: The prompt text to send to the model.

        Returns:
            An :class:`LLMResponse` with the generated ``text`` and
            non-negative ``input_tokens`` and ``output_tokens`` counts.
        """
        ...


__all__ = ["LLMClient"]
