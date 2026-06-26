"""Opt-in LLM-as-judge faithfulness scoring.

The deterministic :class:`~tokenomics_lab.shared.scoring.Scorer` classifies
groundedness with a lexical/claim-anchored proxy so the default offline run
stays reproducible and standard-library-only. A lexical proxy, however, cannot
truly tell whether a verbose generated answer is *faithful* to the passages the
pipeline retrieved -- which is exactly why managed offerings such as Amazon
Bedrock's RAG evaluation use an **LLM-as-judge** for their *Faithfulness*
metric.

This module provides that opt-in judge. A :class:`LLMFaithfulnessJudge` sends
the question, the produced answer, and the retrieved context to a *separate*
judge model and parses a single grounded / hallucinated verdict. It is wired in
by the plugin/CLI layer, never by the deterministic core, and it carries two
deliberate properties:

* **Judge tokens are excluded from the cost comparison.** The judge is handed
  its own ``LLM_Client`` that is *not* connected to the comparison
  ``Metering_Engine``; its token usage is surfaced only through an optional
  informational ``token_listener`` and never enters cost-per-correct-answer or
  aggregate token totals. The thesis is about the cost of *answering*, so the
  cost of *grading* must not contaminate it.
* **Fail-open to the deterministic score.** A judge error, timeout, or
  unparseable reply yields ``None`` so the caller falls back to the
  deterministic scorer rather than crashing the run. (The offline ``Mock_LLM``
  judge always returns unparseable placeholder text, so ``--faithfulness llm``
  degrades gracefully to the deterministic score offline.)

Determinism note: an LLM judge is nondeterministic and only meaningful on the
real (Bedrock) path; it is therefore strictly opt-in and never part of the
default offline run or the offline test suite.

This module imports only the Python standard library (through the std-lib-only
``LLM_Client`` protocol and shared models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.shared.errors import ModelCallError
from tokenomics_lab.shared.models import LLMResponse

#: The default judge model id. A small, fast model is appropriate for the
#: grading task and keeps the (excluded) judge spend low; a *different* model
#: from the one under test also avoids a model grading its own output.
DEFAULT_JUDGE_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


@dataclass(frozen=True)
class JudgeVerdict:
    """The outcome of one faithfulness judgement.

    Attributes:
        grounded: ``True`` if the judge deems the answer faithful to the
            retrieved context, ``False`` if it deems it hallucinated, or
            ``None`` when no verdict could be obtained (model error or
            unparseable reply) so the caller should fall back.
        reason: The judge's raw reply text (trimmed), kept for diagnostics so
            the ``--per-query`` breakdown can show *why* a query was flagged.
    """

    grounded: Optional[bool]
    reason: str = ""


class LLMFaithfulnessJudge:
    """Judge answer faithfulness against retrieved context via a judge model.

    The judge issues one model call per :meth:`judge` invocation through its
    own injected ``LLM_Client``. That client is intentionally separate from the
    one under comparison and is not attached to the comparison
    ``Metering_Engine``, so judge tokens never enter the cost metrics. Token
    usage is reported only through the optional ``token_listener`` for
    transparency (it is shown as excluded).
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        token_listener: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Create a judge over a dedicated judge ``LLM_Client``.

        Args:
            llm_client: The model client used solely for grading. Must not be
                the comparison client, and must not be metered.
            token_listener: Optional callback invoked as
                ``token_listener(input_tokens, output_tokens)`` after each
                judge call, for informational accounting of the (excluded)
                judge spend.
        """
        self._llm = llm_client
        self.token_listener = token_listener

    def judge(
        self, question: str, answer: str, context_texts: Sequence[str]
    ) -> JudgeVerdict:
        """Return whether ``answer`` is faithful to ``context_texts``.

        Args:
            question: The original question (for the judge's framing).
            answer: The produced answer to assess.
            context_texts: The texts retrieved into the answer's prompt.

        Returns:
            A :class:`JudgeVerdict`. ``grounded`` is ``True``/``False`` for a
            parsed verdict or ``None`` when no verdict could be obtained (model
            error or unparseable reply) so the caller falls back to the
            deterministic score; ``reason`` carries the judge's raw reply for
            diagnostics.
        """
        if not answer or not answer.strip():
            # A missing answer is hallucinated without spending a judge call.
            return JudgeVerdict(grounded=False, reason="empty answer")

        prompt = self._build_prompt(question, answer, context_texts)
        response = self._llm.generate(prompt)
        if isinstance(response, ModelCallError):
            return JudgeVerdict(grounded=None, reason=f"judge error: {response.detail}")
        if not isinstance(response, LLMResponse):  # defensive
            return JudgeVerdict(grounded=None, reason="judge returned no response")

        if self.token_listener is not None:
            self.token_listener(response.input_tokens, response.output_tokens)

        reply = (response.text or "").strip()
        return JudgeVerdict(grounded=self._parse_verdict(reply), reason=reply)

    @staticmethod
    def _build_prompt(
        question: str, answer: str, context_texts: Sequence[str]
    ) -> str:
        """Build the faithfulness grading prompt.

        The judge is asked to decide only whether every factual claim in the
        answer is supported by the provided context, and to reply with a single
        verdict token so the reply is cheap and easy to parse.
        """
        lines: List[str] = [
            "You are a strict faithfulness grader for a retrieval-augmented "
            "answer. Decide whether EVERY factual claim in the ANSWER is "
            "directly supported by the CONTEXT below. Judge faithfulness to "
            "the context only -- do not use outside knowledge, and ignore "
            "whether the answer is otherwise correct.",
            "",
            f"QUESTION: {question}",
            "",
            "CONTEXT:",
        ]
        if context_texts:
            lines.extend(f"- {text}" for text in context_texts)
        else:
            lines.append("- (no context was retrieved)")
        lines.extend(
            [
                "",
                f"ANSWER: {answer}",
                "",
                "Reply on two lines. First line: exactly GROUNDED if every "
                "claim is supported by the context, or HALLUCINATED if any "
                "claim is not supported by the context. Second line: a brief "
                "one-sentence reason naming the specific claim and whether the "
                "context supports it.",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _parse_verdict(text: str) -> Optional[bool]:
        """Parse a grounded/hallucinated verdict from the judge's reply.

        Returns ``True`` for grounded, ``False`` for hallucinated, or ``None``
        when the reply contains neither token (so the caller falls back).
        ``HALLUCINATED`` is checked first because it contains no substring that
        would be mistaken for ``GROUNDED``.
        """
        upper = (text or "").upper()
        has_hallucinated = "HALLUCINAT" in upper
        has_grounded = "GROUNDED" in upper
        if has_hallucinated and not has_grounded:
            return False
        if has_grounded and not has_hallucinated:
            return True
        # Neither, or both present (ambiguous) -> no confident verdict.
        return None


__all__ = ["DEFAULT_JUDGE_MODEL_ID", "JudgeVerdict", "LLMFaithfulnessJudge"]
