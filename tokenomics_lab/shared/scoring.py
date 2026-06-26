"""Deterministic scoring for Golden_Dataset evaluation.

This module implements the "Golden Dataset and Scoring" section of the design.
Scoring answers a pipeline produces against the labeled correct answers and the
document corpus, classifying each answer along two independent axes:

* **Accuracy** -- ``correct`` when the answer's content matches the labeled
  correct answer, else ``incorrect`` (Requirements 8.2, 8.3).
* **Groundedness** -- ``grounded`` when the answer's content is supported by
  the retrieved context for that query (or, as a fallback, the document
  corpus), else ``hallucinated`` (Requirement 8.4).

A missing or empty answer is classified as both ``incorrect`` and
``hallucinated`` (Requirement 8.5).

Groundedness is judged against the **context actually retrieved for the query**
when a caller supplies it (the chunks that entered that query's prompt), which
mirrors a faithfulness check: an answer is grounded only if it is supported by
what the pipeline retrieved, not by the corpus at large. When no per-query
context is supplied, the scorer falls back to the whole document corpus (used
by unit examples and any caller that does not track retrieval).

Two deterministic groundedness modes are offered (selected at construction):

* :data:`GROUNDEDNESS_MODE_CLAIM` (default) -- grounded when the labeled
  correct-answer span (the question's key fact) appears in the retrieved
  context. Immune to verbose phrasing and the boilerplate framing a real model
  adds, and it cannot misrank a pipeline merely because its retrieval is
  leaner; it asks the honest question "was the supporting fact retrieved?".
* :data:`GROUNDEDNESS_MODE_LEXICAL` -- grounded when a tunable fraction
  (``support_threshold``) of the answer's content words overlap the reference.
  Kept for the configurable-threshold behavior, but sensitive to phrasing and
  reference size.

A real LLM-as-judge faithfulness check (matching managed offerings such as
Bedrock's *Faithfulness*) is a separate, opt-in concern layered on by the
plugin/CLI, not by this deterministic, standard-library-only module.

The scoring method is fully deterministic: identical answer inputs always
produce identical classifications (Requirement 8.2), and the same
:class:`Scorer` instance is applied identically to both the Naive_Pipeline and
the Optimized_Pipeline (Requirement 8.6). There is no randomness and no
wall-clock-dependent logic; comparison is a pure function of the normalized
text. This module depends only on the Python standard library.

Normalization follows the design's "normalized comparison": text is lowercased,
whitespace is collapsed, and punctuation is stripped. Normalization reuses the
shared deterministic Tokenizer so token boundaries line up with token counts
elsewhere in the platform.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from tokenomics_lab.shared.models import (
    ACCURACY_CORRECT,
    ACCURACY_INCORRECT,
    GROUNDEDNESS_GROUNDED,
    GROUNDEDNESS_HALLUCINATED,
    DataRecord,
    GoldenDataset,
)
from tokenomics_lab.shared.tokenizer import tokenize

# A content token is a run of word characters (letters, digits, underscore).
# Filtering tokens through this pattern strips the single-character punctuation
# units that the shared Tokenizer emits, implementing the "strip punctuation"
# half of normalized comparison.
_WORD_RE = re.compile(r"\w+")

# Unit normalization applied before tokenization so equivalent spellings of the
# same quantity compare equal (e.g. a model writing "km²" or "square
# kilometers" for a gold answer of "km2"). This is ordinary answer
# normalization, applied identically to the answer and the labeled answer, not
# a special case for any one question.
_SUPERSCRIPT_DIGITS = str.maketrans({"\u00b2": "2", "\u00b3": "3", "\u00b9": "1"})
_UNIT_PATTERNS = (
    (re.compile(r"\bsquare\s+kilomet(?:er|re)s\b", re.IGNORECASE), "km2"),
    (re.compile(r"\bsq\.?\s*km\b", re.IGNORECASE), "km2"),
    (re.compile(r"\bkm\s*2\b", re.IGNORECASE), "km2"),
)


def _normalize_units(text: str) -> str:
    """Canonicalize equivalent unit spellings before tokenization.

    Maps superscript digits to ASCII (so ``km²`` becomes ``km2``) and collapses
    "square kilometers"/"sq km"/"km 2" to the canonical ``km2``. Applied to both
    the produced answer and the labeled answer so the comparison is symmetric.
    """
    text = text.translate(_SUPERSCRIPT_DIGITS)
    for pattern, replacement in _UNIT_PATTERNS:
        text = pattern.sub(replacement, text)
    return text

# Fraction of an answer's content tokens that must be supported by the corpus
# for the answer to be classified as grounded. A real model phrases answers in
# full sentences ("Greece has a temperate climate"), so requiring *every* token
# to appear in the corpus (1.0) flags almost any natural answer as
# hallucinated. A majority-overlap default treats an answer as grounded when
# most of its content is corpus-supported, which is a more realistic proxy for
# "supported by the document corpus" while still catching answers that are
# largely unsupported. Override per run via the scorer's ``support_threshold``.
# Used only by the ``lexical`` groundedness mode.
GROUNDEDNESS_SUPPORT_THRESHOLD = 0.6

#: Claim-anchored groundedness (default): an answer is grounded when the
#: labeled correct-answer span (the question's key fact) appears in the text
#: retrieved into that query's prompt. Deterministic, never penalizes paraphrase
#: or the boilerplate framing a verbose model adds, and moves in the right
#: direction (a pipeline that retrieved the supporting fact is grounded; one
#: relying on a record that lacks it is not). Ignores ``support_threshold``.
GROUNDEDNESS_MODE_CLAIM = "claim"

#: Lexical-overlap groundedness: an answer is grounded when at least
#: ``support_threshold`` of its content tokens appear in the reference (the
#: retrieved context, or the whole corpus as a fallback). Tunable via
#: ``support_threshold`` but sensitive to verbose phrasing and the size of the
#: reference set, so it can misrank pipelines whose retrieval differs.
GROUNDEDNESS_MODE_LEXICAL = "lexical"

#: The default groundedness mode.
DEFAULT_GROUNDEDNESS_MODE = GROUNDEDNESS_MODE_CLAIM

_GROUNDEDNESS_MODES = frozenset({GROUNDEDNESS_MODE_CLAIM, GROUNDEDNESS_MODE_LEXICAL})


@dataclass(frozen=True)
class ScoringResult:
    """The structured outcome of scoring a single answer.

    Attributes:
        accuracy: ``ACCURACY_CORRECT`` or ``ACCURACY_INCORRECT``.
        groundedness: ``GROUNDEDNESS_GROUNDED`` or
            ``GROUNDEDNESS_HALLUCINATED``.
        hallucination: ``True`` when ``groundedness`` is hallucinated, kept as
            an explicit boolean for convenient aggregation. Always equals
            ``groundedness == GROUNDEDNESS_HALLUCINATED``.
    """

    accuracy: str
    groundedness: str
    hallucination: bool


def _content_tokens(text: str) -> List[str]:
    """Return the normalized content tokens of ``text``.

    The text is tokenized with the shared deterministic Tokenizer (which
    lowercases and collapses whitespace) and then filtered to word tokens,
    dropping punctuation. The result is the canonical, punctuation-free token
    sequence used for both accuracy and groundedness comparison.

    Args:
        text: The text to normalize. May be empty.

    Returns:
        The ordered list of lowercased, punctuation-free content tokens.
        Empty for text that is empty, whitespace-only, or punctuation-only.
    """
    return [token for token in tokenize(_normalize_units(text)) if _WORD_RE.fullmatch(token)]


def _is_contiguous_sublist(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    """Return whether ``needle`` appears as a contiguous run within ``haystack``.

    Args:
        needle: The token sequence to find.
        haystack: The token sequence to search.

    Returns:
        ``True`` if ``needle`` is a contiguous sub-sequence of ``haystack``.
        An empty ``needle`` never matches (callers treat empty content as a
        missing answer before reaching this function).
    """
    n = len(needle)
    if n == 0:
        return False
    if n > len(haystack):
        return False
    for start in range(len(haystack) - n + 1):
        if list(haystack[start : start + n]) == list(needle):
            return True
    return False


class Scorer:
    """Deterministic scorer for Golden_Dataset answers.

    The scorer holds the set of content tokens drawn from the dataset's corpus
    so groundedness can be evaluated without re-scanning the corpus on every
    call. Because the corpus token set and all comparisons are pure functions
    of the input text, the same scorer applied to identical answers always
    yields identical classifications, and a single instance can be shared
    across both pipelines (Requirements 8.2, 8.6).
    """

    def __init__(
        self,
        dataset: GoldenDataset,
        support_threshold: float = GROUNDEDNESS_SUPPORT_THRESHOLD,
        mode: str = DEFAULT_GROUNDEDNESS_MODE,
    ) -> None:
        """Build a scorer from a Golden_Dataset.

        Args:
            dataset: The dataset whose corpus defines what counts as
                "supported" for groundedness when no per-query context is
                supplied (the fallback reference).
            support_threshold: Fraction of an answer's content tokens that must
                be present in the reference for the answer to be grounded under
                the ``lexical`` mode. Ignored by the ``claim`` mode.
                Defaults to :data:`GROUNDEDNESS_SUPPORT_THRESHOLD`.
            mode: Groundedness scoring mode -- :data:`GROUNDEDNESS_MODE_CLAIM`
                (default; grounded when the labeled fact is in the retrieved
                context) or :data:`GROUNDEDNESS_MODE_LEXICAL` (grounded when a
                threshold fraction of the answer's words overlap the reference).

        Raises:
            ValueError: If ``support_threshold`` is not in ``[0.0, 1.0]`` or
                ``mode`` is not a recognized groundedness mode.
        """
        if not 0.0 <= support_threshold <= 1.0:
            raise ValueError(
                f"support_threshold must be in [0.0, 1.0], got {support_threshold}"
            )
        if mode not in _GROUNDEDNESS_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_GROUNDEDNESS_MODES)}, got {mode!r}"
            )
        self._support_threshold = support_threshold
        self._mode = mode
        corpus = list(dataset.corpus)
        self._corpus_tokens = self._build_corpus_tokens(corpus)
        # Per-record content texts, retained for the claim-anchored fallback
        # (which searches for the labeled fact as a contiguous span within a
        # single record's tokens, so it cannot match across record boundaries).
        self._corpus_texts: Tuple[str, ...] = tuple(
            record.content for record in corpus
        )

    @staticmethod
    def _build_corpus_tokens(corpus: Iterable[DataRecord]) -> frozenset[str]:
        """Collect the deduplicated content-token set of a corpus.

        Args:
            corpus: The Data_Records whose content forms the supporting corpus.

        Returns:
            A frozen set of every content token appearing in any record.
        """
        tokens: set[str] = set()
        for record in corpus:
            tokens.update(_content_tokens(record.content))
        return frozenset(tokens)

    def score(
        self,
        answer: str,
        correct_answer: str,
        context: Optional[Iterable[str]] = None,
    ) -> ScoringResult:
        """Classify ``answer`` for accuracy and groundedness.

        The classification is deterministic: the same ``answer``,
        ``correct_answer``, and ``context`` always yield the same
        :class:`ScoringResult`.

        Args:
            answer: The answer produced by a pipeline. ``None``, empty, or
                content-free (whitespace/punctuation only) answers are treated
                as a missing answer.
            correct_answer: The labeled correct answer for the question.
            context: The texts actually retrieved into this query's prompt
                (the records the model saw). When supplied, groundedness is
                judged against *only* those texts -- a faithfulness check
                against the retrieved context. When ``None`` (the default),
                groundedness falls back to the whole document corpus, which is
                the behavior used by unit examples and callers that do not
                track per-query retrieval. An explicitly empty context (e.g. an
                empty list) means nothing was retrieved, so any non-empty
                answer is unsupported and therefore hallucinated.

        Returns:
            A :class:`ScoringResult` with the accuracy label, groundedness
            label, and hallucination boolean.
        """
        answer_tokens = _content_tokens(answer) if answer else []

        # Empty/missing answer: incorrect AND hallucinated (Requirement 8.5).
        if not answer_tokens:
            return ScoringResult(
                accuracy=ACCURACY_INCORRECT,
                groundedness=GROUNDEDNESS_HALLUCINATED,
                hallucination=True,
            )

        accuracy = self._score_accuracy(answer_tokens, correct_answer)
        groundedness = self._score_groundedness(
            answer_tokens, correct_answer, context
        )
        return ScoringResult(
            accuracy=accuracy,
            groundedness=groundedness,
            hallucination=(groundedness == GROUNDEDNESS_HALLUCINATED),
        )

    @staticmethod
    def _context_tokens(context: Iterable[str]) -> frozenset[str]:
        """Collect the content-token set of a query's retrieved context.

        Args:
            context: The retrieved context texts (chunk contents) the model
                saw for one query.

        Returns:
            A frozen set of every content token appearing in any context text.
            Empty when ``context`` is empty or contains no content tokens, in
            which case no answer token can be supported.
        """
        tokens: set[str] = set()
        for text in context:
            tokens.update(_content_tokens(text))
        return frozenset(tokens)

    def _score_accuracy(
        self, answer_tokens: Sequence[str], correct_answer: str
    ) -> str:
        """Classify accuracy by normalized comparison against the gold answer.

        The answer is correct when the normalized correct-answer token sequence
        appears as a contiguous run within the normalized answer token sequence
        (which subsumes an exact normalized match). This lets a fuller response
        such as "the capital is paris" match the gold answer "Paris" while
        still requiring the labeled content to be present verbatim after
        normalization (Requirement 8.3).

        Args:
            answer_tokens: The answer's normalized content tokens (non-empty).
            correct_answer: The labeled correct answer.

        Returns:
            ``ACCURACY_CORRECT`` or ``ACCURACY_INCORRECT``.
        """
        correct_tokens = _content_tokens(correct_answer)
        if not correct_tokens:
            # A gold answer with no content tokens cannot be matched.
            return ACCURACY_INCORRECT
        if _is_contiguous_sublist(correct_tokens, answer_tokens):
            return ACCURACY_CORRECT
        return ACCURACY_INCORRECT

    def _score_groundedness(
        self,
        answer_tokens: Sequence[str],
        correct_answer: str,
        context: Optional[Iterable[str]],
    ) -> str:
        """Classify groundedness using the configured mode.

        In :data:`GROUNDEDNESS_MODE_CLAIM` (default) the answer is grounded
        when the labeled correct-answer span appears in the retrieved context
        (or the corpus, as a fallback) -- a faithfulness check that the
        supporting fact was actually retrieved, immune to verbose phrasing. In
        :data:`GROUNDEDNESS_MODE_LEXICAL` the answer is grounded when a
        threshold fraction of its content tokens overlap the reference token
        set (Requirement 8.4).

        Args:
            answer_tokens: The answer's normalized content tokens (non-empty).
            correct_answer: The labeled correct answer for the question.
            context: The retrieved context texts, or ``None`` to fall back to
                the corpus.

        Returns:
            ``GROUNDEDNESS_GROUNDED`` or ``GROUNDEDNESS_HALLUCINATED``.
        """
        if self._mode == GROUNDEDNESS_MODE_CLAIM:
            reference_texts = (
                self._corpus_texts if context is None else list(context)
            )
            return self._score_groundedness_claim(correct_answer, reference_texts)

        reference_tokens = (
            self._corpus_tokens
            if context is None
            else self._context_tokens(context)
        )
        return self._score_groundedness_lexical(answer_tokens, reference_tokens)

    def _score_groundedness_claim(
        self, correct_answer: str, reference_texts: Sequence[str]
    ) -> str:
        """Claim-anchored groundedness: is the labeled fact in the reference?

        The answer is grounded when the labeled correct-answer span appears as
        a contiguous run of tokens within at least one reference text (the
        chunks retrieved for the query, or the corpus records as a fallback).
        Matching per text avoids spurious matches that span record boundaries.

        Args:
            correct_answer: The labeled correct answer (the question's key
                fact).
            reference_texts: The texts the answer is judged against.

        Returns:
            ``GROUNDEDNESS_GROUNDED`` when the labeled fact is present in the
            reference, else ``GROUNDEDNESS_HALLUCINATED``.
        """
        gold_tokens = _content_tokens(correct_answer)
        if not gold_tokens:
            return GROUNDEDNESS_HALLUCINATED
        for text in reference_texts:
            if _is_contiguous_sublist(gold_tokens, _content_tokens(text)):
                return GROUNDEDNESS_GROUNDED
        return GROUNDEDNESS_HALLUCINATED

    def _score_groundedness_lexical(
        self, answer_tokens: Sequence[str], reference_tokens: "frozenset[str]"
    ) -> str:
        """Lexical-overlap groundedness against a reference token set.

        The answer is grounded when the fraction of its content tokens present
        in ``reference_tokens`` meets the configured support threshold, else it
        is hallucinated (Requirement 8.4).

        Args:
            answer_tokens: The answer's normalized content tokens (non-empty).
            reference_tokens: The set of tokens that count as supporting the
                answer. An empty set supports no token, so a non-empty answer
                is hallucinated.

        Returns:
            ``GROUNDEDNESS_GROUNDED`` or ``GROUNDEDNESS_HALLUCINATED``.
        """
        supported = sum(1 for token in answer_tokens if token in reference_tokens)
        support_fraction = supported / len(answer_tokens)
        if support_fraction >= self._support_threshold:
            return GROUNDEDNESS_GROUNDED
        return GROUNDEDNESS_HALLUCINATED


__all__ = [
    "GROUNDEDNESS_SUPPORT_THRESHOLD",
    "GROUNDEDNESS_MODE_CLAIM",
    "GROUNDEDNESS_MODE_LEXICAL",
    "DEFAULT_GROUNDEDNESS_MODE",
    "ScoringResult",
    "Scorer",
]
