"""Unit tests for Golden_Dataset shape and deterministic scoring.

These tests cover the "Golden Dataset and Scoring" item of the design's
testing strategy and the corresponding acceptance criteria of Requirement 8:

* Dataset shape -- at least 5 questions, a document corpus, and exactly one
  labeled correct answer per question (Requirement 8.1).
* Accuracy classification -- ``correct`` when the answer's content matches the
  labeled correct answer and ``incorrect`` otherwise (Requirements 8.2, 8.3).
* Groundedness classification -- ``grounded`` when the answer's content is
  supported by the corpus and ``hallucinated`` otherwise (Requirement 8.4).
* Empty / missing answer -- classified as both ``incorrect`` and
  ``hallucinated`` (Requirement 8.5).
* Determinism -- identical answer inputs always produce identical
  classifications (Requirement 8.2).
* Cross-pipeline equality -- the same scoring method applied to the same
  dataset yields identical classifications regardless of which pipeline (Naive
  vs. Optimized) the answer came from (Requirement 8.6).

Accuracy is a normalized contiguous-sublist match (a fuller answer that
contains the labeled answer verbatim after normalization still matches).
Groundedness requires every content token of the answer to appear somewhere in
the corpus token set at the default support threshold of 1.0. The two axes are
independent: an answer can be grounded yet incorrect (a corpus word that is not
the labeled answer) or incorrect and hallucinated together.

All tests use only the standard-library ``unittest`` framework and run fully
offline.

Requirements exercised: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6.
"""

import unittest

from tokenomics_lab.shared import (
    ACCURACY_CORRECT,
    ACCURACY_INCORRECT,
    GROUNDEDNESS_GROUNDED,
    GROUNDEDNESS_HALLUCINATED,
    DataRecord,
    GoldenDataset,
    GoldenItem,
    Scorer,
    ScoringResult,
    build_golden_dataset,
)
from tokenomics_lab.shared.scoring import (
    GROUNDEDNESS_MODE_CLAIM,
    GROUNDEDNESS_MODE_LEXICAL,
)


def _make_scorer():
    """Return a scorer over the concrete golden dataset (default = claim mode)."""
    return Scorer(build_golden_dataset())


def _make_lexical_scorer(support_threshold=None):
    """Return a lexical-mode scorer (the tunable word-overlap groundedness)."""
    if support_threshold is None:
        return Scorer(build_golden_dataset(), mode=GROUNDEDNESS_MODE_LEXICAL)
    return Scorer(
        build_golden_dataset(),
        support_threshold=support_threshold,
        mode=GROUNDEDNESS_MODE_LEXICAL,
    )


class TestGoldenDatasetShape(unittest.TestCase):
    """The dataset meets the required shape (Requirement 8.1)."""

    def setUp(self):
        self.dataset = build_golden_dataset()

    def test_dataset_is_a_golden_dataset(self):
        self.assertIsInstance(self.dataset, GoldenDataset)

    def test_has_at_least_five_questions(self):
        self.assertGreaterEqual(len(self.dataset.items), 5)

    def test_corpus_is_present_and_non_empty(self):
        self.assertTrue(self.dataset.corpus)
        for record in self.dataset.corpus:
            self.assertIsInstance(record, DataRecord)

    def test_every_item_has_exactly_one_non_empty_correct_answer(self):
        for item in self.dataset.items:
            with self.subTest(question_id=item.question_id):
                self.assertIsInstance(item, GoldenItem)
                # Exactly one labeled answer: a single non-empty string field.
                self.assertIsInstance(item.correct_answer, str)
                self.assertTrue(item.correct_answer.strip())

    def test_question_ids_are_unique(self):
        ids = [item.question_id for item in self.dataset.items]
        self.assertEqual(len(ids), len(set(ids)))

    def test_factory_is_deterministic_across_calls(self):
        # A pure constructor: repeated calls yield equivalent datasets.
        again = build_golden_dataset()
        self.assertEqual(self.dataset.items, again.items)
        self.assertEqual(self.dataset.corpus, again.corpus)


class TestAccuracyClassification(unittest.TestCase):
    """Correct vs. incorrect against the labeled answer (Reqs 8.2, 8.3)."""

    def setUp(self):
        self.scorer = _make_scorer()

    def test_exact_labeled_answer_is_correct(self):
        result = self.scorer.score("Paris", "Paris")
        self.assertEqual(result.accuracy, ACCURACY_CORRECT)

    def test_match_is_case_and_whitespace_insensitive(self):
        result = self.scorer.score("  paris ", "Paris")
        self.assertEqual(result.accuracy, ACCURACY_CORRECT)

    def test_fuller_answer_containing_labeled_answer_is_correct(self):
        # The labeled answer appears as a contiguous run within the response.
        result = self.scorer.score("The capital is Paris.", "Paris")
        self.assertEqual(result.accuracy, ACCURACY_CORRECT)

    def test_multi_token_labeled_answer_is_correct(self):
        result = self.scorer.score(
            "It is the Pacific Ocean.", "the Pacific Ocean"
        )
        self.assertEqual(result.accuracy, ACCURACY_CORRECT)

    def test_wrong_answer_is_incorrect(self):
        result = self.scorer.score("London", "Paris")
        self.assertEqual(result.accuracy, ACCURACY_INCORRECT)

    def test_unit_spelling_variants_match(self):
        # A gold answer of "547,030 km2" must match equivalent unit spellings a
        # real model produces, so the score reflects the answer's substance and
        # not its formatting.
        for answer in ("547,030 km2", "547,030 km\u00b2", "547,030 square kilometers"):
            with self.subTest(answer=answer):
                self.assertEqual(
                    self.scorer.score(answer, "547,030 km2").accuracy,
                    ACCURACY_CORRECT,
                )

    def test_every_labeled_answer_scores_correct_against_itself(self):
        # Each golden answer, scored against its own label, must be correct.
        for item in build_golden_dataset().items:
            with self.subTest(question_id=item.question_id):
                result = self.scorer.score(
                    item.correct_answer, item.correct_answer
                )
                self.assertEqual(result.accuracy, ACCURACY_CORRECT)


class TestGroundednessClassification(unittest.TestCase):
    """Lexical-mode grounded vs. hallucinated (Requirement 8.4)."""

    def setUp(self):
        # These cases assert the tunable lexical word-overlap semantics, so
        # they use a lexical-mode scorer explicitly. (The default mode is now
        # claim-anchored; see TestClaimAnchoredGroundedness.)
        self.scorer = _make_lexical_scorer()

    def test_answer_supported_by_corpus_is_grounded(self):
        # "France" appears verbatim in the Factbook corpus records.
        result = self.scorer.score("France", "France")
        self.assertEqual(result.groundedness, GROUNDEDNESS_GROUNDED)
        self.assertFalse(result.hallucination)

    def test_answer_not_supported_by_corpus_is_hallucinated(self):
        # "Atlantis" never appears in the corpus.
        result = self.scorer.score("Atlantis", "France")
        self.assertEqual(result.groundedness, GROUNDEDNESS_HALLUCINATED)
        self.assertTrue(result.hallucination)

    def test_partially_unsupported_answer_is_hallucinated_at_default_threshold(self):
        # "france" is supported but "atlantis" is not -> 1 of 2 tokens = 0.5,
        # which is below the default threshold (0.6), so the answer is
        # hallucinated.
        result = self.scorer.score("France Atlantis", "France")
        self.assertEqual(result.groundedness, GROUNDEDNESS_HALLUCINATED)

    def test_grounded_but_incorrect_axes_are_independent(self):
        # "Madagascar" is a corpus word (grounded) but is not the labeled
        # answer for the France question (incorrect): the axes are independent.
        result = self.scorer.score("Madagascar", "France")
        self.assertEqual(result.accuracy, ACCURACY_INCORRECT)
        self.assertEqual(result.groundedness, GROUNDEDNESS_GROUNDED)

    def test_hallucination_flag_tracks_groundedness(self):
        grounded = self.scorer.score("France", "France")
        hallucinated = self.scorer.score("Atlantis", "France")
        self.assertEqual(
            grounded.hallucination,
            grounded.groundedness == GROUNDEDNESS_HALLUCINATED,
        )
        self.assertEqual(
            hallucinated.hallucination,
            hallucinated.groundedness == GROUNDEDNESS_HALLUCINATED,
        )

    def test_every_labeled_answer_is_grounded_in_corpus(self):
        # Each golden answer is answerable from the corpus by construction, so
        # scoring it must classify it as grounded.
        for item in build_golden_dataset().items:
            with self.subTest(question_id=item.question_id):
                result = self.scorer.score(
                    item.correct_answer, item.correct_answer
                )
                self.assertEqual(result.groundedness, GROUNDEDNESS_GROUNDED)


class TestEmptyOrMissingAnswer(unittest.TestCase):
    """Empty/missing answers are incorrect AND hallucinated (Req 8.5)."""

    def setUp(self):
        self.scorer = _make_scorer()

    def _assert_incorrect_and_hallucinated(self, result):
        self.assertEqual(result.accuracy, ACCURACY_INCORRECT)
        self.assertEqual(result.groundedness, GROUNDEDNESS_HALLUCINATED)
        self.assertTrue(result.hallucination)

    def test_empty_string_answer(self):
        self._assert_incorrect_and_hallucinated(self.scorer.score("", "Paris"))

    def test_none_answer(self):
        self._assert_incorrect_and_hallucinated(
            self.scorer.score(None, "Paris")
        )

    def test_whitespace_only_answer(self):
        self._assert_incorrect_and_hallucinated(
            self.scorer.score("   \t\n ", "Paris")
        )

    def test_punctuation_only_answer(self):
        # No content tokens after stripping punctuation -> treated as missing.
        self._assert_incorrect_and_hallucinated(
            self.scorer.score("!!! ... ???", "Paris")
        )

    def test_missing_answer_is_incorrect_even_for_grounded_label(self):
        # Regardless of the labeled answer, a missing answer is both incorrect
        # and hallucinated.
        for item in build_golden_dataset().items:
            with self.subTest(question_id=item.question_id):
                self._assert_incorrect_and_hallucinated(
                    self.scorer.score("", item.correct_answer)
                )


class TestScoringDeterminism(unittest.TestCase):
    """Identical inputs yield identical classifications (Requirement 8.2)."""

    def setUp(self):
        self.scorer = _make_scorer()

    # A spread of answer/label pairs covering each classification combination.
    CASES = (
        ("Paris", "Paris"),            # correct + grounded
        ("river", "Paris"),            # incorrect + grounded
        ("Atlantis", "Paris"),         # incorrect + hallucinated
        ("the Pacific Ocean", "the Pacific Ocean"),
        ("", "Paris"),                 # missing -> incorrect + hallucinated
        ("   ", "Mars"),               # missing -> incorrect + hallucinated
    )

    def test_repeated_scoring_is_stable(self):
        for answer, label in self.CASES:
            with self.subTest(answer=answer, label=label):
                first = self.scorer.score(answer, label)
                for _ in range(50):
                    self.assertEqual(self.scorer.score(answer, label), first)

    def test_result_is_a_value_with_equality(self):
        # ScoringResult is a frozen dataclass, so equal classifications compare
        # equal, which the determinism guarantee relies upon.
        a = self.scorer.score("Paris", "Paris")
        b = self.scorer.score("Paris", "Paris")
        self.assertIsInstance(a, ScoringResult)
        self.assertEqual(a, b)


class TestCrossPipelineEquality(unittest.TestCase):
    """Same method + dataset => identical classifications (Requirement 8.6)."""

    # A shared scorer instance stands in for the single scoring method that the
    # Comparison_Harness applies identically to both pipelines.
    SHARED_SCORER = _make_scorer()

    CASES = (
        ("Paris", "Paris"),
        ("river", "Paris"),
        ("Atlantis", "Paris"),
        ("Mount Everest", "Mount Everest"),
        ("", "Photosynthesis"),
    )

    def _naive_pipeline_score(self, answer, label):
        """Score as the Naive_Pipeline call site would, via the shared scorer."""
        return self.SHARED_SCORER.score(answer, label)

    def _optimized_pipeline_score(self, answer, label):
        """Score as the Optimized_Pipeline call site would (same scorer)."""
        return self.SHARED_SCORER.score(answer, label)

    def test_shared_scorer_matches_across_pipelines(self):
        for answer, label in self.CASES:
            with self.subTest(answer=answer, label=label):
                self.assertEqual(
                    self._naive_pipeline_score(answer, label),
                    self._optimized_pipeline_score(answer, label),
                )

    def test_independent_scorers_over_same_dataset_match(self):
        # Two scorers built from the same dataset are interchangeable, so a
        # per-pipeline scorer instance cannot change the classification.
        naive_scorer = _make_scorer()
        optimized_scorer = _make_scorer()
        for answer, label in self.CASES:
            with self.subTest(answer=answer, label=label):
                self.assertEqual(
                    naive_scorer.score(answer, label),
                    optimized_scorer.score(answer, label),
                )

    def test_cross_pipeline_equality_holds_under_interleaving(self):
        # Interleaving the two call sites must never affect the outcome.
        for answer, label in self.CASES:
            with self.subTest(answer=answer, label=label):
                for _ in range(25):
                    self.assertEqual(
                        self._naive_pipeline_score(answer, label),
                        self._optimized_pipeline_score(answer, label),
                    )


class TestConfigurableGroundednessThreshold(unittest.TestCase):
    """The groundedness support threshold is operator-configurable (8.4)."""

    def test_relaxed_threshold_grounds_partially_supported_answer(self):
        # "france" is in the corpus, "atlantis" is not -> 1 of 2 tokens = 0.5.
        # At a strict 1.0 this is hallucinated; at 0.5 it is grounded. Same
        # input, different threshold -> different classification, proving the
        # knob is wired through.
        strict = _make_lexical_scorer(support_threshold=1.0)
        relaxed = _make_lexical_scorer(support_threshold=0.5)
        self.assertEqual(
            strict.score("France Atlantis", "France").groundedness,
            GROUNDEDNESS_HALLUCINATED,
        )
        self.assertEqual(
            relaxed.score("France Atlantis", "France").groundedness,
            GROUNDEDNESS_GROUNDED,
        )

    def test_threshold_must_be_in_unit_interval(self):
        with self.assertRaises(ValueError):
            Scorer(build_golden_dataset(), support_threshold=1.5)
        with self.assertRaises(ValueError):
            Scorer(build_golden_dataset(), support_threshold=-0.1)

    def test_empty_answer_is_hallucinated_regardless_of_threshold(self):
        # Relaxing the threshold never grounds a missing answer (Req 8.5).
        relaxed = Scorer(build_golden_dataset(), support_threshold=0.0)
        result = relaxed.score("", "France")
        self.assertEqual(result.groundedness, GROUNDEDNESS_HALLUCINATED)
        self.assertEqual(result.accuracy, ACCURACY_INCORRECT)


class TestClaimAnchoredGroundedness(unittest.TestCase):
    """Default claim-anchored groundedness: is the labeled fact retrieved?"""

    def setUp(self):
        # The default mode is claim-anchored.
        self.scorer = _make_scorer()
        self.assertEqual(self.scorer._mode, GROUNDEDNESS_MODE_CLAIM)

    def test_grounded_when_labeled_fact_is_in_retrieved_context(self):
        result = self.scorer.score(
            "Based on the context, a natural resource of Congo is petroleum.",
            "petroleum",
            context=["Congo. Natural resources: petroleum, lumber, potash."],
        )
        self.assertEqual(result.groundedness, GROUNDEDNESS_GROUNDED)
        self.assertFalse(result.hallucination)

    def test_hallucinated_when_labeled_fact_absent_from_context(self):
        # The answer asserts the fact, but it was NOT in the retrieved context,
        # so it is not faithful to what the pipeline retrieved.
        result = self.scorer.score(
            "A natural resource of Congo is petroleum.",
            "petroleum",
            context=["Belgium is a small country in western Europe."],
        )
        self.assertEqual(result.groundedness, GROUNDEDNESS_HALLUCINATED)
        self.assertTrue(result.hallucination)

    def test_verbose_paraphrase_does_not_affect_groundedness(self):
        # Claim mode is immune to the boilerplate framing a real model adds:
        # only whether the labeled fact is present in the context matters.
        terse = self.scorer.score(
            "petroleum", "petroleum", context=["resources: petroleum"]
        )
        verbose = self.scorer.score(
            "Based on the provided context, the answer is petroleum, a key export.",
            "petroleum",
            context=["resources: petroleum"],
        )
        self.assertEqual(terse.groundedness, GROUNDEDNESS_GROUNDED)
        self.assertEqual(verbose.groundedness, GROUNDEDNESS_GROUNDED)

    def test_empty_context_means_hallucinated(self):
        result = self.scorer.score("petroleum", "petroleum", context=[])
        self.assertEqual(result.groundedness, GROUNDEDNESS_HALLUCINATED)

    def test_falls_back_to_corpus_when_no_context_supplied(self):
        # With no per-query context, claim mode checks the labeled fact against
        # the whole corpus; every golden answer is present in it by construction.
        for item in build_golden_dataset().items:
            with self.subTest(question_id=item.question_id):
                result = self.scorer.score(item.correct_answer, item.correct_answer)
                self.assertEqual(result.groundedness, GROUNDEDNESS_GROUNDED)


if __name__ == "__main__":
    unittest.main()
