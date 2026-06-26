"""Unit tests for the RagPlugin Naive vs. Optimized paths.

These example-based tests verify the use-case-layer behavior of the first
reference plugin (Retrieval-Augmented Generation) through the generic
``prepare -> run -> evaluate`` contract, run fully offline with the
deterministic :class:`MockLLM` and standard-library ``unittest`` only.

Traceability:

* Naive retrieval/context assembly: fixed-size chunking, top-k = 5 with all
  retrieved chunks included, no cache, no governance on assembly
  (Requirement 1.6).
* Optimized retrieval/context assembly: reranking caps context items to the
  configured ``max_context_items`` (<= 10), with embedding/answer caching and
  governance enabled (Requirement 1.7).
* Governance applied to every candidate Data_Record during Optimized context
  assembly (Requirement 6.3).
* A denying access policy excludes candidates and increments the governance
  blocks count, proving governance actually runs over candidates
  (Requirement 6.4).

Determinism: identical inputs yield identical answers and classifications
across repeated runs (project determinism invariant).
"""

import unittest

from tokenomics_lab.core.governance import AllowlistPolicy
from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.llm.mock_llm import MockLLM
from tokenomics_lab.plugins.interface import EvaluationResult, PluginContext
from tokenomics_lab.plugins.rag import (
    PQ_ACCURACY,
    PQ_ANSWER,
    PQ_CONTEXT_ITEMS,
    PQ_GROUNDEDNESS,
    PQ_RETRIEVED_KEYS,
    RESULT_CACHE_HITS,
    RESULT_GOVERNANCE_BLOCKS,
    RESULT_PER_QUERY,
    RagConfig,
    RagPlugin,
)
from tokenomics_lab.shared.golden_dataset import build_golden_dataset
from tokenomics_lab.shared.models import DataRecord, GoldenDataset, GoldenItem, TokenPriceConfig


def _price_config() -> TokenPriceConfig:
    """A simple, fully-defined price config so metering never errors."""
    return TokenPriceConfig(
        currency="USD",
        input_price_per_token=0.001,
        output_price_per_token=0.002,
    )


def _build_plugin(config, *, pipeline_id, policy=None):
    """Construct a RagPlugin with shared offline dependencies.

    Each plugin gets its own MockLLM and MeteringEngine; the Golden_Dataset is
    the shared concrete dataset. Returns ``(plugin, prepared_indexed_chunks)``
    after a full prepare/run cycle has NOT yet been executed.
    """
    return RagPlugin(
        config,
        MockLLM(),
        MeteringEngine(_price_config()),
        golden_dataset=build_golden_dataset(),
        policy=policy,
        plugin_id=pipeline_id,
    )


def _run_cycle(plugin, pipeline_id):
    """Run prepare -> run -> evaluate, threading the context.

    Returns ``(evaluation_result, indexed_chunks)`` where ``indexed_chunks`` is
    the count reported by ``prepare``.
    """
    ctx = PluginContext(pipeline_id=pipeline_id)
    prepared = plugin.prepare(ctx)
    indexed_chunks = prepared.values["rag_indexed_chunks"]
    ran = plugin.run(prepared)
    result = plugin.evaluate(ran)
    return result, indexed_chunks


def _all_public_dataset() -> GoldenDataset:
    """Return the golden dataset with only its public records.

    Governance tests that want a uniformly-allowed corpus use this so they stay
    independent of the default dataset's tag composition (which includes a
    restricted record for the governance scenario).
    """
    dataset = build_golden_dataset()
    public = [record for record in dataset.corpus if record.access_tag == "public"]
    return GoldenDataset(items=dataset.items, corpus=public)


class TestNaivePath(unittest.TestCase):
    """Naive retrieval/context assembly behavior (Requirement 1.6)."""

    def setUp(self):
        self._config = RagConfig.naive()
        self._plugin = _build_plugin(self._config, pipeline_id="naive")
        self._result, self._indexed = _run_cycle(self._plugin, "naive")

    def test_returns_evaluation_result_for_every_golden_item(self):
        self.assertIsInstance(self._result, EvaluationResult)
        per_query = self._result.values[RESULT_PER_QUERY]
        expected_ids = {item.question_id for item in build_golden_dataset().items}
        self.assertEqual(set(per_query.keys()), expected_ids)

    def test_context_items_reflect_top_k_of_five(self):
        # Naive includes all retrieved chunks; top-k = 5 (or fewer if the index
        # holds fewer chunks than 5).
        expected = min(self._config.top_k, self._indexed)
        per_query = self._result.values[RESULT_PER_QUERY]
        for qid, pq in per_query.items():
            self.assertEqual(
                pq[PQ_CONTEXT_ITEMS],
                expected,
                msg=f"query {qid} expected {expected} context items",
            )
            self.assertLessEqual(pq[PQ_CONTEXT_ITEMS], 5)

    def test_no_cache_hits_recorded(self):
        # The Naive path has no Cache, so no hits are ever recorded.
        self.assertEqual(self._result.values[RESULT_CACHE_HITS], 0)

    def test_no_governance_blocks_on_assembly(self):
        # Governance is not applied during Naive context assembly.
        self.assertEqual(self._result.values[RESULT_GOVERNANCE_BLOCKS], 0)


class TestOptimizedPath(unittest.TestCase):
    """Optimized retrieval/context assembly behavior (Requirements 1.7, 6.3)."""

    def setUp(self):
        self._config = RagConfig.optimized()
        self._plugin = _build_plugin(self._config, pipeline_id="optimized")
        self._result, self._indexed = _run_cycle(self._plugin, "optimized")

    def test_context_items_capped_at_max_context_items(self):
        # Reranking bounds context items to max_context_items, which must not
        # exceed 10.
        cap = self._config.max_context_items
        self.assertLessEqual(cap, 10)
        per_query = self._result.values[RESULT_PER_QUERY]
        self.assertTrue(per_query)
        for qid, pq in per_query.items():
            self.assertLessEqual(
                pq[PQ_CONTEXT_ITEMS],
                cap,
                msg=f"query {qid} exceeded the context-item cap of {cap}",
            )

    def test_governance_blocks_zero_when_all_candidates_allowed(self):
        # Over an all-public corpus, the default allowlist of "public" excludes
        # nothing, so governance runs (key present) and blocks zero records.
        plugin = RagPlugin(
            RagConfig.optimized(),
            MockLLM(),
            MeteringEngine(_price_config()),
            golden_dataset=_all_public_dataset(),
            plugin_id="optimized-public",
        )
        result, _ = _run_cycle(plugin, "optimized-public")
        self.assertIn(RESULT_GOVERNANCE_BLOCKS, result.values)
        self.assertEqual(result.values[RESULT_GOVERNANCE_BLOCKS], 0)


class TestOptimizedGovernanceEnforcement(unittest.TestCase):
    """A denying policy excludes every candidate (Requirement 6.4)."""

    def setUp(self):
        # A policy that does not allow the corpus's "public" tag: every
        # candidate Data_Record must be denied during context assembly. Use an
        # all-public corpus so "deny public" excludes everything.
        denying_policy = AllowlistPolicy({"restricted"})
        self._plugin = RagPlugin(
            RagConfig.optimized(),
            MockLLM(),
            MeteringEngine(_price_config()),
            golden_dataset=_all_public_dataset(),
            policy=denying_policy,
            plugin_id="optimized-denied",
        )
        self._result, _ = _run_cycle(self._plugin, "optimized-denied")

    def test_candidates_blocked_and_governance_blocks_increment(self):
        values = self._result.values
        # Governance ran and excluded candidates: the block count is positive.
        self.assertGreater(values[RESULT_GOVERNANCE_BLOCKS], 0)

    def test_blocked_candidates_yield_empty_context(self):
        # With every candidate denied, no chunk may enter model context.
        per_query = self._result.values[RESULT_PER_QUERY]
        for qid, pq in per_query.items():
            self.assertEqual(
                pq[PQ_CONTEXT_ITEMS],
                0,
                msg=f"query {qid} should have no permitted context items",
            )


def _mixed_tag_dataset() -> GoldenDataset:
    """A small dataset whose corpus mixes ``public`` and ``restricted`` records.

    Every record is a single short sentence so it indexes to a small number of
    chunks, and the total chunk count stays at or below the Optimized ``top_k``
    so each query retrieves the full candidate set. Three records carry the
    ``public`` tag (and hold the labeled answers) and two carry a ``restricted``
    tag, so an allowlist of ``{"public"}`` must retain the public candidates
    while excluding the restricted ones.
    """
    corpus = [
        DataRecord(
            id="pub-paris",
            content="The capital of France is Paris.",
            source_id="src-public",
            access_tag="public",
            freshness=0.9,
            metadata={"topic": "geography"},
        ),
        DataRecord(
            id="pub-water",
            content="Water has the chemical formula H2O.",
            source_id="src-public",
            access_tag="public",
            freshness=0.9,
            metadata={"topic": "chemistry"},
        ),
        DataRecord(
            id="pub-mars",
            content="Mars is known as the Red Planet.",
            source_id="src-public",
            access_tag="public",
            freshness=0.9,
            metadata={"topic": "astronomy"},
        ),
        DataRecord(
            id="rest-secret-a",
            content="Restricted dossier alpha holds confidential details.",
            source_id="src-restricted",
            access_tag="restricted",
            freshness=0.9,
            metadata={"topic": "classified"},
        ),
        DataRecord(
            id="rest-secret-b",
            content="Restricted dossier beta holds confidential details.",
            source_id="src-restricted",
            access_tag="restricted",
            freshness=0.9,
            metadata={"topic": "classified"},
        ),
    ]
    items = [
        GoldenItem(question_id="q-paris", question="What is the capital of France?", correct_answer="Paris"),
        GoldenItem(question_id="q-water", question="What is the chemical formula of water?", correct_answer="H2O"),
        GoldenItem(question_id="q-mars", question="Which planet is the Red Planet?", correct_answer="Mars"),
        GoldenItem(question_id="q-france-2", question="Which city is France's capital?", correct_answer="Paris"),
        GoldenItem(question_id="q-water-2", question="What formula describes water?", correct_answer="H2O"),
    ]
    return GoldenDataset(items=items, corpus=corpus)


class TestOptimizedGovernancePartialEnforcement(unittest.TestCase):
    """Governance retains passing records while excluding failing ones (6.4).

    Unlike the all-allowed and all-denied cases, this exercises a mixed corpus
    so the test proves both halves of Requirement 6.4 at once: every passing
    (``public``) Data_Record is retained in the model context, while every
    failing (``restricted``) Data_Record is excluded and counted as a
    governance block.
    """

    def setUp(self):
        self._plugin = RagPlugin(
            RagConfig.optimized(),
            MockLLM(),
            MeteringEngine(_price_config()),
            golden_dataset=_mixed_tag_dataset(),
            policy=AllowlistPolicy({"public"}),
            plugin_id="optimized-mixed",
        )
        self._result, _ = _run_cycle(self._plugin, "optimized-mixed")

    def test_restricted_candidates_increment_governance_blocks(self):
        # The two restricted records must be excluded on every query, so the
        # accumulated block count is strictly positive.
        self.assertGreater(self._result.values[RESULT_GOVERNANCE_BLOCKS], 0)

    def test_passing_candidates_are_retained_in_context(self):
        # Public records still reach the model context: at least one query
        # retains a non-empty, all-public context after governance runs.
        per_query = self._result.values[RESULT_PER_QUERY]
        retained_any = False
        for pq in per_query.values():
            keys = pq[PQ_RETRIEVED_KEYS]
            self.assertEqual(pq[PQ_CONTEXT_ITEMS], len(keys))
            for key in keys:
                # Every retained key must originate from a public record; no
                # restricted record may leak into context.
                self.assertTrue(
                    key.startswith("pub-"),
                    msg=f"restricted record leaked into context via key {key}",
                )
            if keys:
                retained_any = True
        self.assertTrue(
            retained_any,
            msg="expected passing public records to be retained in context",
        )


class TestDeterminism(unittest.TestCase):
    """Repeated runs produce identical answers and classifications."""

    def _answers_and_classifications(self, config, pipeline_id):
        plugin = _build_plugin(config, pipeline_id=pipeline_id)
        result, _ = _run_cycle(plugin, pipeline_id)
        per_query = result.values[RESULT_PER_QUERY]
        return {
            qid: (pq[PQ_ANSWER], pq[PQ_ACCURACY], pq[PQ_GROUNDEDNESS])
            for qid, pq in per_query.items()
        }

    def test_naive_runs_are_identical(self):
        first = self._answers_and_classifications(RagConfig.naive(), "naive")
        second = self._answers_and_classifications(RagConfig.naive(), "naive")
        self.assertEqual(first, second)

    def test_optimized_runs_are_identical(self):
        first = self._answers_and_classifications(RagConfig.optimized(), "optimized")
        second = self._answers_and_classifications(RagConfig.optimized(), "optimized")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
