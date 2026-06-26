"""Unit tests for the Optimized-only Cache and Reranker services.

These tests cover the "Cache hit/miss and Reranker cap" items from the design's
testing strategy and the bounded-token-growth requirements:

* The :class:`~tokenomics_lab.shared.cache.Cache` returns a previously computed
  value for a repeated input *without* invoking the compute function again and
  records a hit; it computes (invoking the function exactly once) and records a
  miss on a novel input.
* The :class:`~tokenomics_lab.shared.reranker.Reranker` reorders candidates by
  descending score with a deterministic identifier tie-break, truncates to the
  configured maximum, and rejects a configured maximum that exceeds 10 (or is
  non-positive) so the per-call context never exceeds 10 items.

All tests use only the standard-library ``unittest`` framework and run fully
offline.

Requirements exercised:
* 10.1 (context items per model call capped at a configured maximum not
  exceeding 10).
* 10.2 (repeated input returns the cached result without a new model call and
  records a cache hit).
* 10.3 (novel input records a cache miss and the result is computed).
"""

import unittest

from tokenomics_lab.shared import (
    DEFAULT_MAX_CONTEXT_ITEMS,
    MAX_CONTEXT_ITEMS_LIMIT,
    Cache,
    Reranker,
)


class _CountingComputer:
    """A deterministic compute function that records how often it is invoked.

    Each call increments ``calls`` and returns a value derived deterministically
    from the requested key, so the test can prove both that the function is *not*
    invoked on a cache hit and that it *is* invoked exactly once on a miss.
    """

    def __init__(self):
        self.calls = 0

    def for_key(self, key):
        """Return a zero-argument callable computing the value for ``key``."""

        def compute():
            self.calls += 1
            return f"value-for-{key}"

        return compute


class TestCacheMissComputesAndRecords(unittest.TestCase):
    """A novel input records a miss and computes the value (10.3)."""

    def test_novel_input_records_miss_and_invokes_compute_once(self):
        cache = Cache()
        computer = _CountingComputer()

        result = cache.get_or_compute("alpha", computer.for_key("alpha"))

        self.assertEqual(result, "value-for-alpha")
        # Exactly one computation happened on the miss.
        self.assertEqual(computer.calls, 1)
        # The miss was recorded; no hit was recorded.
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hits, 0)
        # The value is now stored.
        self.assertIn("alpha", cache)
        self.assertEqual(len(cache), 1)

    def test_distinct_novel_inputs_each_record_a_miss(self):
        cache = Cache()
        computer = _CountingComputer()

        cache.get_or_compute("alpha", computer.for_key("alpha"))
        cache.get_or_compute("beta", computer.for_key("beta"))
        cache.get_or_compute("gamma", computer.for_key("gamma"))

        # Three distinct keys -> three computations and three misses.
        self.assertEqual(computer.calls, 3)
        self.assertEqual(cache.misses, 3)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(len(cache), 3)


class TestCacheHitSkipsComputation(unittest.TestCase):
    """A repeated input returns the cached value without recomputing (10.2)."""

    def test_repeated_input_does_not_invoke_compute_again(self):
        cache = Cache()
        computer = _CountingComputer()

        first = cache.get_or_compute("alpha", computer.for_key("alpha"))
        # Second call with the same key must be served from the cache. We pass a
        # compute function that fails the test if it is ever called, proving the
        # model call (compute_fn) is skipped on a hit.
        def must_not_run():
            self.fail("compute_fn must not be invoked on a cache hit")

        second = cache.get_or_compute("alpha", must_not_run)

        self.assertEqual(first, "value-for-alpha")
        self.assertEqual(second, first)
        # Compute ran only for the initial miss, never for the hit.
        self.assertEqual(computer.calls, 1)
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hits, 1)

    def test_hit_and_miss_counts_accumulate_over_workload(self):
        cache = Cache()
        computer = _CountingComputer()

        # Workload: A (miss), A (hit), B (miss), A (hit), B (hit), C (miss).
        cache.get_or_compute("A", computer.for_key("A"))
        cache.get_or_compute("A", computer.for_key("A"))
        cache.get_or_compute("B", computer.for_key("B"))
        cache.get_or_compute("A", computer.for_key("A"))
        cache.get_or_compute("B", computer.for_key("B"))
        cache.get_or_compute("C", computer.for_key("C"))

        # Three distinct keys -> three computations only.
        self.assertEqual(computer.calls, 3)
        self.assertEqual(cache.misses, 3)
        self.assertEqual(cache.hits, 3)
        self.assertEqual(len(cache), 3)

    def test_reset_clears_store_and_counters(self):
        cache = Cache()
        computer = _CountingComputer()

        cache.get_or_compute("alpha", computer.for_key("alpha"))
        cache.get_or_compute("alpha", computer.for_key("alpha"))
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)

        cache.reset()

        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 0)
        self.assertEqual(len(cache), 0)
        self.assertNotIn("alpha", cache)

        # After reset the same key is a miss again and recomputes.
        cache.get_or_compute("alpha", computer.for_key("alpha"))
        self.assertEqual(cache.misses, 1)
        self.assertEqual(computer.calls, 2)


class TestRerankerOrdering(unittest.TestCase):
    """Reranking is deterministic: descending score, identifier tie-break."""

    def test_orders_by_descending_score(self):
        reranker = Reranker(max_context_items=10)
        candidates = [("a", 0.1), ("b", 0.9), ("c", 0.5)]

        result = reranker.rerank(candidates)

        self.assertEqual(result, [("b", 0.9), ("c", 0.5), ("a", 0.1)])

    def test_ties_break_on_identifier_ascending(self):
        reranker = Reranker(max_context_items=10)
        # All equal scores: order must fall back to ascending identifier.
        candidates = [("c", 0.5), ("a", 0.5), ("b", 0.5)]

        result = reranker.rerank(candidates)

        self.assertEqual(result, [("a", 0.5), ("b", 0.5), ("c", 0.5)])

    def test_ordering_is_deterministic_across_input_permutations(self):
        reranker = Reranker(max_context_items=10)
        base = [("a", 0.5), ("b", 0.9), ("c", 0.5), ("d", 0.2)]
        expected = reranker.rerank(base)

        # Reversed input must yield the identical deterministic ordering.
        self.assertEqual(reranker.rerank(list(reversed(base))), expected)


class TestRerankerCap(unittest.TestCase):
    """The result is capped at the configured maximum, never exceeding 10."""

    def test_truncates_to_configured_cap(self):
        reranker = Reranker(max_context_items=3)
        candidates = [(f"id{i:02d}", float(i)) for i in range(20)]

        result = reranker.rerank(candidates)

        self.assertEqual(len(result), 3)
        # The three highest scores are kept, in descending order.
        self.assertEqual(result, [("id19", 19.0), ("id18", 18.0), ("id17", 17.0)])

    def test_result_never_exceeds_ten_items_at_max_cap(self):
        reranker = Reranker(max_context_items=MAX_CONTEXT_ITEMS_LIMIT)
        candidates = [(f"id{i:02d}", float(i)) for i in range(50)]

        result = reranker.rerank(candidates)

        self.assertEqual(len(result), 10)
        self.assertLessEqual(len(result), MAX_CONTEXT_ITEMS_LIMIT)

    def test_default_cap_is_ten(self):
        reranker = Reranker()

        self.assertEqual(reranker.max_context_items, DEFAULT_MAX_CONTEXT_ITEMS)
        self.assertEqual(DEFAULT_MAX_CONTEXT_ITEMS, 10)

    def test_returns_all_when_fewer_candidates_than_cap(self):
        reranker = Reranker(max_context_items=10)
        candidates = [("a", 0.3), ("b", 0.7)]

        result = reranker.rerank(candidates)

        self.assertEqual(result, [("b", 0.7), ("a", 0.3)])

    def test_empty_candidates_returns_empty(self):
        reranker = Reranker(max_context_items=10)

        self.assertEqual(reranker.rerank([]), [])


class TestRerankerConfigurationValidation(unittest.TestCase):
    """A configured maximum above 10 or non-positive is rejected (10.1)."""

    def test_rejects_max_above_limit(self):
        with self.assertRaises(ValueError):
            Reranker(max_context_items=MAX_CONTEXT_ITEMS_LIMIT + 1)

    def test_rejects_large_max(self):
        with self.assertRaises(ValueError):
            Reranker(max_context_items=100)

    def test_rejects_zero_max(self):
        with self.assertRaises(ValueError):
            Reranker(max_context_items=0)

    def test_rejects_negative_max(self):
        with self.assertRaises(ValueError):
            Reranker(max_context_items=-5)

    def test_accepts_boundary_value_of_ten(self):
        # Exactly at the limit is permitted.
        reranker = Reranker(max_context_items=MAX_CONTEXT_ITEMS_LIMIT)
        self.assertEqual(reranker.max_context_items, 10)


if __name__ == "__main__":
    unittest.main()
