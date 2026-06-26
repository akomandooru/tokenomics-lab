"""Unit tests for deterministic embeddings and cosine similarity.

These tests cover the shared embedding vectorizer
(:mod:`tokenomics_lab.shared.embeddings`) and the cosine similarity used by the
in-memory Vector_Store (:mod:`tokenomics_lab.shared.vector_store`). They use
only the standard-library ``unittest`` framework and run fully offline.

Requirements exercised:
    * 9.3 - cosine similarity is produced in the inclusive range [-1.0, 1.0].
    * 9.4 - the embedding algorithm is deterministic: identical input yields an
      identical embedding vector across repeated runs.
    * 9.6 - cosine similarity for a zero-magnitude vector returns exactly 0.0.
"""

import math
import unittest

from tokenomics_lab.shared.embeddings import (
    DEFAULT_DIMENSIONS,
    HashingEmbedder,
    embed_text,
)
from tokenomics_lab.shared.models import Embedding
from tokenomics_lab.shared.vector_store import VectorStore, cosine_similarity


class TestEmbeddingDeterminism(unittest.TestCase):
    """Requirement 9.4: identical input yields identical vectors."""

    def test_embedder_identical_input_yields_identical_vector(self):
        embedder = HashingEmbedder(dimensions=64)
        first = embedder.embed("The quick brown fox jumps over the lazy dog.")
        second = embedder.embed("The quick brown fox jumps over the lazy dog.")
        self.assertEqual(first.vector, second.vector)

    def test_separate_embedder_instances_agree(self):
        # Determinism must hold across instances, not just repeated calls on one.
        a = HashingEmbedder(dimensions=64).embed("tokenomics lab")
        b = HashingEmbedder(dimensions=64).embed("tokenomics lab")
        self.assertEqual(a.vector, b.vector)

    def test_embed_text_helper_is_deterministic(self):
        self.assertEqual(embed_text("repeatable text").vector,
                         embed_text("repeatable text").vector)

    def test_default_dimensions_is_64(self):
        self.assertEqual(DEFAULT_DIMENSIONS, 64)
        self.assertEqual(len(embed_text("anything").vector), 64)

    def test_distinct_input_generally_differs(self):
        embedder = HashingEmbedder(dimensions=64)
        self.assertNotEqual(
            embedder.embed("alpha beta gamma").vector,
            embedder.embed("delta epsilon zeta").vector,
        )

    def test_nonzero_embedding_is_l2_normalized(self):
        vector = HashingEmbedder(dimensions=64).embed("normalize me").vector
        magnitude = math.sqrt(sum(component * component for component in vector))
        self.assertAlmostEqual(magnitude, 1.0, places=9)

    def test_empty_input_yields_zero_vector(self):
        vector = HashingEmbedder(dimensions=64).embed("").vector
        self.assertEqual(vector, tuple([0.0] * 64))


class TestCosineSimilarityRange(unittest.TestCase):
    """Requirement 9.3: similarity stays within the inclusive [-1.0, 1.0]."""

    def test_similarity_within_bounds_for_embedded_text(self):
        embedder = HashingEmbedder(dimensions=64)
        phrases = [
            "the cost of tokens",
            "naive pipeline baseline",
            "optimized pipeline reranking and caching",
            "deterministic embeddings",
            "the cost of tokens grows",
        ]
        embeddings = [embedder.embed(p) for p in phrases]
        for left in embeddings:
            for right in embeddings:
                similarity = cosine_similarity(left, right)
                self.assertGreaterEqual(similarity, -1.0)
                self.assertLessEqual(similarity, 1.0)

    def test_identical_vectors_have_similarity_one(self):
        emb = embed_text("identical content")
        self.assertAlmostEqual(cosine_similarity(emb, emb), 1.0, places=9)

    def test_opposite_vectors_clamp_to_negative_one(self):
        positive = Embedding(vector=(1.0, 0.0, 0.0))
        negative = Embedding(vector=(-1.0, 0.0, 0.0))
        similarity = cosine_similarity(positive, negative)
        self.assertEqual(similarity, -1.0)
        self.assertGreaterEqual(similarity, -1.0)

    def test_orthogonal_vectors_have_zero_similarity(self):
        a = Embedding(vector=(1.0, 0.0))
        b = Embedding(vector=(0.0, 1.0))
        self.assertEqual(cosine_similarity(a, b), 0.0)

    def test_dimension_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cosine_similarity(Embedding(vector=(1.0, 0.0)),
                              Embedding(vector=(1.0, 0.0, 0.0)))


class TestCosineSimilarityZeroMagnitude(unittest.TestCase):
    """Requirement 9.6: zero-magnitude operands return exactly 0.0."""

    def test_zero_first_operand_returns_zero(self):
        zero = Embedding(vector=(0.0, 0.0, 0.0))
        other = Embedding(vector=(1.0, 2.0, 3.0))
        result = cosine_similarity(zero, other)
        self.assertEqual(result, 0.0)

    def test_zero_second_operand_returns_zero(self):
        other = Embedding(vector=(1.0, 2.0, 3.0))
        zero = Embedding(vector=(0.0, 0.0, 0.0))
        self.assertEqual(cosine_similarity(other, zero), 0.0)

    def test_both_zero_operands_return_zero(self):
        zero = Embedding(vector=(0.0, 0.0))
        self.assertEqual(cosine_similarity(zero, zero), 0.0)

    def test_empty_input_embedding_is_zero_magnitude(self):
        # The all-zero embedding from empty text must compare as 0.0, not error.
        empty = embed_text("")
        populated = embed_text("real content")
        self.assertEqual(cosine_similarity(empty, populated), 0.0)


class TestVectorStoreSearch(unittest.TestCase):
    """Supporting coverage: the store ranks by similarity deterministically."""

    def test_search_orders_by_descending_similarity(self):
        embedder = HashingEmbedder(dimensions=64)
        store = VectorStore()
        store.add("match", embedder.embed("token cost growth"))
        store.add("other", embedder.embed("completely unrelated phrasing here"))

        query = embedder.embed("token cost growth")
        results = store.search(query, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0], "match")
        # Best match is the identical text, so its similarity should be ~1.0.
        self.assertAlmostEqual(results[0][1], 1.0, places=9)
        self.assertGreaterEqual(results[0][1], results[1][1])

    def test_search_with_nonpositive_top_k_returns_empty(self):
        store = VectorStore()
        store.add("only", embed_text("anything"))
        self.assertEqual(store.search(embed_text("anything"), top_k=0), [])


if __name__ == "__main__":
    unittest.main()
