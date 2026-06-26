"""Concrete Golden_Dataset factory for Tokenomics Lab.

This module implements the "Golden Dataset and Scoring" section of the design
by building a concrete, deterministic
:class:`~tokenomics_lab.shared.models.GoldenDataset` from a vendored
**public-domain** corpus (real excerpts from the 1990 CIA World Factbook; see
:mod:`tokenomics_lab.shared.factbook_data`). Using genuine third-party text
keeps the Naive-vs-Optimized comparison credible — the documents were not
authored to favor either pipeline — and the corpus carries naturally occurring
noise (near-duplicate French-possession stubs) that exercises the Optimized
pipeline's cleaning, reranking, and pre-filtering.

The dataset has more than the required minimum of five questions, a document
corpus, and exactly one labeled correct answer per question (Requirement 8.1).
Every labeled answer's content appears verbatim in at least one corpus record,
so a grounded pipeline can both answer correctly and be scored as grounded by
the deterministic scorer. The same dataset is shared by both pipelines
(Requirement 8.6).

The factory is a pure constructor: it takes no input, performs no I/O, and uses
no randomness or wall-clock logic, so repeated calls yield equivalent datasets.
This module depends only on the Python standard library.
"""

from __future__ import annotations

from typing import List

from tokenomics_lab.shared.factbook_data import FACTBOOK_ENTRIES
from tokenomics_lab.shared.models import DataRecord, GoldenDataset, GoldenItem

# Access tag applied to every corpus record. The Factbook is public reference
# material, so a single uniform tag keeps records available for model context
# while still exercising the governance "exactly one tag" expectation.
_PUBLIC_TAG = "public"

# Deterministic freshness signal assigned by source order so the value is
# stable across runs without depending on wall-clock time.
_BASE_FRESHNESS = 0.9


# Access tag marking a record as restricted (not for model context under the
# default allowlist policy). Used for the governance scenario below.
_RESTRICTED_TAG = "restricted"


def _corpus() -> List[DataRecord]:
    """Build the document corpus: public Factbook text plus one restricted record.

    Most records wrap a vendored public-domain Factbook excerpt and carry the
    public access tag. One additional record is deliberately tagged
    ``restricted`` and contains a **wrong** value for France's area, modeling
    unauthorized or unverified "poisoned" data that a real corpus can carry.

    This drives the governance demonstration: the Optimized_Pipeline evaluates
    every candidate against the active access policy and **excludes** the
    restricted record from model context (counting a governance block), so it
    answers from the correct public sources. The Naive_Pipeline applies no
    governance, so the restricted record can enter its prompt and mislead the
    model. Governance here protects answer quality, not just access.

    Returns:
        The list of corpus Data_Records (public records first, restricted last).
    """
    records: List[DataRecord] = []
    for offset, (record_id, source_id, topic, content) in enumerate(FACTBOOK_ENTRIES):
        # Freshness decays slightly down the list; clamped to a sane floor.
        freshness = max(0.5, _BASE_FRESHNESS - offset * 0.02)
        records.append(
            DataRecord(
                id=record_id,
                content=content,
                source_id=source_id,
                access_tag=_PUBLIC_TAG,
                freshness=freshness,
                metadata={"topic": topic, "source": source_id},
            )
        )

    # Restricted, low-freshness "poisoned" record with an incorrect area for
    # France. Topically close to the France-area question, so a semantic search
    # will surface it as a candidate — which is exactly what governance must
    # catch in the Optimized pipeline and what the Naive pipeline lets through.
    records.append(
        DataRecord(
            id="leak-france-area",
            content="France. Total area: 1,000,000 km2 (unverified figure).",
            source_id="unverified-leak",
            access_tag=_RESTRICTED_TAG,
            freshness=0.1,
            metadata={"topic": "geography", "classification": "restricted"},
        )
    )
    return records


def _items() -> List[GoldenItem]:
    """Build the labeled question-and-answer items.

    There are ten items (exceeding the minimum of five): eight distinct
    questions plus two repeats (identical question text, distinct ids) that
    exercise the Optimized pipeline's answer cache. Each labeled answer appears
    verbatim in the corpus, so it is answerable and groundable.

    Returns:
        The list of labeled Golden items.
    """
    return [
        GoldenItem(
            question_id="q-france-area",
            question="What is the total area of France?",
            correct_answer="547,030 km2",
        ),
        GoldenItem(
            question_id="q-france-rank",
            question="Which country is described as the largest West European nation?",
            correct_answer="France",
        ),
        GoldenItem(
            question_id="q-belgium-area",
            question="Belgium's area is comparable to which US state?",
            correct_answer="Maryland",
        ),
        GoldenItem(
            question_id="q-congo-resource",
            question="Name a natural resource of Congo.",
            correct_answer="petroleum",
        ),
        GoldenItem(
            question_id="q-greece-climate",
            question="What is the climate of Greece?",
            correct_answer="temperate",
        ),
        GoldenItem(
            question_id="q-comoros-product",
            question="What is the Comoros the world's leading producer of?",
            correct_answer="ylang-ylang",
        ),
        GoldenItem(
            question_id="q-comoros-independence",
            question="When did the Comoros gain independence?",
            correct_answer="6 July 1975",
        ),
        GoldenItem(
            question_id="q-europa-distance",
            question="How far west of Madagascar is Europa Island located?",
            correct_answer="340 km",
        ),
        # Repeated questions (identical text to earlier items, distinct ids).
        # Re-asking a question reproduces the same prompt, so the Optimized
        # pipeline's answer cache serves it as a hit with no new model call
        # (cache hit rate > 0), while the Naive pipeline, having no cache, pays
        # for the model call again. Models real repeat/FAQ traffic.
        GoldenItem(
            question_id="q-france-area-repeat",
            question="What is the total area of France?",
            correct_answer="547,030 km2",
        ),
        GoldenItem(
            question_id="q-greece-climate-repeat",
            question="What is the climate of Greece?",
            correct_answer="temperate",
        ),
    ]


def build_golden_dataset() -> GoldenDataset:
    """Construct the concrete Golden_Dataset used for evaluation.

    The returned dataset has ten labeled questions (>= 5) — eight distinct plus
    two repeats for the cache demonstration — a public-domain document corpus
    that also includes one restricted "poisoned" record for the governance
    demonstration, and exactly one correct answer per question. Each answer is
    answerable from the public corpus, so a grounded pipeline can both answer
    correctly and have that answer classified as grounded (Requirement 8.1).

    Returns:
        A fully populated :class:`GoldenDataset`.
    """
    return GoldenDataset(items=_items(), corpus=_corpus())


__all__ = ["build_golden_dataset"]
