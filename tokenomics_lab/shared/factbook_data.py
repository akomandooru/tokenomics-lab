"""Vendored public-domain evaluation corpus (CIA World Factbook, 1990).

This module holds a small, static set of real reference passages used to build
the Golden_Dataset corpus. Using genuine third-party text (rather than authored
sentences) makes the Naive-vs-Optimized comparison credible: the documents were
not written to flatter either pipeline.

Source and license
-------------------
All passages are verbatim excerpts from *The 1990 CIA World Factbook*, produced
by the United States Central Intelligence Agency and published in the public
domain. Retrieved from Project Gutenberg eBook #14
(https://www.gutenberg.org/ebooks/14). The Factbook is a U.S. Government work
and is in the public domain; it "may be copied freely without permission".

The text is vendored statically (checked in here), not fetched at runtime, so
the platform still runs fully offline and deterministically with zero
third-party dependencies.

Realistic noise
---------------
The corpus deliberately includes the kind of messiness real corpora carry, as
it occurs naturally in the source — notably several near-duplicate French
overseas-possession stubs (Bassas da India, Europa Island, Glorioso Islands)
that share almost identical "claimed by Madagascar / no economic activity"
text. These act as genuine retrieval distractors. None of it is hand-tuned to
favor a pipeline; it is the source data as published.

Each entry is a ``(id, source_id, topic, content)`` tuple. ``content`` is the
real excerpt; ``topic`` feeds the Optimized pipeline's metadata pre-filter.
"""

from __future__ import annotations

from typing import List, Tuple

# (id, source_id, topic, content) — content is verbatim public-domain text.
FACTBOOK_ENTRIES: List[Tuple[str, str, str, str]] = [
    (
        "wfb-france-geography",
        "cia-world-factbook-1990",
        "geography",
        "France. Total area: 547,030 km2; land area: 545,630 km2; includes "
        "Corsica and the rest of metropolitan France, but excludes the "
        "overseas administrative divisions. Comparative area: slightly more "
        "than twice the size of Colorado. Natural resources: coal, iron ore, "
        "bauxite, fish, timber, zinc, potash. Note: largest West European "
        "nation.",
    ),
    (
        "wfb-france-people",
        "cia-world-factbook-1990",
        "demographics",
        "France. Population: 56,358,331 (July 1990), growth rate 0.4% (1990). "
        "Life expectancy at birth: 73 years male, 82 years female (1990). "
        "Language: French (100% of population); rapidly declining regional "
        "dialects (Provencal, Breton, Alsatian, Corsican, Catalan, Basque, "
        "Flemish).",
    ),
    (
        "wfb-belgium-geography",
        "cia-world-factbook-1990",
        "geography",
        "Belgium. Total area: 30,510 km2; land area: 30,230 km2. Comparative "
        "area: slightly larger than Maryland. Land boundaries: 1,385 km total; "
        "France 620 km, Luxembourg 148 km, Netherlands 450 km, FRG 167 km. "
        "Climate: temperate; mild winters, cool summers; rainy, humid, cloudy. "
        "Natural resources: coal, natural gas.",
    ),
    (
        "wfb-congo-geography",
        "cia-world-factbook-1990",
        "geography",
        "Congo. Total area: 342,000 km2; land area: 341,500 km2. Comparative "
        "area: slightly smaller than Montana. Natural resources: petroleum, "
        "timber, potash, lead, zinc, uranium, copper, phosphates, natural gas. "
        "Climate: tropical; rainy season (March to June); dry season (June to "
        "October).",
    ),
    (
        "wfb-greece-geography",
        "cia-world-factbook-1990",
        "geography",
        "Greece. Total area: 131,940 km2; land area: 130,800 km2. Comparative "
        "area: slightly smaller than Alabama. Climate: temperate; mild, wet "
        "winters; hot, dry summers. Terrain: mostly mountains with ranges "
        "extending into sea as peninsulas or chains of islands.",
    ),
    (
        "wfb-comoros-economy",
        "cia-world-factbook-1990",
        "economy",
        "Comoros. Agriculture, including fishing and forestry, is the leading "
        "sector of the economy. It contributes about 40% to GDP and employs "
        "80% of the labor force. The country is the world's leading producer "
        "of essence of ylang-ylang (for perfumes) and second-largest producer "
        "of vanilla; large net food importer.",
    ),
    (
        "wfb-comoros-government",
        "cia-world-factbook-1990",
        "government",
        "Comoros. Independence: 6 July 1975 (from France). Legal system: "
        "French and Muslim law in a new consolidated code. Suffrage: universal "
        "at age 18.",
    ),
    (
        "wfb-bassas-da-india",
        "cia-world-factbook-1990",
        "geography",
        "Bassas da India (French possession). Total area: undetermined. "
        "Terrain: a volcanic rock 2.4 m high. Disputes: claimed by Madagascar. "
        "Overview: no economic activity. Note: navigational hazard since it is "
        "usually under water during high tide; located in southern Mozambique "
        "Channel about halfway between Africa and Madagascar.",
    ),
    (
        "wfb-europa-island",
        "cia-world-factbook-1990",
        "geography",
        "Europa Island (French possession). Total area: 28 km2; land area: 28 "
        "km2. Comparative area: about 0.2 times the size of Washington, DC. "
        "Disputes: claimed by Madagascar. Environment: wildlife sanctuary. "
        "Note: located in the Mozambique Channel 340 km west of Madagascar.",
    ),
    (
        "wfb-glorioso-islands",
        "cia-world-factbook-1990",
        "geography",
        "Glorioso Islands (French possession). Total area: 5 km2. Natural "
        "resources: guano, coconuts. Disputes: claimed by Madagascar. Note: "
        "located in the Indian Ocean just north of the Mozambique Channel "
        "between Africa and Madagascar.",
    ),
    (
        "wfb-falkland-islands",
        "cia-world-factbook-1990",
        "geography",
        "Falkland Islands (Islas Malvinas). Comparative area: slightly smaller "
        "than Connecticut. Disputes: administered by the UK, claimed by "
        "Argentina. Climate: cold marine; strong westerly winds, cloudy, "
        "humid.",
    ),
]

__all__ = ["FACTBOOK_ENTRIES"]
