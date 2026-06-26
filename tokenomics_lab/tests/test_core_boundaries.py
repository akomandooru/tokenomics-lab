"""Core naming and dependency boundary tests (Requirements 2.1-2.4).

These structural, offline tests guard the platform's first hard boundary: the
**use-case-agnostic core**. They assert facts about the *shape* of the
``tokenomics_lab.core`` public interfaces rather than runtime behavior, so they
stay fast and deterministic and need no third-party dependency.

What is verified:

* **2.1 / 2.2 - No use-case/RAG vocabulary in core public interfaces.** Every
  public class name, function/method name, parameter name, dataclass field
  name, and module-level constant name defined in the core modules is scanned
  and asserted to expose none of the Retrieval-Augmented-Generation /
  use-case-specific terms (``retrieval``, ``rerank``, ``rag``, ``agentic``,
  ``query-document``, ``top_k``).
* **2.3 - Metering keys on the model call.** ``MeteringEngine.record_call`` (and
  the error-aware ``meter_call``) are attributed by ``pipeline_id`` + ``query_id``,
  never "per retrieval".
* **2.4 - Governance tags Data_Records.** ``GovernanceEngine.tag`` and
  ``evaluate`` operate on :class:`DataRecord`, not on retrieval chunks.

Design note on "chunk" (read carefully before tightening this test):
The project steering lists "chunk" alongside "retrieval" as a term to keep out
of the core. However, the design's "Components and Interfaces" section *defines*
``Processing_Engine.chunk(record, strategy) -> list[Chunk]`` and the ``Chunk``
data model as legitimate, use-case-neutral *core processing* primitives. The
real prohibition (Requirement 2.2, and the requirement glossary) targets
**Retrieval-Augmented-Generation vocabulary** leaking into the core public
surface. Accordingly, this test treats ``chunk``/``Chunk`` as permitted core
vocabulary and instead enforces the absence of RAG-specific terms. Flagging
``chunk`` here would contradict the design's explicit component definitions, so
it is intentionally excluded from the forbidden set.

These tests use only the standard-library ``unittest``, ``ast``, ``inspect``,
and ``typing`` modules and run fully offline.
"""

import ast
import inspect
import re
import typing
import unittest

from tokenomics_lab.core import (
    governance,
    ingestion,
    metering,
    metrics,
    orchestrator,
    processing,
)
from tokenomics_lab.core.governance import GovernanceEngine
from tokenomics_lab.core.metering import MeteringEngine
from tokenomics_lab.shared.models import DataRecord

# The five Platform_Core layers plus the metrics collector. Every public
# identifier defined in these modules must be use-case-neutral (2.1, 2.2).
CORE_MODULES = [
    governance,
    ingestion,
    metering,
    metrics,
    orchestrator,
    processing,
]

# --- Forbidden vocabulary --------------------------------------------------
#
# Whole-token terms that are specific to Retrieval-Augmented Generation or to a
# particular use case and therefore must not appear in any core public
# identifier. "chunk" is deliberately NOT here: per design.md it is a core
# processing primitive (see the module docstring above).
FORBIDDEN_TERMS = frozenset(
    {
        "retrieval",
        "retrieve",
        "retriever",
        "retrieves",
        "rerank",
        "reranker",
        "reranking",
        "reranked",
        "rag",
        "agentic",
        "topk",  # catches a bare "topk" identifier
    }
)

# Compound markers detected from adjacent tokens (so the generic tokens on their
# own are not falsely flagged): "top_k"/"topK" -> top+k, "query-document" ->
# query+document. Using adjacency rather than substring avoids false positives
# like "stopkeyword".
FORBIDDEN_PAIRS = frozenset({"topk", "querydocument"})

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM_RE = re.compile(r"[^0-9a-zA-Z]+")


def _tokens(name):
    """Tokenize an identifier into lowercase word units.

    Honors snake_case, kebab-case, and camelCase boundaries so that
    ``RetrievalNode`` -> ``("retrieval", "node")`` and ``top_k`` -> ``("top", "k")``.
    """
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", name)
    spaced = _NON_ALNUM_RE.sub(" ", spaced)
    return [t.lower() for t in spaced.split() if t]


def _forbidden_in(name):
    """Return the set of forbidden terms an identifier ``name`` exposes."""
    toks = _tokens(name)
    found = {t for t in toks if t in FORBIDDEN_TERMS}
    for i in range(len(toks) - 1):
        pair = toks[i] + toks[i + 1]
        if pair in FORBIDDEN_PAIRS:
            found.add(pair)
    return found


def _arg_identifiers(module, func_node, qualname):
    """Yield (description, identifier) for each non-self/cls parameter name."""
    args = func_node.args
    collected = (
        list(args.posonlyargs)
        + list(args.args)
        + list(args.kwonlyargs)
    )
    if args.vararg is not None:
        collected.append(args.vararg)
    if args.kwarg is not None:
        collected.append(args.kwarg)
    items = []
    for arg in collected:
        if arg.arg in ("self", "cls"):
            continue
        items.append(
            (f"{module.__name__}.{qualname} (parameter '{arg.arg}')", arg.arg)
        )
    return items


def _collect_public_identifiers(module):
    """Collect every public identifier defined in ``module`` via AST.

    Parsing the source (rather than using ``dir``) ensures we examine only
    symbols *defined* in the core module itself, never names imported from the
    shared layer, and gives reliable access to parameter and field names.

    Returns a list of ``(description, identifier)`` tuples covering:
      * top-level public class names,
      * top-level public function names and their parameter names,
      * public method names of public classes and their parameter names
        (``__init__`` parameters are included; the dunder name itself is not),
      * public dataclass/class-level field names,
      * public module-level constant names.
    """
    source_path = inspect.getsourcefile(module)
    with open(source_path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=source_path)

    items = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            items.append((f"{module.__name__}.{node.name} (function)", node.name))
            items.extend(_arg_identifiers(module, node, node.name))

        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            items.append((f"{module.__name__}.{node.name} (class)", node.name))
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_init = sub.name == "__init__"
                    if not sub.name.startswith("_"):
                        items.append(
                            (
                                f"{module.__name__}.{node.name}.{sub.name} (method)",
                                sub.name,
                            )
                        )
                    # Scan parameters of public methods and of __init__.
                    if not sub.name.startswith("_") or is_init:
                        items.extend(
                            _arg_identifiers(
                                module, sub, f"{node.name}.{sub.name}"
                            )
                        )
                elif isinstance(sub, ast.AnnAssign) and isinstance(
                    sub.target, ast.Name
                ):
                    field_name = sub.target.id
                    if not field_name.startswith("_"):
                        items.append(
                            (
                                f"{module.__name__}.{node.name}.{field_name} (field)",
                                field_name,
                            )
                        )

        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    items.append(
                        (f"{module.__name__}.{target.id} (constant)", target.id)
                    )

        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if not node.target.id.startswith("_"):
                items.append(
                    (
                        f"{module.__name__}.{node.target.id} (constant)",
                        node.target.id,
                    )
                )

    return items


class TestForbiddenTermDetector(unittest.TestCase):
    """Guard the detector itself so the boundary scan is meaningful.

    A scan that can never fail is worthless. These cases prove the detector
    catches RAG vocabulary, recognizes compound forms, and (per the design)
    does NOT flag the legitimate core ``chunk`` vocabulary.
    """

    def test_detects_rag_terms(self):
        self.assertEqual(_forbidden_in("RetrievalNode"), {"retrieval"})
        self.assertEqual(_forbidden_in("rerank_candidates"), {"rerank"})
        self.assertIn("rag", _forbidden_in("RagPlugin"))
        self.assertIn("agentic", _forbidden_in("agentic_loop"))

    def test_detects_compound_terms(self):
        self.assertIn("topk", _forbidden_in("top_k"))
        self.assertIn("topk", _forbidden_in("topK"))
        self.assertIn("querydocument", _forbidden_in("query_document"))
        self.assertIn("querydocument", _forbidden_in("query-document"))

    def test_does_not_flag_generic_or_core_chunk_vocabulary(self):
        # "chunk"/"Chunk" are legitimate core processing primitives per design.
        self.assertEqual(_forbidden_in("chunk"), set())
        self.assertEqual(_forbidden_in("ChunkStrategy"), set())
        self.assertEqual(_forbidden_in("FixedSizeChunkStrategy"), set())
        # Generic core identifiers must not trip the detector.
        self.assertEqual(_forbidden_in("ProcessingEngine"), set())
        self.assertEqual(_forbidden_in("pipeline_id"), set())
        self.assertEqual(_forbidden_in("query_id"), set())
        self.assertEqual(_forbidden_in("DataRecord"), set())

    def test_collector_finds_known_core_identifiers(self):
        # Sanity check that the AST collector actually returns identifiers for a
        # core module, so an empty scan cannot vacuously pass.
        names = {ident for _desc, ident in _collect_public_identifiers(metering)}
        self.assertIn("MeteringEngine", names)
        self.assertIn("record_call", names)
        self.assertIn("pipeline_id", names)


class TestCoreHasNoUseCaseVocabulary(unittest.TestCase):
    """Core public interfaces expose no RAG/use-case identifiers (2.1, 2.2)."""

    def test_no_forbidden_terms_in_any_core_identifier(self):
        violations = []
        for module in CORE_MODULES:
            for description, identifier in _collect_public_identifiers(module):
                found = _forbidden_in(identifier)
                if found:
                    violations.append(
                        f"{description}: exposes {sorted(found)}"
                    )

        self.assertEqual(
            violations,
            [],
            "Core public interfaces must expose no use-case/RAG-specific "
            "vocabulary (Requirements 2.1, 2.2). Violations:\n  "
            + "\n  ".join(violations),
        )

    def test_each_core_module_is_scanned(self):
        # Every core module must yield at least one public identifier; a module
        # that silently parses to nothing would weaken the guarantee above.
        for module in CORE_MODULES:
            with self.subTest(module=module.__name__):
                identifiers = _collect_public_identifiers(module)
                self.assertTrue(
                    identifiers,
                    f"{module.__name__} yielded no public identifiers to scan",
                )


class TestMeteringKeysOnModelCall(unittest.TestCase):
    """Metering attributes each call to a pipeline + query, not retrieval (2.3)."""

    def test_record_call_keys_on_pipeline_and_query(self):
        params = set(inspect.signature(MeteringEngine.record_call).parameters)
        self.assertIn("pipeline_id", params)
        self.assertIn("query_id", params)

    def test_meter_call_keys_on_pipeline_and_query(self):
        params = set(inspect.signature(MeteringEngine.meter_call).parameters)
        self.assertIn("pipeline_id", params)
        self.assertIn("query_id", params)

    def test_metering_call_parameters_have_no_retrieval_vocabulary(self):
        # The metering surface keys on the *model call*; no parameter may be
        # named for retrieval/chunked vocabulary (2.3).
        for method_name in ("record_call", "meter_call", "meter_response"):
            method = getattr(MeteringEngine, method_name)
            for param in inspect.signature(method).parameters:
                with self.subTest(method=method_name, param=param):
                    self.assertEqual(
                        _forbidden_in(param),
                        set(),
                        f"{method_name} parameter '{param}' exposes "
                        f"use-case vocabulary",
                    )

    def test_record_call_signature_is_keyed_by_call_attributes_in_order(self):
        # The recorded unit is attributed by pipeline + query, then the call's
        # own token counts -- never by a retrieval index.
        params = inspect.signature(MeteringEngine.record_call).parameters
        self.assertEqual(
            ["pipeline_id", "query_id", "input_tokens", "output_tokens"],
            [p for p in params if p != "self"],
        )


class TestGovernanceTagsDataRecords(unittest.TestCase):
    """Governance tags Data_Records, never retrieval chunks (2.4)."""

    def test_tag_operates_on_data_record(self):
        hints = typing.get_type_hints(GovernanceEngine.tag)
        self.assertIn("record", hints)
        self.assertIs(hints["record"], DataRecord)

    def test_evaluate_operates_on_data_record(self):
        hints = typing.get_type_hints(GovernanceEngine.evaluate)
        self.assertIn("record", hints)
        self.assertIs(hints["record"], DataRecord)

    def test_assemble_operates_on_data_records(self):
        # assemble takes a list[DataRecord]; confirm the element type is the
        # core Data_Record model and the parameter is named neutrally.
        hints = typing.get_type_hints(GovernanceEngine.assemble)
        self.assertIn("records", hints)
        self.assertEqual(typing.get_args(hints["records"]), (DataRecord,))

    def test_governance_public_identifiers_have_no_retrieval_vocabulary(self):
        for description, identifier in _collect_public_identifiers(governance):
            with self.subTest(identifier=identifier):
                self.assertEqual(
                    _forbidden_in(identifier),
                    set(),
                    f"{description} exposes use-case vocabulary",
                )


if __name__ == "__main__":
    unittest.main()
