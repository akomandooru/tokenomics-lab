"""Standard-library-only and AWS-isolation import-boundary tests.

These tests validate the two structural boundaries the demo's thesis rests on,
implemented as a static import-graph assertion over the package source plus a
smoke run of the offline Mock path:

* **Standard-library-only Mock path (Requirements 9.1, 5.4).** With ``Mock_LLM``
  selected, the full pipeline -- and in particular the Tokenizer, Vector_Store,
  Processing_Engine, and Mock_LLM -- imports only the Python standard library,
  requiring zero third-party installs and no network access. This is checked
  both statically (no non-stdlib top-level import anywhere outside the isolated
  AWS module) and dynamically (a default Mock comparison run completes offline
  without ever importing the AWS SDK).
* **AWS isolation (Requirements 5.9, 9.5).** ``Bedrock_LLM`` is the *only*
  module permitted to import the AWS SDK (``boto3`` / ``botocore``) or any
  third-party package. Every other module imports only the standard library.

Implementation notes:

* The analysis is purely static: each package source file is parsed with the
  standard-library :mod:`ast` module and every ``import`` / ``from ... import``
  statement is collected, **including imports nested inside functions** (the
  Bedrock module imports ``boto3`` lazily inside a method). The default test
  path therefore never imports ``boto3`` itself -- it does not need to be
  installed -- so the offline suite stays self-contained.
* A top-level module name is classified as standard library via
  :data:`sys.stdlib_module_names` (Python 3.10+). The project's own package
  (``tokenomics_lab``) and relative imports are treated as internal, not
  third-party.

All tests use only the standard-library ``unittest`` framework and run fully
offline.

Requirements exercised: 9.1, 9.5, 5.4, 5.9.
"""

from __future__ import annotations

import ast
import os
import sys
import unittest
from typing import Dict, Set

import tokenomics_lab

#: The import name of the project's own top-level package. Imports of this
#: package (and relative imports within it) are internal, not third-party.
PACKAGE_NAME = tokenomics_lab.__name__

#: Absolute path to the package source root, derived from the imported package
#: rather than hard-coded so the test is location-independent.
PACKAGE_ROOT = os.path.dirname(os.path.abspath(tokenomics_lab.__file__))

#: The modules permitted to break the standard-library-only rule by importing
#: the AWS SDK / third-party code (Requirements 5.9, 9.5): the Bedrock LLM and
#: the Bedrock embedding client. Expressed as paths relative to the package
#: root using OS-native separators.
BEDROCK_REL_PATH = os.path.join("llm", "bedrock_llm.py")
BEDROCK_EMBEDDINGS_REL_PATH = os.path.join("llm", "bedrock_embeddings.py")
AWS_PERMITTED_PATHS = frozenset({BEDROCK_REL_PATH, BEDROCK_EMBEDDINGS_REL_PATH})

#: Top-level module names that are part of the standard library or otherwise
#: always permitted (the project's own package and the ``__future__`` pseudo
#: module). ``sys.stdlib_module_names`` is the authoritative stdlib set on
#: Python 3.10+.
_ALWAYS_ALLOWED = frozenset({PACKAGE_NAME, "__future__"})

#: The AWS SDK top-level module names that must appear nowhere but Bedrock_LLM.
AWS_SDK_MODULES = frozenset({"boto3", "botocore"})


def _iter_package_source_files():
    """Yield ``(relative_path, absolute_path)`` for every package ``.py`` file.

    Skips ``__pycache__`` directories. Relative paths use OS-native separators
    and are relative to :data:`PACKAGE_ROOT`.
    """
    for dirpath, dirnames, filenames in os.walk(PACKAGE_ROOT):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            absolute = os.path.join(dirpath, filename)
            relative = os.path.relpath(absolute, PACKAGE_ROOT)
            yield relative, absolute


def _top_level_imports(source: str) -> Set[str]:
    """Return the set of top-level module names imported anywhere in ``source``.

    Walks the entire AST so imports nested inside functions, methods, or
    conditionals are captured as well as module-level ones (Bedrock_LLM imports
    ``boto3`` lazily inside a method). For ``import a.b.c`` the top-level name
    ``a`` is recorded; for ``from a.b import c`` the top-level name ``a`` is
    recorded. Relative imports (``from . import x``) have no top-level external
    name and are skipped as internal.
    """
    tree = ast.parse(source)
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            # level > 0 denotes a relative (intra-package) import with no
            # external top-level module name.
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def _third_party_imports_by_file() -> Dict[str, Set[str]]:
    """Map each package file to the set of third-party modules it imports.

    A module name is third-party when it is neither in
    :data:`sys.stdlib_module_names`, nor the project's own package, nor the
    ``__future__`` pseudo module. Files with no third-party imports are omitted
    from the returned mapping.
    """
    stdlib = sys.stdlib_module_names
    result: Dict[str, Set[str]] = {}
    for relative, absolute in _iter_package_source_files():
        with open(absolute, "r", encoding="utf-8") as handle:
            source = handle.read()
        imports = _top_level_imports(source)
        third_party = {
            name
            for name in imports
            if name not in stdlib and name not in _ALWAYS_ALLOWED
        }
        if third_party:
            result[relative] = third_party
    return result


class TestPackageFixture(unittest.TestCase):
    """Sanity checks that the static analysis actually inspects the package."""

    def test_package_root_exists(self) -> None:
        self.assertTrue(os.path.isdir(PACKAGE_ROOT))

    def test_finds_a_representative_set_of_modules(self) -> None:
        relatives = {rel for rel, _ in _iter_package_source_files()}
        # The components named by Requirement 9.1 must all be present, plus the
        # isolated AWS module, so the boundary assertions below are meaningful.
        expected = {
            os.path.join("shared", "tokenizer.py"),
            os.path.join("shared", "vector_store.py"),
            os.path.join("core", "processing.py"),
            os.path.join("llm", "mock_llm.py"),
            BEDROCK_REL_PATH,
        }
        self.assertTrue(
            expected.issubset(relatives),
            msg=f"missing expected modules: {sorted(expected - relatives)}",
        )

    def test_stdlib_module_names_available(self) -> None:
        # The classification relies on sys.stdlib_module_names (Python 3.10+).
        self.assertTrue(hasattr(sys, "stdlib_module_names"))
        self.assertIn("os", sys.stdlib_module_names)
        self.assertIn("ast", sys.stdlib_module_names)


class TestStandardLibraryOnlyBoundary(unittest.TestCase):
    """Only Bedrock_LLM imports third-party code (Requirements 9.1, 5.4, 9.5)."""

    def test_no_third_party_imports_outside_bedrock(self) -> None:
        offenders = {
            rel: mods
            for rel, mods in _third_party_imports_by_file().items()
            if rel not in AWS_PERMITTED_PATHS
        }
        self.assertEqual(
            offenders,
            {},
            msg=(
                "third-party imports found outside the AWS-isolated modules "
                f"(only the standard library is permitted elsewhere): {offenders}"
            ),
        )

    def test_requirement_9_1_components_are_stdlib_only(self) -> None:
        # The components Requirement 9.1 names explicitly must be std-lib only.
        third_party = _third_party_imports_by_file()
        for relative in (
            os.path.join("shared", "tokenizer.py"),
            os.path.join("shared", "vector_store.py"),
            os.path.join("core", "processing.py"),
            os.path.join("llm", "mock_llm.py"),
        ):
            with self.subTest(module=relative):
                self.assertNotIn(
                    relative,
                    third_party,
                    msg=(
                        f"{relative} imports third-party modules "
                        f"{third_party.get(relative)}; it must use only the "
                        "standard library (Requirement 9.1)."
                    ),
                )


class TestAwsIsolationBoundary(unittest.TestCase):
    """The AWS SDK is confined to Bedrock_LLM alone (Requirements 5.9, 9.5)."""

    def test_aws_sdk_imported_only_by_bedrock(self) -> None:
        for relative, absolute in _iter_package_source_files():
            with open(absolute, "r", encoding="utf-8") as handle:
                source = handle.read()
            imports = _top_level_imports(source)
            aws_imports = imports & AWS_SDK_MODULES
            with self.subTest(module=relative):
                if relative in AWS_PERMITTED_PATHS:
                    continue
                self.assertEqual(
                    aws_imports,
                    set(),
                    msg=(
                        f"{relative} imports the AWS SDK {sorted(aws_imports)}; "
                        "only the Bedrock modules may touch AWS "
                        "(Requirements 5.9, 9.5)."
                    ),
                )

    def test_bedrock_is_the_module_that_imports_the_aws_sdk(self) -> None:
        # The isolation claim is only meaningful if the AWS SDK truly lives in
        # Bedrock_LLM: confirm it imports boto3 (lazily, but visible to AST).
        bedrock_path = os.path.join(PACKAGE_ROOT, BEDROCK_REL_PATH)
        with open(bedrock_path, "r", encoding="utf-8") as handle:
            imports = _top_level_imports(handle.read())
        self.assertIn(
            "boto3",
            imports,
            msg="Bedrock_LLM is expected to import boto3 (the AWS SDK).",
        )


class TestMockPathSmokeRun(unittest.TestCase):
    """A default Mock run completes offline without importing the AWS SDK."""

    def test_mock_comparison_runs_offline_without_aws_sdk(self) -> None:
        # Import the entry point lazily so its module graph is exercised here,
        # then run the default (Mock_LLM) comparison end to end.
        from tokenomics_lab.cli import run_comparison

        result = run_comparison()
        self.assertTrue(
            result.is_ok,
            msg="default Mock comparison run should succeed offline",
        )

        # AWS isolation at runtime: selecting the default Mock path must never
        # import the AWS SDK. boto3 need not even be installed for the offline
        # suite, so it must be absent from the loaded modules after the run.
        self.assertNotIn("boto3", sys.modules)
        self.assertNotIn("botocore", sys.modules)

    def test_mock_run_is_deterministic(self) -> None:
        # Determinism underpins the offline credibility claim (5.4 / 9.1):
        # identical inputs yield an identical report across runs.
        from tokenomics_lab.cli import run_comparison

        first = run_comparison()
        second = run_comparison()
        self.assertTrue(first.is_ok and second.is_ok)
        self.assertEqual(first.unwrap().text, second.unwrap().text)


if __name__ == "__main__":
    unittest.main()
