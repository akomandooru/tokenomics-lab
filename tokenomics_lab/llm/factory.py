"""LLM_Client selection factory.

The platform must default to ``Mock_LLM`` when no implementation is explicitly
selected (Requirement 5.3) while still allowing the operator to choose the
real ``Bedrock_LLM`` path (Requirement 5.2). This module centralizes that
selection so the rest of the platform never hard-codes a concrete client.

``Mock_LLM`` is always available because it depends only on the standard
library. ``Bedrock_LLM`` is registered as a *lazy* name slot: it is imported
only when the operator selects it, keeping the AWS SDK import confined to that
module and out of the default offline path (Requirements 5.9, 9.5). The
``Bedrock_LLM`` implementation itself is delivered by a later task; selecting
it before then surfaces a clear configuration error rather than importing a
partially built module.

This module imports only the Python standard library (the Bedrock import is
performed lazily inside the factory function).
"""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Optional

from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.llm.mock_llm import MockLLM

#: The implementation used when no selection is made (Requirement 5.3).
DEFAULT_LLM_NAME = "mock"


def _build_mock(
    *, model_id: Optional[str] = None, region_name: Optional[str] = None
) -> LLMClient:
    """Construct the default standard-library-only Mock_LLM.

    The ``model_id`` and ``region_name`` arguments are accepted for a uniform
    builder signature but ignored: the Mock_LLM is offline and model-agnostic.
    """
    return MockLLM()


def _build_bedrock(
    *, model_id: Optional[str] = None, region_name: Optional[str] = None
) -> LLMClient:
    """Construct the AWS-backed Bedrock_LLM via a lazy import.

    The import is deferred to call time so that the AWS SDK is touched only
    when the operator actually selects Bedrock, preserving the AWS-isolation
    boundary for the default Mock path.

    Args:
        model_id: Optional Bedrock model identifier override. When ``None``,
            ``Bedrock_LLM`` uses its configurable default (Anthropic Claude
            Sonnet 4.6) per Requirement 5.10.
        region_name: Optional AWS region for the Bedrock Runtime client. When
            ``None``, the AWS SDK resolves the region from its standard
            environment / configuration chain.

    Returns:
        A ``Bedrock_LLM`` instance satisfying :class:`LLMClient`.

    Raises:
        ValueError: If the Bedrock implementation is not available (the AWS SDK
            is not installed).
    """
    try:
        module = importlib.import_module("tokenomics_lab.llm.bedrock_llm")
    except ImportError as exc:  # pragma: no cover - exercised once Bedrock lands
        raise ValueError(
            "The 'bedrock' LLM_Client implementation is not available yet."
        ) from exc
    kwargs = {}
    if model_id is not None:
        kwargs["model_id"] = model_id
    if region_name is not None:
        kwargs["region_name"] = region_name
    return module.BedrockLLM(**kwargs)


# Registry of known implementations. Each entry is a keyword-only builder so
# construction (and any associated import) happens only when that name is
# selected. ``Mock_LLM`` is eagerly importable; ``Bedrock_LLM`` is lazy. Every
# builder accepts the same optional ``model_id``/``region_name`` kwargs for a
# uniform call site; the Mock builder ignores them.
_BUILDERS: Dict[str, Callable[..., LLMClient]] = {
    "mock": _build_mock,
    "bedrock": _build_bedrock,
}


def available_llm_names() -> tuple[str, ...]:
    """Return the registered LLM_Client implementation names.

    Returns:
        The known selection names in a stable, sorted order.
    """
    return tuple(sorted(_BUILDERS))


def default_llm_client() -> LLMClient:
    """Return the default LLM_Client implementation.

    Per Requirement 5.3, the default is ``Mock_LLM`` -- the offline,
    deterministic, standard-library-only path.

    Returns:
        A new default ``Mock_LLM`` instance.
    """
    return _BUILDERS[DEFAULT_LLM_NAME]()


def select_llm_client(
    name: Optional[str] = None,
    *,
    model_id: Optional[str] = None,
    region_name: Optional[str] = None,
) -> LLMClient:
    """Select an LLM_Client implementation by name.

    When ``name`` is ``None`` (or omitted), the platform uses the default
    ``Mock_LLM`` (Requirement 5.3). Otherwise the named implementation is
    constructed: ``"mock"`` for the offline default or ``"bedrock"`` for the
    AWS-backed path (Requirement 5.2). Name matching is case-insensitive and
    ignores surrounding whitespace.

    Args:
        name: The implementation name, or ``None`` to use the default.
        model_id: Optional model identifier override, passed to the selected
            implementation. Honored by ``Bedrock_LLM`` (Requirement 5.10) and
            ignored by the offline ``Mock_LLM``.
        region_name: Optional AWS region override, honored by ``Bedrock_LLM``
            and ignored by ``Mock_LLM``.

    Returns:
        An :class:`LLMClient` instance for the selected implementation.

    Raises:
        ValueError: If ``name`` does not match a registered implementation, or
            if the selected implementation is not yet available.
    """
    key = DEFAULT_LLM_NAME if name is None else name.strip().lower()
    builder = _BUILDERS.get(key)
    if builder is None:
        known = ", ".join(available_llm_names())
        raise ValueError(
            f"Unknown LLM_Client implementation {name!r}. Available: {known}."
        )
    return builder(model_id=model_id, region_name=region_name)


__all__ = [
    "DEFAULT_LLM_NAME",
    "available_llm_names",
    "default_llm_client",
    "select_llm_client",
]
