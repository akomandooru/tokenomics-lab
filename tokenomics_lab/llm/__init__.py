"""LLM_Client boundary.

All model calls flow through a single ``LLMClient`` interface. ``Mock_LLM``
(default, standard-library-only, deterministic, offline) and ``Bedrock_LLM``
(real AWS evaluation path) are the two implementations. ``Bedrock_LLM`` is the
only module in the platform permitted to import the AWS SDK or any third-party
dependency.

The :func:`select_llm_client` / :func:`default_llm_client` factory chooses an
implementation, defaulting to ``Mock_LLM`` when none is selected. ``Bedrock_LLM``
is registered as a lazy name slot so the AWS SDK is imported only when selected.
"""

from tokenomics_lab.llm.client import LLMClient
from tokenomics_lab.llm.factory import (
    DEFAULT_LLM_NAME,
    available_llm_names,
    default_llm_client,
    select_llm_client,
)
from tokenomics_lab.llm.mock_llm import MockLLM

__all__ = [
    "LLMClient",
    "MockLLM",
    "DEFAULT_LLM_NAME",
    "available_llm_names",
    "default_llm_client",
    "select_llm_client",
]
