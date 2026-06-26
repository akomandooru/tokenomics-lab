"""Use_Case_Plugins.

Workload-specific behavior lives here behind the generic
``prepare -> run -> evaluate`` contract. The RAG plugin is the first reference
plugin; an agentic multi-step plugin is the second. Plugins depend on the
core; the core never depends on plugins.
"""

from tokenomics_lab.plugins.interface import (
    EvaluationResult,
    PluginContext,
    PluginRegistry,
    UseCasePlugin,
)
from tokenomics_lab.plugins.rag import RagConfig, RagPlugin

__all__ = [
    "EvaluationResult",
    "PluginContext",
    "PluginRegistry",
    "UseCasePlugin",
    "RagConfig",
    "RagPlugin",
]
