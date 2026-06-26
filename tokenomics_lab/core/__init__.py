"""Platform_Core: the use-case-agnostic layers of the platform.

Houses the Ingestion_Engine, Processing_Engine, Orchestrator,
Governance_Engine, and Metering_Engine. These layers expose no
use-case-specific vocabulary and depend only on the Python standard library.
The core never depends on plugins.
"""
