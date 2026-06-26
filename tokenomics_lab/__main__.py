"""Package entry point: ``python -m tokenomics_lab``.

Delegates to :func:`tokenomics_lab.cli.main`, which wires the whole platform
into one end-to-end comparison run and emits the Metrics_Report. The default
run uses the offline, deterministic Mock_LLM.
"""

from __future__ import annotations

from tokenomics_lab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
