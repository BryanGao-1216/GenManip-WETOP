#!/usr/bin/env python3
"""Run the WET-OP Astra interface from a checkout or a standalone suite."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    python = os.environ.get("WETOP_ISAAC_PYTHON")
    if python and os.path.abspath(python) != os.path.abspath(sys.executable):
        os.execv(python, [python, *sys.argv])
    tools = Path(__file__).resolve().parent / "tools"
    if tools.is_dir():
        sys.path.insert(0, str(tools))
    from benchmark import main

    raise SystemExit(main(astra_cli=True))
