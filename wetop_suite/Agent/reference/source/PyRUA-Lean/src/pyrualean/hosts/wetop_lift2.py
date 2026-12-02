"""Dispatch WET-OP to its platform SDK interpreter, also when the CLI runs in a lean environment."""
from pathlib import Path
import os
import subprocess


def dispatch(command, argv):
    configured = os.environ.get("WETOP_PYRUA_LAUNCHER")
    launcher = Path(configured) if configured else (
        Path(__file__).resolve().parents[3] / "integrations/wetop/run-pyrua.sh"
    )
    if not launcher.is_file():
        raise FileNotFoundError("Set WETOP_PYRUA_LAUNCHER to the installed WET-OP run-pyrua.sh")
    return subprocess.call(["/bin/bash", str(launcher), "_host", command, *argv])
