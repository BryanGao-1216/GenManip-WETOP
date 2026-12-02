"""Locate the same Agent package in a checkout and in a generated standalone suite."""

import sys
from pathlib import Path


def agent_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "Agent" / "worker.py").is_file():
            return (parent / "Agent").resolve()
    raise FileNotFoundError("Missing Agent/worker.py. Include the Agent directory with the WET-OP suite.")


def load_settings():
    root = agent_root().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from Agent import settings

    return settings
