#!/usr/bin/env bash
# Launch from any working directory. Explicit CLI arguments override server settings.
set -euo pipefail
agent_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
if [[ -f "$agent_dir/env.local.sh" ]]; then
    source "$agent_dir/env.local.sh"
fi
if [[ "${1:-}" == sam3 ]]; then
    exec "${WETOP_ISAAC_PYTHON:-python3}" "$agent_dir/settings.py" "$@"
fi
exec "${WETOP_ISAAC_PYTHON:-python3}" "$agent_dir/../reproduce.py" "$@"
