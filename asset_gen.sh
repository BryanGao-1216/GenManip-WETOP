#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-"$root/wetop_suite"}
if (( $# > 0 )); then shift; fi
exec python "$root/GenManip-WETOP/standalone_tools/wetop_suite/build.py" \
    --validation "$root/WETOP-Bench-Validation" --output "$out" "$@"
