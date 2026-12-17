#!/usr/bin/env bash
# Wrapper: all downloads + backend setup + N probe live in benchmark.sh / engines.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/benchmark.sh" --hybrid-ngl-probe "$@"