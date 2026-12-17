#!/usr/bin/env bash
# Resume exllamav3 gap-fill: lfm2.5-2.6b then Ling (substring --only filters).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="${1:?artifact base dir}"
export EXLLAMAV3_GIT=0
export PATH="${HOME}/Data/smolbenchmark/venv/bin:${HOME}/micromamba/envs/tools/bin:${PATH}"

cd "$SCRIPT_DIR"
for _only in lfm2.5-2.6b ling; do
  bash benchmark.sh --backend exllamav3 --suite gpu --skip-build --resume "$ART" --only "$_only"
done
python3 "$SCRIPT_DIR/generate_report.py" "$ART"