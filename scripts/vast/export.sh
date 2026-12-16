#!/usr/bin/env bash
# Export quantized model files to $DARIAN_ARTIFACTS/<name>/models/.
# Usage: export.sh <clear|nano|pico|smoke|CONFIG.yaml> [BITS=5]
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: export.sh <clear|nano|pico|smoke> [BITS]"
require_venv
ensure_dirs
config="$(config_for "$1")"
bits="${2:-5}"
name="$(basename "$config" .yaml)"
logfile="$DARIAN_LOGS/export-$name-$(timestamp).log"
"$DARIAN_SCRIPTS/_run_logged.sh" "$logfile" \
  "$DARIAN_PYTHON" -m darian_jp.export --config "$config" --bits "$bits"
ls -l "$DARIAN_ARTIFACTS/$name/models/" 2>/dev/null || warn "no models directory written"
