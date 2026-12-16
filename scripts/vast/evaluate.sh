#!/usr/bin/env bash
# Write samples, metrics and reports to $DARIAN_ARTIFACTS/<name>/ (foreground, logged).
# Usage: evaluate.sh <clear|nano|pico|smoke|CONFIG.yaml> [darian_jp.evaluate options, e.g. --asr]
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: evaluate.sh <clear|nano|pico|smoke>"
require_venv
ensure_dirs
config="$(config_for "$1")"
shift
name="$(basename "$config" .yaml)"
logfile="$DARIAN_LOGS/evaluate-$name-$(timestamp).log"
"$DARIAN_SCRIPTS/_run_logged.sh" "$logfile" "$DARIAN_PYTHON" -m darian_jp.evaluate --config "$config" "$@"
log "results in $DARIAN_ARTIFACTS/$name/"
