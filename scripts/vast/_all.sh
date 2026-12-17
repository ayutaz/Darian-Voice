#!/usr/bin/env bash
# Sequential clear_label -> nano_label -> pico_label pipeline; run by train_all.sh inside tmux.
# Usage: _all.sh [--resume]
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

extra=()
[[ "${1:-}" == --resume ]] && extra=(--resume)
for target in clear_label nano_label pico_label; do
  config="$(config_for "$target")"
  log "=== $target ($config) ==="
  py -m darian_jp.train --config "$config" --stage all --device "$DARIAN_DEVICE" ${extra[@]+"${extra[@]}"}
done
log "=== all models finished ==="
