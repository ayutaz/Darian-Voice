#!/usr/bin/env bash
# Train the main line (jsut-label symbols, Mecari at inference): clear_label, then
# nano_label, then pico_label, in one tmux session (darian-all).
# Nano and Pico distill from Clear, so they run after it.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_venv
for target in clear_label nano_label pico_label; do
  [[ -f "$DARIAN_PROJECT/$(config_for "$target")" ]] || die "missing $(config_for "$target")"
done
maybe_start_monitor
start_session darian-all "$DARIAN_SCRIPTS/_all.sh" ${1:+"$1"}
