#!/usr/bin/env bash
# Train Clear, then Nano, then Pico in one tmux session (darian-all).
# Nano and Pico distill from Clear, so they run after it.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_venv
for target in clear nano pico; do
  [[ -f "$DARIAN_PROJECT/$(config_for "$target")" ]] || die "missing $(config_for "$target")"
done
maybe_start_monitor
start_session darian-all "$DARIAN_SCRIPTS/_all.sh" ${1:+"$1"}
