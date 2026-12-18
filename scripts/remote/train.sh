#!/usr/bin/env bash
# Start training on the instance in a detached tmux session and return.
# Usage: train.sh <clear|clear_label|clear_mecari|nano|nano_label|pico|pico_label|all|aligner> [STAGE]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: train.sh <clear|clear_label|clear_mecari|nano|nano_label|pico|pico_label|all|aligner> [STAGE]"
target="$1"
shift
case "$target" in
  clear | clear_label | clear_mecari | nano | nano_label | pico | pico_label | all | aligner | clearx_* | *_irodori) ;;
  *) die "unknown target '$target' (use clear, clear_label, clear_mecari, nano, nano_label, pico, pico_label, all or aligner)" ;;
esac
require_remote_project
if [[ -f "$REPO_ROOT/scripts/vast/train_$target.sh" ]]; then
  run_vast_notty "train_$target.sh" "$@"
else
  run_vast_notty train_target.sh "$target" "$@"
fi
log "running in the background on the instance. Next:"
log "  scripts/remote/status.sh        progress, GPU, tmux sessions"
log "  scripts/remote/logs.sh -f $target  follow the log (Ctrl-C stops following only)"
log "  scripts/remote/attach.sh        attach to the tmux session (detach: Ctrl-b d)"
