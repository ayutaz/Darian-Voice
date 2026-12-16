#!/usr/bin/env bash
# Attach to a tmux session on the instance. Detach again with Ctrl-b d.
# Usage: attach.sh [SESSION]   (default: the only darian-* training session)
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

session="${1:-}"
if [[ -z "$session" ]]; then
  sessions="$(remote_sh "tmux ls -F '#S' 2>/dev/null | grep '^darian-' | grep -v '^darian-monitor\$'" || true)"
  count="$(printf '%s' "$sessions" | grep -c . || true)"
  if [[ "$count" -eq 1 ]]; then
    session="$sessions"
  elif [[ "$count" -eq 0 ]]; then
    die "no darian training session is running (start one with scripts/remote/train.sh)"
  else
    printf '%s\n' "$sessions" >&2
    die "several sessions are running; pass one of the names above"
  fi
fi
[[ "$session" == darian-* ]] || session="darian-$session"
log "attaching to $session (detach with Ctrl-b d)"
remote_sh_tty "tmux attach -t $(printf '%q' "$session")"
