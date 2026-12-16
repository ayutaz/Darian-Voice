#!/usr/bin/env bash
# Run a command, tee its output to a log file and record the exit code.
# Used inside tmux sessions by common.sh:start_session.
# Usage: _run_logged.sh LOGFILE CMD [ARG...]
set -euo pipefail

logfile="$1"
shift
mkdir -p "$(dirname "$logfile")"
{
  printf '[darian] started %s on %s\n' "$(date -Is)" "$(hostname)"
  printf '[darian] command:'
  printf ' %q' "$@"
  printf '\n'
} | tee -a "$logfile"

status=0
"$@" 2>&1 | tee -a "$logfile" || status=$?
printf '[darian] finished %s\n[darian] exit=%d\n' "$(date -Is)" "$status" | tee -a "$logfile"
exit "$status"
