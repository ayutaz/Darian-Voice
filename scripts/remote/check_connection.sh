#!/usr/bin/env bash
# Verify SSH access to the instance and print a short summary of it.
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "connecting to $TARGET:$VAST_PORT"
start=$(date +%s)
# The single-quoted part is meant to expand on the instance.
# shellcheck disable=SC2016
remote_sh "$(printf 'ws=%q; proj=%q;' "$VAST_WORKSPACE" "$VAST_PROJECT_DIR")"'
echo "host: $(hostname)"
echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
echo "cpu cores: $(nproc)"
free -g 2>/dev/null | awk "/^Mem:/ {print \"ram: \" \$2 \" GiB\"}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed "s/^/gpu: /"
else
  echo "gpu: none (nvidia-smi missing)"
fi
mkdir -p "$ws" && df -h "$ws" | awk "NR==2 {print \"disk free: \" \$4 \" of \" \$2}"
if [ -f "$proj/pyproject.toml" ]; then echo "project: present at $proj"; else echo "project: not synced yet"; fi
if [ -x "$proj/.venv/bin/python" ]; then echo "venv: present"; else echo "venv: not created yet"; fi
command -v tmux >/dev/null 2>&1 && tmux ls 2>/dev/null | sed "s/^/tmux: /" || true
'
log "connection OK ($(($(date +%s) - start)) s)"
