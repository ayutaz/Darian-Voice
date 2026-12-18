#!/usr/bin/env bash
# Show pipeline progress for every config, GPU state and running tmux sessions.
# Usage: status.sh [--json] [CONFIG...]   (default: clear nano pico smoke when present)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

json=()
targets=()
for arg in "$@"; do
  if [[ "$arg" == --json ]]; then json=(--json); else targets+=("$arg"); fi
done
((${#targets[@]})) || targets=(clear clear_label clear_mecari nano nano_label pico pico_label clearx_gta clearx_reader clearx_both clear_irodori nano_irodori pico_irodori smoke)

require_venv
for t in "${targets[@]}"; do
  config="$(config_for "$t")"
  name="$(basename "$config" .yaml)"
  # Only report configs that have started (or were named explicitly).
  if [[ -d "$DARIAN_RUNS/$name" || $# -gt 0 ]] && [[ -f "$DARIAN_PROJECT/$config" ]]; then
    echo "== $name =="
    py -m darian_jp.status --config "$config" ${json[@]+"${json[@]}"} || warn "status failed for $config"
  fi
done

if ((${#json[@]} == 0)); then
  echo "== gpu =="
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv 2>/dev/null || echo "nvidia-smi not available"
  echo "== tmux =="
  tmux ls 2>/dev/null || echo "no tmux sessions"
  echo "== disk =="
  df -h "$DARIAN_WORKSPACE" | tail -n1
fi
