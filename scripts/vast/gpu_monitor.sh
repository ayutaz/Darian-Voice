#!/usr/bin/env bash
# Append GPU, memory and load samples to $DARIAN_LOGS/system.csv every
# $DARIAN_MONITOR_INTERVAL seconds (default 30).
# Usage: gpu_monitor.sh          run in the foreground
#        gpu_monitor.sh --start  run in tmux session darian-monitor (no-op if running)
#        gpu_monitor.sh --stop   stop that session
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

session=darian-monitor
case "${1:-}" in
  --start)
    if have_tmux_session "$session"; then
      log "gpu monitor already running ($session)"
      exit 0
    fi
    ensure_dirs
    tmux new-session -d -s "$session" "$(env_command "$DARIAN_SCRIPTS/gpu_monitor.sh")"
    log "gpu monitor started in tmux session $session -> $DARIAN_LOGS/system.csv"
    exit 0
    ;;
  --stop)
    if tmux kill-session -t "=$session" 2>/dev/null; then
      log "gpu monitor stopped"
    else
      log "gpu monitor not running"
    fi
    exit 0
    ;;
  "") ;;
  *) die "usage: gpu_monitor.sh [--start|--stop]" ;;
esac

ensure_dirs
csv="$DARIAN_LOGS/system.csv"
fields=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw
if [[ ! -s "$csv" ]]; then
  echo "time,gpu_index,gpu_name,gpu_util_pct,mem_util_pct,vram_used_mib,vram_total_mib,temp_c,power_w,ram_used_mib,ram_total_mib,load1,load5,load15" >"$csv"
fi
has_gpu=0
command -v nvidia-smi >/dev/null 2>&1 && has_gpu=1

while true; do
  now="$(date -Is)"
  read -r ram_total ram_used < <(awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2}
    END {printf "%d %d\n", t / 1024, (t - a) / 1024}' /proc/meminfo)
  read -r l1 l5 l15 _ </proc/loadavg
  tail_cols="$ram_used,$ram_total,$l1,$l5,$l15"
  if ((has_gpu)) && gpu="$(nvidia-smi --query-gpu="$fields" --format=csv,noheader,nounits 2>/dev/null)"; then
    while IFS= read -r row; do
      printf '%s,%s,%s\n' "$now" "${row//, /,}" "$tail_cols" >>"$csv"
    done <<<"$gpu"
  else
    printf '%s,,,,,,,,,%s\n' "$now" "$tail_cols" >>"$csv"
  fi
  sleep "$DARIAN_MONITOR_INTERVAL"
done
