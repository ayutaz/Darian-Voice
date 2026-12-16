#!/usr/bin/env bash
# Run every pipeline stage for a few steps on a small subset (configs/ja/smoke.yaml).
# Runs in the foreground (a few minutes); output is tee'd to $DARIAN_LOGS/smoke-<ts>.log.
# Usage: smoke_test.sh [--cpu]
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

device="$DARIAN_DEVICE"
case "${1:-}" in
  --cpu) device=cpu ;;
  "") ;;
  *) die "usage: smoke_test.sh [--cpu]" ;;
esac

require_venv
ensure_dirs
config="$(config_for smoke)"
[[ -f "$DARIAN_PROJECT/$config" ]] || die "missing $DARIAN_PROJECT/$config"
logfile="$DARIAN_LOGS/smoke-$(timestamp).log"
ln -sfn "$(basename "$logfile")" "$DARIAN_LOGS/smoke-latest.log"
log "smoke test on $device, log: $logfile"

start=$(date +%s)
"$DARIAN_SCRIPTS/_run_logged.sh" "$logfile" \
  "$DARIAN_PYTHON" -m darian_jp.train --config "$config" --stage all --device "$device"
py -m darian_jp.status --config "$config" | tee -a "$logfile"
log "smoke test passed in $(($(date +%s) - start)) s"

# Compare seconds per step on GPU and CPU with the real batch sizes. Skip with DARIAN_SKIP_SPEED=1.
if [[ "${DARIAN_SKIP_SPEED:-0}" != 1 ]]; then
  speed="$DARIAN_ARTIFACTS/speed-$(timestamp).json"
  mkdir -p "$DARIAN_ARTIFACTS"
  devices=(cpu)
  [[ "$device" != cpu ]] && devices=("$device" cpu)
  log "measuring seconds per step on ${devices[*]} -> $speed"
  py -m darian_jp.speed --data "$DARIAN_SMOKE_DATA" --devices "${devices[@]}" --out "$speed" | tee -a "$logfile" \
    || warn "speed comparison failed (the smoke test itself passed)"
fi
