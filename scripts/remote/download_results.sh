#!/usr/bin/env bash
# Download metrics, reports, run progress (progress.json, metrics.jsonl, done.json,
# pipeline.json), benchmark results and logs. Checkpoints are skipped unless
# --with-checkpoints is given (they can be large).
# Usage: download_results.sh [--with-checkpoints]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ckpt=()
case "${1:-}" in
  --with-checkpoints) ckpt=(--include='*.pt') ;;
  "") ;;
  *) die "usage: download_results.sh [--with-checkpoints]" ;;
esac

pull artifacts artifacts --include='*/' --include='**/metrics/**' --include='**/reports/**' \
  --include='benchmark-*.json' --exclude='*'
pull runs runs --include='*/' --include='*.json' --include='*.jsonl' ${ckpt[@]+"${ckpt[@]}"} --exclude='*'
pull logs logs --include='*.log' --include='*.csv' --exclude='*'
log "results in $DARIAN_LOCAL_RESULTS/{artifacts,runs,logs}/"
