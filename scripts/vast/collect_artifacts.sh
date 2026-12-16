#!/usr/bin/env bash
# Pack samples, metrics, reports, small model files and run progress into
# $DARIAN_ARTIFACTS/bundle-<ts>.tar.gz. Checkpoints (*.pt) are never included.
# Usage: collect_artifacts.sh   (DARIAN_BUNDLE_MAX_MB limits single files, default 50)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_dirs
max_mb="${DARIAN_BUNDLE_MAX_MB:-50}"
bundle="$DARIAN_ARTIFACTS/bundle-$(timestamp).tar.gz"
list="$(mktemp)"
trap 'rm -f "$list"' EXIT

(
  cd "$DARIAN_WORKSPACE"
  art="${DARIAN_ARTIFACTS#"$DARIAN_WORKSPACE"/}"
  runs="${DARIAN_RUNS#"$DARIAN_WORKSPACE"/}"
  logs="${DARIAN_LOGS#"$DARIAN_WORKSPACE"/}"
  {
    find "$art" -mindepth 2 \( -path '*/samples/*' -o -path '*/metrics/*' -o -path '*/reports/*' \
      -o -path '*/models/*' \) -type f -size -"${max_mb}"M ! -name '*.pt' 2>/dev/null
    find "$art" -maxdepth 1 -name 'benchmark-*.json' -type f 2>/dev/null
    find "$runs" \( -name metrics.jsonl -o -name progress.json -o -name done.json \
      -o -name pipeline.json \) -type f 2>/dev/null
    find "$logs" -maxdepth 1 \( -name '*.log' -o -name '*.csv' \) -type f 2>/dev/null
  } | sort >"$list"
)
[[ -s "$list" ]] || die "nothing to collect under $DARIAN_WORKSPACE"
tar -czf "$bundle" -C "$DARIAN_WORKSPACE" -T "$list"
log "$(wc -l <"$list") files -> $bundle ($(du -h "$bundle" | cut -f1))"
echo "$bundle"
