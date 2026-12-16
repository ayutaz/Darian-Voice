#!/usr/bin/env bash
# Copy the repository code to $VAST_PROJECT_DIR on the instance with rsync.
# Deliberately no --delete: nothing on the instance (runs, artifacts, datasets,
# venv, or files removed locally) is ever deleted by a sync. Remove stale files
# on the instance by hand if needed.
# Usage: sync_code.sh [-n]   (-n: dry run)
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

extra=()
[[ "${1:-}" == -n ]] && extra=(-n -v)

# Leading slashes anchor top-level folders, so package folders such as darian_jp/data are kept.
EXCLUDES=(
  .git .venv __pycache__ '.env*' '*.pem' 'id_*' .ssh /artifacts /runs /checkpoints /datasets /cache
  /logs /data /work /corpus /audio /run '*.wav' '*.flac' '*.pt' '*.npy' .DS_Store /build /dist '*.egg-info' .ruff_cache
  .pytest_cache .claude node_modules
)
filters=()
for pattern in "${EXCLUDES[@]}"; do
  filters+=("--exclude=$pattern")
done

# rsync must exist on the instance before setup.sh has run (fresh images may lack it).
remote_sh "mkdir -p $(printf '%q' "$VAST_PROJECT_DIR") && { command -v rsync >/dev/null 2>&1 ||
  { echo '[remote] installing rsync on the instance' >&2;
    export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq rsync >/dev/null; }; }"
log "syncing $REPO_ROOT/ -> $TARGET:$VAST_PROJECT_DIR/ (no --delete)"
"$RSYNC" -az -e "$RSYNC_SSH" "${filters[@]}" ${extra[@]+"${extra[@]}"} \
  "$REPO_ROOT/" "$TARGET:$VAST_PROJECT_DIR/"
log "sync finished ($(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'no git')$(
  git -C "$REPO_ROOT" diff --quiet 2>/dev/null || echo ', with uncommitted changes'))"
