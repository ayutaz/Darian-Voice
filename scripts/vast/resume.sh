#!/usr/bin/env bash
# Re-run a stopped training target with --resume, in the same tmux session name.
# Usage: resume.sh <aligner|clear|nano|pico|all> [STAGE]
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: resume.sh <aligner|clear|nano|pico|all> [STAGE]"
case "$1" in
  all) exec "$DARIAN_SCRIPTS/train_all.sh" --resume ;;
  aligner) launch_train aligner "" --resume ;;
  clear | nano | pico) launch_train "$1" "${2:-all}" --resume ;;
  *) die "unknown target '$1'" ;;
esac
