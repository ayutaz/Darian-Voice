#!/usr/bin/env bash
# Train Clear-JP variant (configs/ja/clear_mecari.yaml) in tmux session darian-clear_mecari.
# Usage: train_clear.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train clear_mecari "${1:-all}"
