#!/usr/bin/env bash
# Train Clear-JP variant (configs/ja/clear_label.yaml) in tmux session darian-clear_label.
# Usage: train_clear.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train clear_label "${1:-all}"
