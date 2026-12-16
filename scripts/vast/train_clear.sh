#!/usr/bin/env bash
# Train Clear (configs/ja/clear.yaml) in tmux session darian-clear (or darian-clear-STAGE).
# Usage: train_clear.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train clear "${1:-all}"
