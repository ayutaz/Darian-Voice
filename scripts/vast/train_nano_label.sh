#!/usr/bin/env bash
# Train Nano-JP variant (configs/ja/nano_label.yaml) in tmux session darian-nano_label.
# Usage: train_nano_label.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train nano_label "${1:-all}"
