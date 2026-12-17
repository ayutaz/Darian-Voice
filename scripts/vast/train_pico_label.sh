#!/usr/bin/env bash
# Train Pico-JP variant (configs/ja/pico_label.yaml) in tmux session darian-pico_label.
# Usage: train_pico_label.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train pico_label "${1:-all}"
