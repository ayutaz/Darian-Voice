#!/usr/bin/env bash
# Train Nano (configs/ja/nano.yaml) in tmux session darian-nano (or darian-nano-STAGE).
# Usage: train_nano.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train nano "${1:-all}"
