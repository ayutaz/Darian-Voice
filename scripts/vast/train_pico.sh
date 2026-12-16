#!/usr/bin/env bash
# Train Pico (configs/ja/pico.yaml) in tmux session darian-pico (or darian-pico-STAGE).
# Usage: train_pico.sh [STAGE]   (default: all stages; finished stages are skipped by the pipeline)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train pico "${1:-all}"
