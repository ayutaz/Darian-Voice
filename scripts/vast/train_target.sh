#!/usr/bin/env bash
# Train any target known to config_for (e.g. clearx_gta) in tmux session darian-<target>.
# Usage: train_target.sh TARGET [STAGE]
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: train_target.sh TARGET [STAGE]"
launch_train "$1" "${2:-all}"
