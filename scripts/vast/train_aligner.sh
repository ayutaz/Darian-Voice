#!/usr/bin/env bash
# Train only the aligner stage of configs/ja/clear.yaml in tmux session darian-aligner.
# The stage name defaults to "aligner"; override with DARIAN_ALIGNER_STAGE.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

launch_train aligner
