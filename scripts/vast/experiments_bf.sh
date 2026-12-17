#!/usr/bin/env bash
# Experiments B (quantization) and F (bands) on the main-line voices, in tmux session darian-exp_bf.
# Usage: experiments_bf.sh [clear_label nano_label pico_label]
# Inputs: the 20 Experiment A test clips of the first run (runs/<first>/reconstruct) and the
# reference symbols of those clips (no G2P). Writes $DARIAN_ARTIFACTS/exp_bf/. Nothing is uploaded.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_venv
(($#)) || set -- clear_label nano_label pico_label
start_session darian-exp_bf "$DARIAN_SCRIPTS/_experiments_bf.sh" "$@"
