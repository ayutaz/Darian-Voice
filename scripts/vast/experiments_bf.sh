#!/usr/bin/env bash
# Experiments B (quantization) and F (bands) on the main-line voices, in tmux session darian-exp_bf.
# Usage: experiments_bf.sh [--out NAME] [--no-quant] [RUN...]   (default runs: clear_label nano_label pico_label)
# The first RUN provides the test clips (its reconstruct stage).
# Inputs: the 20 Experiment A test clips of the first run (runs/<first>/reconstruct) and the
# reference symbols of those clips (no G2P). Writes $DARIAN_ARTIFACTS/exp_bf/. Nothing is uploaded.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_venv
runs=0
skip=0
for a in "$@"; do
  if ((skip)); then skip=0; elif [[ "$a" == --out ]]; then skip=1; elif [[ "$a" != --* ]]; then runs=1; fi
done
((runs)) || set -- "$@" clear_label nano_label pico_label
start_session darian-exp_bf "$DARIAN_SCRIPTS/_experiments_bf.sh" "$@"
