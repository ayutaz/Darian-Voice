#!/usr/bin/env bash
# Download generated samples (samples/**/*.wav) and comparison HTML pages from
# the instance's artifacts/ into artifacts/vast/artifacts/ locally.
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

pull artifacts artifacts \
  --include='*/' --include='**/samples/**.wav' --include='*.html' --exclude='*'
log "samples in $DARIAN_LOCAL_RESULTS/artifacts/"
