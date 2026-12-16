#!/usr/bin/env bash
# Download exported model files (artifacts/<name>/models/) from the instance.
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

pull artifacts artifacts --include='*/' --include='**/models/**' --exclude='*'
log "models in $DARIAN_LOCAL_RESULTS/artifacts/*/models/"
