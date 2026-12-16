#!/usr/bin/env bash
# Show training progress, GPU usage and tmux sessions on the instance.
# Usage: status.sh [--json] [clear|nano|pico|smoke ...]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_vast_notty status.sh "$@"
