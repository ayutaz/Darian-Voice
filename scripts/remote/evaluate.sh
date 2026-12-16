#!/usr/bin/env bash
# Run evaluation on the instance (samples, metrics, reports under artifacts/<name>/).
# Usage: evaluate.sh <clear|nano|pico|smoke> [--asr ...]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: evaluate.sh <clear|nano|pico|smoke>"
run_vast evaluate.sh "$@"
