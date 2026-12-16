#!/usr/bin/env bash
# Resume a stopped training target on the instance (same stage, --resume).
# Usage: resume.sh <aligner|clear|nano|pico|all> [STAGE]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: resume.sh <aligner|clear|nano|pico|all> [STAGE]"
run_vast_notty resume.sh "$@"
