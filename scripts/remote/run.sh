#!/usr/bin/env bash
# Run any scripts/vast/ script on the instance, e.g.
#   run.sh export.sh nano 5
#   run.sh benchmark.sh
#   run.sh collect_artifacts.sh
#   run.sh gpu_monitor.sh --stop
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 1 ]] || die "usage: run.sh SCRIPT.sh [ARG...]"
script="${1##*/}"
shift
[[ -f "$REPO_ROOT/scripts/vast/$script" ]] || die "no such script: scripts/vast/$script"
run_vast "$script" "$@"
