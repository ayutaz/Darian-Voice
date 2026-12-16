#!/usr/bin/env bash
# Show (or follow) the newest training log on the instance.
# Usage: logs.sh [-f|-w] [-n LINES] [NAME]   e.g. logs.sh -f clear, logs.sh --list
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_vast logs.sh "$@"
