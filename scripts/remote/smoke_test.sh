#!/usr/bin/env bash
# Run the smoke test (every stage for a few steps) on the instance in the foreground.
# Usage: smoke_test.sh [--cpu]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_remote_project
run_vast smoke_test.sh "$@"
