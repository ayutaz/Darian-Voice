#!/usr/bin/env bash
# Run scripts/vast/setup.sh on the instance (packages, uv, venv, CUDA test).
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_remote_project
run_vast setup.sh "$@"
