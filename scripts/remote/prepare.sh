#!/usr/bin/env bash
# Download and prepare JSUT on the instance inside tmux session darian-prepare,
# then follow the log until it finishes. Ctrl-C only stops following; the job
# keeps running (check again with scripts/remote/logs.sh -f prepare).
# Usage: prepare.sh [--limit N]
set -euo pipefail
# shellcheck source=scripts/remote/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_remote_project
start="$(vast_cmd in_tmux.sh darian-prepare bash scripts/vast/prepare_dataset.sh "$@")"
follow="$(vast_cmd logs.sh -w prepare)"
# Exit code 2 means the session is already running: just follow it.
remote_sh_tty "{ { $start; } || [ \$? -eq 2 ]; } && sleep 2 && { $follow; }"
