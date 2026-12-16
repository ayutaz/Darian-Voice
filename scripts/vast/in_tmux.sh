#!/usr/bin/env bash
# Run any command in a detached, logged tmux session.
# Usage: in_tmux.sh SESSION CMD [ARG...]   (SESSION should start with darian-)
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -ge 2 ]] || die "usage: in_tmux.sh SESSION CMD [ARG...]"
session="$1"
shift
[[ "$session" == darian-* ]] || session="darian-$session"
require_project
start_session "$session" "$@"
