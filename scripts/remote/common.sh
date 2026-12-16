# shellcheck shell=bash
# Shared helpers for scripts/remote/*.sh (run on the Mac; compatible with bash 3.2).
# Reads connection settings from .env at the repository root. Values already set
# in the environment win over .env.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

log() { printf '[remote] %s\n' "$*" >&2; }
die() {
  printf '[remote] ERROR: %s\n' "$*" >&2
  exit 1
}

# Parse KEY=VALUE lines without executing the file.
load_env_file() {
  local file="$1" line key val
  [[ -f "$file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
    line="${line#export }"
    key="${line%%=*}"
    val="${line#*=}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    # Strip one level of matching quotes.
    if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    if [[ -z "${!key+x}" ]]; then
      export "$key=$val"
    fi
  done <"$file"
}

load_env_file "${DARIAN_ENV_FILE:-$REPO_ROOT/.env}"

VAST_PORT="${VAST_PORT:-22}"
VAST_USER="${VAST_USER:-root}"
VAST_WORKSPACE="${VAST_WORKSPACE:-/workspace}"
VAST_PROJECT_DIR="${VAST_PROJECT_DIR:-$VAST_WORKSPACE/Darian-Voice-jp}"
VAST_HOURLY_COST_USD="${VAST_HOURLY_COST_USD:-}"
DARIAN_LOCAL_RESULTS="${DARIAN_LOCAL_RESULTS:-$REPO_ROOT/artifacts/vast}"

[[ -n "${VAST_HOST:-}" ]] || die "VAST_HOST is not set (copy .env.example to .env and fill it in)"
# Expand a literal leading ~/ from .env.
# shellcheck disable=SC2088
case "${VAST_SSH_KEY:-}" in
  "~/"*) VAST_SSH_KEY="$HOME/${VAST_SSH_KEY#"~/"}" ;;
esac

TARGET="$VAST_USER@$VAST_HOST"
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh" 2>/dev/null || true

# ssh options shared by ssh and rsync. ControlMaster reuses one TCP connection.
SSH_OPTS=(
  -p "$VAST_PORT"
  -o StrictHostKeyChecking=accept-new
  -o ControlMaster=auto
  -o "ControlPath=$HOME/.ssh/cm-darian-%C"
  -o ControlPersist=10m
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=6
  -o ConnectTimeout=20
)
if [[ -n "${VAST_SSH_KEY:-}" ]]; then
  [[ -f "$VAST_SSH_KEY" ]] || die "VAST_SSH_KEY file not found: $VAST_SSH_KEY"
  SSH_OPTS+=(-i "$VAST_SSH_KEY" -o IdentitiesOnly=yes)
fi

# Prefer a modern rsync (Homebrew) over macOS openrsync when available.
if [[ -z "${RSYNC:-}" ]]; then
  for candidate in /opt/homebrew/bin/rsync /usr/local/bin/rsync rsync; do
    if command -v "$candidate" >/dev/null 2>&1; then
      RSYNC="$candidate"
      break
    fi
  done
fi
RSYNC_SSH="$(printf '%q ' ssh "${SSH_OPTS[@]}")"

# Environment forwarded to scripts/vast/*.sh on the instance.
remote_prefix() {
  local prefix var
  printf -v prefix 'export DARIAN_WORKSPACE=%q DARIAN_PROJECT=%q VAST_HOURLY_COST_USD=%q;' \
    "$VAST_WORKSPACE" "$VAST_PROJECT_DIR" "$VAST_HOURLY_COST_USD"
  for var in DARIAN_DEVICE DARIAN_MONITOR DARIAN_MONITOR_INTERVAL DARIAN_ALIGNER_STAGE \
    DARIAN_TORCH_INDEX DARIAN_RECREATE_VENV; do
    if [[ -n "${!var:-}" ]]; then
      prefix+=" export $var=$(printf '%q' "${!var}");"
    fi
  done
  printf '%s cd %q &&' "$prefix" "$VAST_PROJECT_DIR"
}

# Run a raw shell command on the instance (callers quote with printf %q).
# shellcheck disable=SC2029
remote_sh() { ssh "${SSH_OPTS[@]}" "$TARGET" "$@"; }
remote_sh_tty() { ssh -t "${SSH_OPTS[@]}" "$TARGET" "$@"; }

# Build "cd project && bash scripts/vast/NAME args" with safe quoting.
vast_cmd() {
  local script="$1" args=""
  shift
  if (($#)); then
    args="$(printf ' %q' "$@")"
  fi
  printf '%s bash scripts/vast/%s%s' "$(remote_prefix)" "$script" "$args"
}

require_remote_project() {
  remote_sh "test -f $(printf '%q' "$VAST_PROJECT_DIR/pyproject.toml")" ||
    die "project not found on the instance; run scripts/remote/sync_code.sh first"
}

# Run scripts/vast/NAME on the instance (with a TTY so Ctrl-C reaches it).
run_vast() { remote_sh_tty "$(vast_cmd "$@")"; }
run_vast_notty() { remote_sh "$(vast_cmd "$@")"; }

# rsync from the instance into the local results directory.
# Usage: pull REMOTE_SUBDIR LOCAL_SUBDIR [RSYNC_FILTER...]
pull() {
  local src="$1" dest="$2"
  shift 2
  mkdir -p "$DARIAN_LOCAL_RESULTS/$dest"
  "$RSYNC" -az -m -e "$RSYNC_SSH" "$@" \
    "$TARGET:$VAST_WORKSPACE/$src/" "$DARIAN_LOCAL_RESULTS/$dest/"
}
