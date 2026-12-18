# shellcheck shell=bash
# Shared helpers for scripts/vast/*.sh. Source after setting `set -euo pipefail`.

DARIAN_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/vast/env.sh
source "$DARIAN_SCRIPTS/env.sh"

log() { printf '[darian %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
warn() { printf '[darian %s] WARNING: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() {
  printf '[darian] ERROR: %s\n' "$*" >&2
  exit 1
}

timestamp() { date +%Y%m%d-%H%M%S; }

ensure_dirs() {
  mkdir -p "$DARIAN_DATASETS" "$DARIAN_RUNS" "$DARIAN_ARTIFACTS" "$DARIAN_CACHE" "$DARIAN_LOGS" "$HF_HOME"
}

# Run as root directly, otherwise through sudo when available.
as_root() {
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    die "need root privileges for: $*"
  fi
}

require_project() {
  [[ -f "$DARIAN_PROJECT/pyproject.toml" ]] ||
    die "project not found at $DARIAN_PROJECT (run scripts/remote/sync_code.sh from the Mac)"
}

require_venv() {
  require_project
  [[ -x "$DARIAN_PYTHON" ]] || die "virtual environment missing: run scripts/vast/setup.sh first"
}

# Run python from the project venv inside the project directory.
py() {
  (cd "$DARIAN_PROJECT" && "$DARIAN_PYTHON" "$@")
}

# Map a target name to its config file (relative to the project).
config_for() {
  case "$1" in
    aligner | clear) echo "configs/ja/clear.yaml" ;;
    clear_label | clear_mecari | nano_label | pico_label | clearx_* | *_irodori) echo "configs/ja/$1.yaml" ;;
    nano) echo "configs/ja/nano.yaml" ;;
    pico) echo "configs/ja/pico.yaml" ;;
    smoke) echo "configs/ja/smoke.yaml" ;;
    *.yaml) echo "$1" ;;
    *) die "unknown target '$1' (use aligner, clear, clear_label, clear_mecari, nano, nano_label, pico, pico_label or smoke)" ;;
  esac
}

# Name of the aligner stage inside configs/ja/clear.yaml.
DARIAN_ALIGNER_STAGE="${DARIAN_ALIGNER_STAGE:-aligner}"

# Variables passed explicitly into tmux sessions: an already running tmux server
# would otherwise hand new sessions its own (possibly stale) environment.
DARIAN_ENV_VARS=(
  DARIAN_WORKSPACE DARIAN_PROJECT DARIAN_DATASETS DARIAN_DATA DARIAN_RUNS DARIAN_ARTIFACTS
  DARIAN_CACHE DARIAN_LOGS HF_HOME VAST_HOURLY_COST_USD UV_CACHE_DIR UV_LINK_MODE PIP_CACHE_DIR
  XDG_CACHE_HOME DARIAN_VENV DARIAN_PYTHON DARIAN_MONITOR_INTERVAL DARIAN_MONITOR DARIAN_DEVICE
  DARIAN_ALIGNER_STAGE PYTHONUNBUFFERED PATH DARIAN_SMOKE_DATA DARIAN_LABEL_DATA DARIAN_MECARI_DATA DARIAN_IRODORI_DATA
)

# Print "env VAR=value ..." (shell-quoted) for DARIAN_ENV_VARS followed by CMD...
env_command() {
  local var out=env
  for var in "${DARIAN_ENV_VARS[@]}"; do
    out+=" $(printf '%q' "$var=${!var:-}")"
  done
  out+="$(printf ' %q' "$@")"
  printf '%s' "$out"
}

have_tmux_session() { tmux has-session -t "=$1" 2>/dev/null; }

refuse_if_running() {
  local session="$1"
  if have_tmux_session "$session"; then
    printf '[darian] tmux session "%s" is already running; not starting a second copy.\n' "$session" >&2
    printf '  attach on the instance:  tmux attach -t %s\n' "$session" >&2
    printf '  attach from the Mac:     scripts/remote/attach.sh %s\n' "$session" >&2
    printf '  detach again with Ctrl-b d\n' >&2
    exit 2
  fi
}

# Start a detached tmux session that runs CMD... with its output tee'd to a log.
# Usage: start_session SESSION CMD [ARG...]
start_session() {
  local session="$1"
  shift
  command -v tmux >/dev/null 2>&1 || die "tmux is not installed (run scripts/vast/setup.sh)"
  refuse_if_running "$session"
  ensure_dirs
  local name="${session#darian-}" ts logfile
  ts="$(timestamp)"
  logfile="$DARIAN_LOGS/$name-$ts.log"
  tmux new-session -d -s "$session" -c "$DARIAN_PROJECT" \
    "$(env_command "$DARIAN_SCRIPTS/_run_logged.sh" "$logfile" "$@")"
  ln -sfn "$(basename "$logfile")" "$DARIAN_LOGS/$name-latest.log"
  log "started tmux session $session"
  log "log: $logfile"
  printf '  follow:  tail -f %q\n  attach:  tmux attach -t %s  (detach with Ctrl-b d)\n' "$logfile" "$session" >&2
}

maybe_start_monitor() {
  if [[ "$DARIAN_MONITOR" != "0" ]] && ! have_tmux_session darian-monitor; then
    "$DARIAN_SCRIPTS/gpu_monitor.sh" --start || warn "could not start gpu monitor"
  fi
}

# Start training for a target in its own tmux session.
# Usage: launch_train TARGET [STAGE] [--resume]
launch_train() {
  local target="$1" stage="${2:-}" resume="${3:-}"
  require_venv
  local config session args
  config="$(config_for "$target")"
  if [[ "$target" == aligner ]]; then
    stage="$DARIAN_ALIGNER_STAGE"
    session="darian-aligner"
  elif [[ -n "$stage" && "$stage" != all ]]; then
    session="darian-$target-$stage"
  else
    stage=all
    session="darian-$target"
  fi
  [[ -f "$DARIAN_PROJECT/$config" ]] || die "config not found: $DARIAN_PROJECT/$config"
  args=(-m darian_jp.train --config "$config" --stage "$stage" --device "$DARIAN_DEVICE")
  [[ "$resume" == --resume ]] && args+=(--resume)
  maybe_start_monitor
  start_session "$session" "$DARIAN_PYTHON" "${args[@]}"
}

# Print OS, GPU, CPU, memory and disk information.
print_system_info() {
  echo "== system =="
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    (. /etc/os-release && echo "os: ${PRETTY_NAME:-unknown}")
  fi
  echo "kernel: $(uname -r)"
  echo "cpu cores: $(nproc 2>/dev/null || echo '?')"
  if [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2}
      END {printf "ram: %.1f GiB total, %.1f GiB available\n", t / 1048576, a / 1048576}' /proc/meminfo
  fi
  mkdir -p "$DARIAN_WORKSPACE" 2>/dev/null || true
  echo "disk ($DARIAN_WORKSPACE): $(df -h "$DARIAN_WORKSPACE" 2>/dev/null | awk 'NR==2 {print $4 " free of " $2}')"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)"
    echo "driver cuda: $(driver_cuda_version || echo unknown)"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null |
      sed 's/^/gpu: /'
  else
    echo "gpu: nvidia-smi not found (CPU only)"
  fi
}

# CUDA version supported by the driver, e.g. 12.6 (empty if unknown).
driver_cuda_version() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1
}

free_gib() { df -Pk "$1" | awk 'NR==2 {printf "%d", $4 / 1048576}'; }
