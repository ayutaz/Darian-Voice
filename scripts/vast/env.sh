# shellcheck shell=bash
# Default environment for Darian-Voice-jp on a vast.ai instance.
# Source this file; every value can be overridden by exporting it first.

export DARIAN_WORKSPACE="${DARIAN_WORKSPACE:-/workspace}"
export DARIAN_PROJECT="${DARIAN_PROJECT:-$DARIAN_WORKSPACE/Darian-Voice-jp}"
export DARIAN_DATASETS="${DARIAN_DATASETS:-$DARIAN_WORKSPACE/datasets}"
export DARIAN_DATA="${DARIAN_DATA:-$DARIAN_DATASETS/jsut/work}"
export DARIAN_LABEL_DATA="${DARIAN_LABEL_DATA:-$DARIAN_DATASETS/jsut/work_label}"
export DARIAN_MECARI_DATA="${DARIAN_MECARI_DATA:-$DARIAN_DATASETS/jsut/work_mecari}"
export DARIAN_IRODORI_DATA="${DARIAN_IRODORI_DATA:-$DARIAN_DATASETS/irodori_a/work}"
export DARIAN_SMOKE_DATA="${DARIAN_SMOKE_DATA:-$DARIAN_DATASETS/jsut/smoke}"
export DARIAN_RUNS="${DARIAN_RUNS:-$DARIAN_WORKSPACE/runs}"
export DARIAN_ARTIFACTS="${DARIAN_ARTIFACTS:-$DARIAN_WORKSPACE/artifacts}"
export DARIAN_CACHE="${DARIAN_CACHE:-$DARIAN_WORKSPACE/cache}"
export DARIAN_LOGS="${DARIAN_LOGS:-$DARIAN_WORKSPACE/logs}"
export HF_HOME="${HF_HOME:-$DARIAN_CACHE/huggingface}"
export VAST_HOURLY_COST_USD="${VAST_HOURLY_COST_USD:-}"

# Tooling caches live on the workspace volume so they survive container restarts.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DARIAN_CACHE/uv}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$DARIAN_CACHE/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DARIAN_CACHE}"

# Virtual environment and interpreter used by every script.
export DARIAN_VENV="${DARIAN_VENV:-$DARIAN_PROJECT/.venv}"
export DARIAN_PYTHON="${DARIAN_PYTHON:-$DARIAN_VENV/bin/python}"

# Seconds between rows written by gpu_monitor.sh; 0 disables auto-start.
export DARIAN_MONITOR_INTERVAL="${DARIAN_MONITOR_INTERVAL:-30}"
export DARIAN_MONITOR="${DARIAN_MONITOR:-1}"

# Training device: cuda when a working GPU is visible, otherwise cpu.
if [[ -z "${DARIAN_DEVICE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    DARIAN_DEVICE=cuda
  else
    DARIAN_DEVICE=cpu
  fi
fi
export DARIAN_DEVICE

# Keep Python output unbuffered so tee'd logs update live.
export PYTHONUNBUFFERED=1
