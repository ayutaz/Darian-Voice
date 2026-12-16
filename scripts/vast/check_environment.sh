#!/usr/bin/env bash
# Report whether this instance is ready for training. Exits 1 on blocking problems.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

problems=0
ok() { printf '  [ok]   %s\n' "$*"; }
bad() {
  printf '  [FAIL] %s\n' "$*"
  problems=$((problems + 1))
}
note() { printf '  [warn] %s\n' "$*"; }

print_system_info
echo "== paths =="
for var in DARIAN_WORKSPACE DARIAN_PROJECT DARIAN_DATASETS DARIAN_DATA DARIAN_RUNS DARIAN_ARTIFACTS \
  DARIAN_CACHE DARIAN_LOGS HF_HOME DARIAN_DEVICE; do
  printf '  %-17s %s\n' "$var" "${!var}"
done
if [[ -n "$VAST_HOURLY_COST_USD" ]]; then
  printf '  %-17s %s\n' VAST_HOURLY_COST_USD "$VAST_HOURLY_COST_USD"
else
  note "VAST_HOURLY_COST_USD is not set; cost estimates will be blank"
fi

echo "== checks =="
for tool in git rsync tmux ffmpeg curl unzip; do
  if command -v "$tool" >/dev/null 2>&1; then ok "$tool"; else bad "$tool missing (run setup.sh)"; fi
done

cores="$(nproc 2>/dev/null || echo 0)"
if ((cores >= 8)); then ok "$cores CPU cores"; else note "$cores CPU cores (8+ recommended for feature extraction)"; fi

if [[ -r /proc/meminfo ]]; then
  ram_gib=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
  if ((ram_gib >= 16)); then ok "${ram_gib} GiB RAM"; else note "${ram_gib} GiB RAM (16+ recommended)"; fi
fi

mkdir -p "$DARIAN_WORKSPACE" 2>/dev/null || true
disk="$(free_gib "$DARIAN_WORKSPACE")"
if ((disk >= 20)); then ok "${disk} GiB free on $DARIAN_WORKSPACE"; else bad "only ${disk} GiB free on $DARIAN_WORKSPACE (dataset needs ~10 GiB, 40 GiB+ disk recommended)"; fi

if [[ "$DARIAN_DEVICE" == cuda ]]; then
  if nvidia-smi -L >/dev/null 2>&1; then ok "nvidia-smi: $(nvidia-smi -L | head -n1)"; else bad "nvidia-smi failed"; fi
else
  note "DARIAN_DEVICE=cpu (no GPU will be used)"
fi

if [[ -f "$DARIAN_PROJECT/pyproject.toml" ]]; then ok "project at $DARIAN_PROJECT"; else bad "project missing at $DARIAN_PROJECT"; fi

if [[ -x "$DARIAN_PYTHON" ]]; then
  ok "venv python $("$DARIAN_PYTHON" -c 'import sys; print(sys.version.split()[0])')"
  if out="$(DARIAN_DEVICE="$DARIAN_DEVICE" "$DARIAN_PYTHON" - 2>&1 <<'PY'
import os
import torch
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
if os.environ["DARIAN_DEVICE"] == "cuda" and not torch.cuda.is_available():
    raise SystemExit(1)
PY
  )"; then ok "$out"; else bad "torch: $out"; fi
  for mod in numpy soundfile pyworld pyopenjtalk yaml darian darian_jp; do
    if (cd "$DARIAN_PROJECT" && "$DARIAN_PYTHON" -c "import $mod" >/dev/null 2>&1); then
      ok "import $mod"
    else
      bad "import $mod failed"
    fi
  done
else
  bad "venv missing at $DARIAN_VENV (run setup.sh)"
fi

if [[ -f "$DARIAN_DATA/manifest.jsonl" ]]; then
  ok "prepared dataset: $(wc -l <"$DARIAN_DATA/manifest.jsonl") utterances in $DARIAN_DATA"
else
  note "prepared dataset not found at $DARIAN_DATA (run prepare_dataset.sh)"
fi

if command -v tmux >/dev/null 2>&1; then
  sessions="$(tmux ls 2>/dev/null | grep '^darian-' || true)"
  if [[ -n "$sessions" ]]; then
    echo "  running sessions:"
    while IFS= read -r line; do echo "    $line"; done <<<"$sessions"
  fi
fi

if ((problems)); then
  echo "== $problems problem(s) found =="
  exit 1
fi
echo "== environment OK =="
