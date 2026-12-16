#!/usr/bin/env bash
# Prepare a vast.ai instance: system packages, uv, the project venv and a CUDA test.
# Safe to run repeatedly; finished steps are skipped.
#
# Environment:
#   DARIAN_TORCH_INDEX=cu124|cu126|cu128|cpu  force a PyTorch wheel index
#   DARIAN_RECREATE_VENV=1                    delete and rebuild $DARIAN_VENV
#   DARIAN_SKIP_APT=1                         do not touch system packages
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_project
ensure_dirs
print_system_info

# --- system packages ---------------------------------------------------------
APT_PACKAGES=(git rsync tmux ffmpeg libsndfile1 build-essential curl unzip ca-certificates)
if [[ "${DARIAN_SKIP_APT:-0}" != 1 ]] && command -v apt-get >/dev/null 2>&1; then
  missing=()
  for pkg in "${APT_PACKAGES[@]}"; do
    dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q "install ok installed" || missing+=("$pkg")
  done
  if ((${#missing[@]})); then
    log "installing apt packages: ${missing[*]}"
    as_root env DEBIAN_FRONTEND=noninteractive apt-get update -qq
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${missing[@]}"
  else
    log "apt packages already installed"
  fi
fi

# --- uv ----------------------------------------------------------------------
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
log "uv: $(uv --version)"

# --- choose torch source -----------------------------------------------------
# A torch already present in the image (e.g. pytorch/pytorch) is reused through
# --system-site-packages when it sees the GPU and is recent enough.
system_python=""
system_torch=""
for candidate in python3 /opt/conda/bin/python /usr/bin/python3; do
  command -v "$candidate" >/dev/null 2>&1 || continue
  info="$("$candidate" - <<'PY' 2>/dev/null || true
import sys
try:
    import torch
except Exception:
    sys.exit(0)
ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
py = sys.version_info[:2]
ok = torch.cuda.is_available() and ver >= (2, 4) and py >= (3, 10)
print(f"{ok} {torch.__version__} cuda={torch.version.cuda} python={py[0]}.{py[1]}")
PY
)"
  if [[ "$info" == True* ]]; then
    system_python="$(command -v "$candidate")"
    system_torch="${info#True }"
    break
  elif [[ -n "$info" ]]; then
    log "found torch in $candidate but not usable: ${info#False }"
  fi
done

torch_index="${DARIAN_TORCH_INDEX:-}"
if [[ -z "$torch_index" && -z "$system_python" ]]; then
  cuda="$(driver_cuda_version || true)"
  if [[ -z "$cuda" ]]; then
    warn "no NVIDIA driver detected: installing the CPU build of torch"
    torch_index=cpu
  else
    major="${cuda%%.*}"
    minor="${cuda#*.}"
    num=$((major * 100 + minor))
    if ((num >= 1208)); then
      torch_index=cu128
    elif ((num >= 1206)); then
      torch_index=cu126
    elif ((num >= 1204)); then
      torch_index=cu124
    else
      die "driver supports CUDA $cuda; need >= 12.4. Pick another instance or set DARIAN_TORCH_INDEX."
    fi
    log "driver supports CUDA $cuda -> torch wheels from $torch_index"
  fi
fi

# --- virtual environment -----------------------------------------------------
if [[ "${DARIAN_RECREATE_VENV:-0}" == 1 && -d "$DARIAN_VENV" ]]; then
  log "removing $DARIAN_VENV (DARIAN_RECREATE_VENV=1)"
  rm -rf "$DARIAN_VENV"
fi
if [[ -x "$DARIAN_PYTHON" ]] && "$DARIAN_PYTHON" -c 'import sys' >/dev/null 2>&1; then
  log "reusing existing venv $DARIAN_VENV"
elif [[ -n "$system_python" && -z "$torch_index" ]]; then
  log "reusing system torch ($system_torch) from $system_python"
  uv venv --python "$system_python" --system-site-packages "$DARIAN_VENV"
else
  uv venv --python 3.12 "$DARIAN_VENV"
fi

has_cuda_torch() {
  "$DARIAN_PYTHON" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1
}
has_torch() { "$DARIAN_PYTHON" -c 'import torch' >/dev/null 2>&1; }

if [[ -n "$torch_index" ]]; then
  if { [[ "$torch_index" == cpu ]] && has_torch; } || { [[ "$torch_index" != cpu ]] && has_cuda_torch; }; then
    log "torch already installed in venv"
  else
    log "installing torch from https://download.pytorch.org/whl/$torch_index"
    uv pip install --python "$DARIAN_PYTHON" torch --index-url "https://download.pytorch.org/whl/$torch_index"
  fi
fi

# Pin the torch that is now importable so the project install does not replace it.
constraints="$DARIAN_CACHE/torch-constraint.txt"
if has_torch; then
  "$DARIAN_PYTHON" -c 'import torch; print("torch==" + torch.__version__)' >"$constraints"
else
  : >"$constraints"
fi

# uv does not count packages inherited through --system-site-packages as
# installed, so with the image's torch (e.g. 2.7.1+cu128, absent from PyPI) the
# constraint cannot be resolved. Drop torch from resolution with an override
# whose marker never matches; the inherited torch stays importable.
overrides="$DARIAN_CACHE/torch-override.txt"
: >"$overrides"
if [[ -n "$system_python" && -z "$torch_index" ]] && has_torch &&
  ! "$DARIAN_PYTHON" -c 'import torch, sys; sys.exit(0 if sys.prefix in torch.__file__ else 1)' >/dev/null 2>&1; then
  log "keeping the image's torch; excluding torch from dependency resolution"
  printf 'torch ; sys_platform == "never"\n' >"$overrides"
  : >"$constraints"
fi

log "installing project (editable) with extras train,listen,ja,eval,dev"
(cd "$DARIAN_PROJECT" && uv pip install --python "$DARIAN_PYTHON" -c "$constraints" --override "$overrides" \
  -e ".[train,listen,ja,eval,dev]")

# --- CUDA test ---------------------------------------------------------------
log "running torch test on $DARIAN_DEVICE"
DARIAN_DEVICE="$DARIAN_DEVICE" "$DARIAN_PYTHON" - <<'PY'
import os
import time

import torch

device = os.environ["DARIAN_DEVICE"]
print(f"torch {torch.__version__} (cuda {torch.version.cuda}) from {torch.__file__}")
if device == "cuda":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    p = torch.cuda.get_device_properties(0)
    print(f"gpu: {p.name}, {p.total_memory / 2**30:.1f} GiB, capability {p.major}.{p.minor}")
a = torch.randn(2048, 2048, device=device)
b = torch.randn(2048, 2048, device=device)
x = torch.randn(64, 24000, device=device)
for _ in range(2):
    (a @ b).sum().item()
    torch.fft.rfft(x, dim=-1).abs().sum().item()
start = time.perf_counter()
for _ in range(10):
    c = a @ b
    s = torch.fft.rfft(x, dim=-1)
if device == "cuda":
    torch.cuda.synchronize()
elapsed = time.perf_counter() - start
assert torch.isfinite(c).all() and torch.isfinite(s.abs()).all()
print(f"matmul 2048^2 + rfft 64x24000, 10 iterations: {elapsed * 1000:.1f} ms")
print("torch test OK")
PY

"$DARIAN_SCRIPTS/check_environment.sh" || warn "check_environment.sh reported problems (see above)"
log "setup finished"
