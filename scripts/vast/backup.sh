#!/usr/bin/env bash
# Optional off-instance backup. Does nothing unless DARIAN_BACKUP is set explicitly.
#   DARIAN_BACKUP=none  explicit no-op
#   DARIAN_BACKUP=hf    upload to the PRIVATE Hugging Face repo DARIAN_HF_REPO (token: HF_TOKEN)
#   DARIAN_BACKUP=s3    aws s3 sync to DARIAN_S3_URI (credentials from the usual AWS env/config)
# Uploaded: a fresh collect_artifacts.sh bundle (samples, metrics, reports, models, progress).
# Checkpoints (*.pt under $DARIAN_RUNS) only with DARIAN_BACKUP_CHECKPOINTS=1.
# Never uploads the JSUT corpus or the prepared dataset. Secrets are never printed.
set -euo pipefail
set +x
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mode="${DARIAN_BACKUP:-}"
case "$mode" in
  "") die "DARIAN_BACKUP is not set; set it to hf, s3 or none explicitly to enable a backup" ;;
  none)
    log "DARIAN_BACKUP=none: nothing uploaded"
    exit 0
    ;;
  hf | s3) ;;
  *) die "DARIAN_BACKUP must be hf, s3 or none (got '$mode')" ;;
esac

bundle="$("$DARIAN_SCRIPTS/collect_artifacts.sh" | tail -n1)"
[[ -f "$bundle" ]] || die "collect_artifacts.sh did not produce a bundle"
host="$(hostname)"
with_ckpt="${DARIAN_BACKUP_CHECKPOINTS:-0}"

if [[ "$mode" == hf ]]; then
  [[ -n "${DARIAN_HF_REPO:-}" ]] || die "DARIAN_HF_REPO is not set (e.g. yourname/darian-voice-jp-runs)"
  [[ -n "${HF_TOKEN:-}" ]] || die "HF_TOKEN is not set in the environment"
  if command -v hf >/dev/null 2>&1; then
    hfcli=(hf)
  elif [[ -x "$DARIAN_VENV/bin/hf" ]]; then
    hfcli=("$DARIAN_VENV/bin/hf")
  elif command -v huggingface-cli >/dev/null 2>&1; then
    hfcli=(huggingface-cli)
  elif [[ -x "$DARIAN_VENV/bin/huggingface-cli" ]]; then
    hfcli=("$DARIAN_VENV/bin/huggingface-cli")
  else
    die "Hugging Face CLI not found; install with: uv pip install --python $DARIAN_PYTHON 'huggingface_hub[cli]'"
  fi
  # Refuse to upload into an existing public repo.
  visibility="$("$DARIAN_PYTHON" - <<'PY' 2>/dev/null || echo unknown
import os
from huggingface_hub import HfApi
try:
    info = HfApi(token=os.environ["HF_TOKEN"]).repo_info(os.environ["DARIAN_HF_REPO"])
    print("private" if info.private else "public")
except Exception as e:
    print("missing" if "404" in str(e) or "RepositoryNotFound" in type(e).__name__ else "unknown")
PY
)"
  case "$visibility" in
    public) die "$DARIAN_HF_REPO is PUBLIC; refusing to upload (JSUT-derived data must not be redistributed)" ;;
    private | missing) ;;
    *) die "could not confirm that $DARIAN_HF_REPO is private (huggingface_hub missing or network error)" ;;
  esac
  log "uploading $(basename "$bundle") to private repo $DARIAN_HF_REPO"
  "${hfcli[@]}" upload "$DARIAN_HF_REPO" "$bundle" "$host/$(basename "$bundle")" \
    --repo-type model --private
  if [[ "$with_ckpt" == 1 ]]; then
    log "uploading checkpoints from $DARIAN_RUNS"
    "${hfcli[@]}" upload "$DARIAN_HF_REPO" "$DARIAN_RUNS" "$host/runs" \
      --repo-type model --private --include '*.pt' --include '*.json' --include '*.jsonl'
  fi
else
  [[ -n "${DARIAN_S3_URI:-}" ]] || die "DARIAN_S3_URI is not set (e.g. s3://bucket/darian-voice-jp)"
  command -v aws >/dev/null 2>&1 || die "aws CLI not found"
  dest="${DARIAN_S3_URI%/}/$host"
  log "syncing bundles to $dest/bundles/"
  aws s3 cp --only-show-errors "$bundle" "$dest/bundles/$(basename "$bundle")"
  if [[ "$with_ckpt" == 1 ]]; then
    log "syncing checkpoints to $dest/runs/"
    aws s3 sync --only-show-errors "$DARIAN_RUNS" "$dest/runs" \
      --exclude '*' --include '*.pt' --include '*.json' --include '*.jsonl'
  fi
fi
log "backup finished"
