#!/usr/bin/env bash
# Download, verify and unpack JSUT 1.1, then build the prepared work directory.
# Usage: prepare_dataset.sh [--limit N]
# Every step is cached: re-running resumes a partial download and skips finished work.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

JSUT_URL="${JSUT_URL:-http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip}"
JSUT_SIZE=2688749844
JSUT_DIR="$DARIAN_DATASETS/jsut"
ZIP="$JSUT_DIR/jsut_ver1.1.zip"
SHA_FILE="$ZIP.sha256"
CORPUS="$JSUT_DIR/jsut_ver1.1"

limit=()
while (($#)); do
  case "$1" in
    --limit)
      [[ $# -ge 2 ]] || die "--limit needs a number"
      limit=(--limit "$2")
      shift 2
      ;;
    -h | --help)
      sed -n '2,4p' "$0"
      exit 0
      ;;
    *) die "unknown argument: $1" ;;
  esac
done

cat >&2 <<'NOTICE'
------------------------------------------------------------------------
JSUT (Japanese speech corpus of Saruwatari-lab., University of Tokyo)
License: free for non-commercial research use only. Redistribution of the
corpus is NOT allowed. Do not upload the audio or derived audio datasets
to public locations. Commercial use requires permission from the authors.
See the LICENCE file inside jsut_ver1.1 for the full terms.
------------------------------------------------------------------------
NOTICE

require_venv
ensure_dirs
mkdir -p "$JSUT_DIR"

file_size() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }

# --- download ----------------------------------------------------------------
if [[ -f "$ZIP" ]]; then
  log "zip already downloaded: $ZIP"
else
  # Far from the server (high round-trip time) one connection is slow, so the
  # rest of the file is fetched in parallel byte ranges and appended to .part.
  # Finished chunks are kept, so re-running resumes. DARIAN_DL_JOBS=1 disables it.
  jobs="${DARIAN_DL_JOBS:-8}"
  [[ -f "$ZIP.part" ]] || : >"$ZIP.part"
  done_bytes="$(file_size "$ZIP.part")"
  left=$((JSUT_SIZE - done_bytes))
  log "downloading $JSUT_URL: $((left / 1048576)) MiB left in $jobs parallel ranges"
  chunk=$(((left + jobs - 1) / jobs))
  pids=()
  for ((i = 0; i < jobs; i++)); do
    from=$((done_bytes + i * chunk))
    ((from < JSUT_SIZE)) || break
    to=$((from + chunk - 1))
    ((to < JSUT_SIZE)) || to=$((JSUT_SIZE - 1))
    out="$ZIP.chunk-$from-$to"
    if [[ -f "$out" && "$(file_size "$out")" == $((to - from + 1)) ]]; then
      continue
    fi
    curl -sfL --retry 10 --retry-delay 5 --retry-all-errors -r "$from-$to" -o "$out" "$JSUT_URL" &
    pids+=($!)
  done
  for pid in ${pids[@]+"${pids[@]}"}; do
    wait "$pid" || die "a download range failed; re-run to resume"
  done
  for ((i = 0; i < jobs; i++)); do
    from=$((done_bytes + i * chunk))
    ((from < JSUT_SIZE)) || break
    to=$((from + chunk - 1))
    ((to < JSUT_SIZE)) || to=$((JSUT_SIZE - 1))
    out="$ZIP.chunk-$from-$to"
    [[ "$(file_size "$out")" == $((to - from + 1)) ]] || die "$out is incomplete; re-run to resume"
  done
  for ((i = 0; i < jobs; i++)); do
    from=$((done_bytes + i * chunk))
    ((from < JSUT_SIZE)) || break
    to=$((from + chunk - 1))
    ((to < JSUT_SIZE)) || to=$((JSUT_SIZE - 1))
    cat "$ZIP.chunk-$from-$to" >>"$ZIP.part"
    rm -f "$ZIP.chunk-$from-$to"
  done
  size="$(file_size "$ZIP.part")"
  if [[ "$size" != "$JSUT_SIZE" ]]; then
    die "downloaded size $size != expected $JSUT_SIZE; re-run to resume, or delete $ZIP.part to restart"
  fi
  mv "$ZIP.part" "$ZIP"
fi
size="$(file_size "$ZIP")"
[[ "$size" == "$JSUT_SIZE" ]] || die "$ZIP has size $size, expected $JSUT_SIZE"

# --- checksum ----------------------------------------------------------------
if [[ -f "$SHA_FILE" ]]; then
  log "verifying sha256 against $SHA_FILE"
  (cd "$JSUT_DIR" && sha256sum --quiet -c "$(basename "$SHA_FILE")") || die "sha256 mismatch for $ZIP"
else
  log "recording sha256 (first download) to $SHA_FILE"
  (cd "$JSUT_DIR" && sha256sum "$(basename "$ZIP")" >"$(basename "$SHA_FILE")")
  cat "$SHA_FILE" >&2
fi

# --- unzip once --------------------------------------------------------------
if [[ -f "$CORPUS/.unzipped" ]]; then
  log "corpus already unpacked: $CORPUS"
else
  [[ -e "$CORPUS" ]] && die "$CORPUS exists but is incomplete; remove it and re-run"
  tmp="$JSUT_DIR/.unzip-tmp"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  log "unpacking into $CORPUS"
  unzip -q "$ZIP" -d "$tmp"
  [[ -d "$tmp/jsut_ver1.1" ]] || die "unexpected zip layout (no jsut_ver1.1/ inside)"
  mv "$tmp/jsut_ver1.1" "$CORPUS"
  rmdir "$tmp" 2>/dev/null || rm -rf "$tmp"
  # The original corpus is never modified: make it read-only.
  chmod -R a-w "$CORPUS"
  chmod u+w "$CORPUS"
  date -Is >"$CORPUS/.unzipped"
  chmod a-w "$CORPUS/.unzipped" "$CORPUS"
fi
log "wav files: $(find "$CORPUS" -name '*.wav' | wc -l)"

# --- jsut-label (manually checked phonemes and accents, CC-BY-SA 4.0) --------
# Training symbols of the main line (clear_label, nano_label, pico_label).
LABEL_COMMIT="1978271ca6212e1ea742da8f149160f5679e8971"
LABEL_SHA256="3abe67a4e8fb05a080a0d65e4ddbf0070cfb1953c6d810488e18cfd07104591d"
LABEL_DIR="$DARIAN_DATASETS/jsut-label"
LABEL_RAW="https://raw.githubusercontent.com/sarulab-speech/jsut-label/$LABEL_COMMIT"
mkdir -p "$LABEL_DIR"
if [[ ! -f "$LABEL_DIR/phoneme.yaml" ]]; then
  log "downloading jsut-label phoneme.yaml ($LABEL_COMMIT)"
  curl -fsSL "$LABEL_RAW/e2e_symbol/phoneme.yaml" -o "$LABEL_DIR/phoneme.yaml.part"
  mv "$LABEL_DIR/phoneme.yaml.part" "$LABEL_DIR/phoneme.yaml"
fi
[[ -f "$LABEL_DIR/LICENCE.txt" ]] || curl -fsSL "$LABEL_RAW/LICENCE.txt" -o "$LABEL_DIR/LICENCE.txt"
echo "$LABEL_SHA256  $LABEL_DIR/phoneme.yaml" | sha256sum --quiet -c || die "sha256 mismatch for $LABEL_DIR/phoneme.yaml"
log "jsut-label ready: $LABEL_DIR/phoneme.yaml"

# --- prepare -----------------------------------------------------------------
log "running darian_jp.prepare -> $DARIAN_DATA"
py -m darian_jp.prepare --config configs/ja/jsut.yaml ${limit[@]+"${limit[@]}"}
log "dataset ready: $DARIAN_DATA"
