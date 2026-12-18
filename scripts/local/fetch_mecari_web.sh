#!/usr/bin/env bash
# Download Google Mecari's WebAssembly build and the pitch-accent model used by the
# published voices, for the text input of the web page (python -m darian_jp.web --mecari DIR).
#
#   bash scripts/local/fetch_mecari_web.sh [DIR]     # default artifacts/web/mecari
#
# * mecari_wasm_wrapper.{js,wasm}: the official web demo build (https://google.github.io/mecari/,
#   Apache-2.0), pinned by SHA-256.
# * mecari_prons_pitch.bin.xz: release models-20261212, the same model pymecari 0.1.0 used to
#   prepare the training data, checked against the release's SHA256SUMS.txt.
# * LICENSE: Apache-2.0 text of google/mecari.
set -euo pipefail
dir="${1:-artifacts/web/mecari}"
mkdir -p "$dir"
demo=https://google.github.io/mecari
release=https://github.com/google/mecari/releases/download/models-20261212
expected() {
  case "$1" in
    mecari_wasm_wrapper.js) echo fbe89a8e06d1f5d9e489d2cc743d406f877d68fb1ed5dcecf58fca666ed03bc9 ;;
    mecari_wasm_wrapper.wasm) echo 69c14d61eba02209a4a400afef22d891a5647f79cde2496fe0b2b48e3bcadc1e ;;
    mecari_prons_pitch.bin.xz) echo 43c1a804539430e2551fcabe7b6f5ee8f5de0052d3d44602797afbee0a3f27f3 ;;
  esac
}
fetch() {
  local name=$1 url=$2 got
  if [[ ! -f "$dir/$name" ]]; then
    curl -fsSL -o "$dir/$name.part" "$url"
    mv "$dir/$name.part" "$dir/$name"
  fi
  got="$(shasum -a 256 "$dir/$name" | cut -d' ' -f1)"
  if [[ "$got" != "$(expected "$name")" ]]; then
    echo "sha256 mismatch for $name: $got (expected $(expected "$name"))" >&2
    exit 1
  fi
}
fetch mecari_wasm_wrapper.js "$demo/mecari_wasm_wrapper.js"
fetch mecari_wasm_wrapper.wasm "$demo/mecari_wasm_wrapper.wasm"
fetch mecari_prons_pitch.bin.xz "$release/mecari_prons_pitch.bin.xz"
[[ -f "$dir/LICENSE" ]] || curl -fsSL -o "$dir/LICENSE" https://raw.githubusercontent.com/google/mecari/main/LICENSE
ls -l "$dir"
