#!/usr/bin/env bash
# Generate a tiny Japanese test corpus with the macOS "Kyoko" voice.
# The audio is synthetic test data for pipeline smoke tests only: it says
# nothing about model quality and must not be published or used for training
# a real model.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="${1:-$root/work/smoke_corpus}"
voice="${SMOKE_VOICE:-Kyoko}"
mkdir -p "$out/wav"
cp "$root/tests/fixtures/smoke_sentences.txt" "$out/transcript.txt"
while IFS='|' read -r key text; do
  [ -z "$key" ] && continue
  [ -f "$out/wav/$key.wav" ] && continue
  say -v "$voice" -o "$out/wav/$key.wav" --file-format=WAVE --data-format=LEI16@24000 "$text"
done < "$out/transcript.txt"
echo "wrote $(find "$out/wav" -name '*.wav' | wc -l | tr -d ' ') files to $out"
