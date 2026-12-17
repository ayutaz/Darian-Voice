#!/usr/bin/env bash
# Body of experiments_bf.sh; runs inside tmux.
# Usage: _experiments_bf.sh [--out NAME] [--no-quant] RUN...
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

name=exp_bf
quant=1
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --out) name="$2"; shift 2 ;;
    --no-quant) quant=0; shift ;;
    *) die "unknown option $1" ;;
  esac
done
out="$DARIAN_ARTIFACTS/$name"
rec="$DARIAN_RUNS/$1/reconstruct"
texts="$(py -c "import json,sys; print(json.load(open('$DARIAN_RUNS/$1/frontend.json'))['data'])")/texts.json"
[[ -d "$rec/original" && -f "$texts" ]] || die "need $rec/original and $texts"
mkdir -p "$out"
py -m darian_jp.experiments.synth_items --items "$texts" --ids "$rec/original" --write-items "$out/items.json"

# Reader checkpoint, vocoder checkpoint and packed voice of a run (from its export sidecar).
checkpoints() {
  py - "$DARIAN_RUNS/$1" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
meta = [p for p in run.glob("export/*.json") if p.name != "done.json"][0]
m = json.loads(meta.read_text())
print(m["reader"], m["vocoder"], meta.with_suffix(".bin"))
PY
}

sets=(--set "original=$rec/original" --set "reconstruction=$rec/vocoder")
pids=()
for run in "$@"; do
  read -r reader vocoder packed < <(checkpoints "$run")
  log "$run: reader $reader, vocoder $vocoder, packed $packed"
  py -m darian_jp.experiments.synth_items --model "$packed" --items "$texts" --ids "$rec/original" \
    --out "$out/predicted/$run"
  sets+=(--set "$run=$out/predicted/$run")
  ((quant)) || continue
  # B: FP32 checkpoints vs FP16 / 8 / 6 / 5 / 4 bit (uncalibrated), and the distributed voice.
  py -m darian_jp.experiments.quantization --reader-ckpt "$reader" --vocoder-ckpt "$vocoder" \
    --packed "$packed" --items "$out/items.json" --audio "$rec"/original/*.wav \
    --out "$out/quantization/$run" >"$out/quantization-$run.log" 2>&1 &
  pids+=($!)
done
# F: band energies of the reconstruction and of each voice against the recordings.
py -m darian_jp.experiments.band_analysis "${sets[@]}" --out "$out/bands"
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
((status == 0)) || die "a quantization run failed; see $out/quantization-*.log"
log "experiments B and F finished: $out"
