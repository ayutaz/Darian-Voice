#!/usr/bin/env bash
# Measure training speed from finished or running stages and estimate full-run time and cost.
# Reads $DARIAN_RUNS/<config>/<stage>/metrics.jsonl (step + wall time) and progress.json.
# Usage: benchmark.sh [--run-smoke] [CONFIG...]   (default configs: clear nano pico)
#   --run-smoke  run smoke_test.sh first when no measurements exist yet
# Writes $DARIAN_ARTIFACTS/benchmark-<ts>.json. Nothing is uploaded.
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_smoke=0
configs=()
for arg in "$@"; do
  case "$arg" in
    --run-smoke) run_smoke=1 ;;
    *) configs+=("$(config_for "$arg")") ;;
  esac
done
((${#configs[@]})) || configs=(configs/ja/clear.yaml configs/ja/nano.yaml configs/ja/pico.yaml)

require_venv
ensure_dirs
if ((run_smoke)) && ! find "$DARIAN_RUNS" -name metrics.jsonl -print -quit 2>/dev/null | grep -q .; then
  "$DARIAN_SCRIPTS/smoke_test.sh"
fi

out="$DARIAN_ARTIFACTS/benchmark-$(timestamp).json"
listing="$(mktemp)"
trap 'rm -f "$listing"' EXIT
for config in "${configs[@]}"; do
  if [[ -f "$DARIAN_PROJECT/$config" ]]; then
    {
      printf '%s\t' "$config"
      py -m darian_jp.train --config "$config" --list --json | tr -d '\n'
      printf '\n'
    } >>"$listing"
  else
    warn "skipping missing $config"
  fi
done

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)" \
  "$DARIAN_PYTHON" - "$listing" "$out" <<'PY'
import json
import os
import sys
from pathlib import Path

listing, out = Path(sys.argv[1]), Path(sys.argv[2])
runs = Path(os.environ["DARIAN_RUNS"])
cost = os.environ.get("VAST_HOURLY_COST_USD") or ""
cost = float(cost) if cost else None


def rate(stage_dir):
    """Seconds per 1000 steps measured in stage_dir, ignoring warm-up."""
    rows = []
    path = stage_dir / "metrics.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            wall = next((r[k] for k in ("wall", "time", "elapsed") if k in r), None)
            if isinstance(r.get("step"), (int, float)) and isinstance(wall, (int, float)):
                rows.append((r["step"], wall))
    if len(rows) >= 3:
        cumulative = all(b[1] >= a[1] for a, b in zip(rows, rows[1:]))
        if not cumulative:  # per-record durations -> make cumulative
            total, acc = 0.0, []
            for step, wall in rows:
                total += wall
                acc.append((step, total))
            rows = acc
        rows = rows[max(1, len(rows) // 10):]  # drop warm-up (compile, cache fill)
        (s0, w0), (s1, w1) = rows[0], rows[-1]
        if s1 > s0 and w1 > w0:
            return 1000 * (w1 - w0) / (s1 - s0), f"metrics.jsonl ({len(rows)} rows)"
    prog = stage_dir / "progress.json"
    if prog.exists():
        try:
            sps = json.loads(prog.read_text()).get("steps_per_sec")
        except ValueError:
            sps = None
        if sps:
            return 1000 / sps, "progress.json"
    return None, None


def measured(config_name, stage):
    for name in (config_name, "smoke"):
        sec, src = rate(runs / name / stage)
        if sec:
            return sec, f"{name}/{stage} {src}"
    return None, None


report = {"gpu": os.environ.get("GPU_NAME", ""), "hourly_cost_usd": cost, "configs": {}}
print(f"GPU: {report['gpu'] or 'none'}   hourly cost: {cost if cost is not None else 'unset'} USD")
print(f"{'config':8} {'stage':20} {'steps':>7} {'s/1k':>8} {'hours':>7} {'USD':>7}  source")
for line in listing.read_text().splitlines():
    config, _, data = line.partition("\t")
    name = Path(config).stem
    total_h, stages = 0.0, []
    start = data.find("[")  # tolerate log lines printed before the JSON
    if start < 0:
        print(f"{name}: --list --json printed no JSON list; skipped")
        continue
    for st in json.JSONDecoder().raw_decode(data[start:])[0]:
        sec, src = measured(name, st["name"])
        steps = st.get("steps") or 0
        hours = sec * steps / 1000 / 3600 if sec else None
        usd = hours * cost if hours is not None and cost is not None else None
        total_h += hours or 0
        stages.append({**st, "sec_per_1000": sec, "hours": hours, "usd": usd, "source": src})
        print(
            f"{name:8} {st['name']:20} {steps:>7} {sec or 0:>8.1f} {hours or 0:>7.2f} "
            f"{usd or 0:>7.2f}  {src or 'NOT MEASURED'}"
        )
    report["configs"][name] = {"stages": stages, "hours_measured_part": total_h}
    print(f"{name:8} {'(sum, serial)':20} {'':>7} {'':>8} {total_h:>7.2f}")
out.write_text(json.dumps(report, indent=2))
print(f"wrote {out}")
print("Note: rates from the smoke config use its own batch/crop settings; treat as rough estimates.")
PY
