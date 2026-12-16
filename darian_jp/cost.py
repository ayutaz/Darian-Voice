"""Command line: estimate training time and GPU rental cost.

    python -m darian_jp.cost --config configs/ja/clear.yaml [--from-run runs/smoke] [--hourly 0.35]

Seconds per step come, in order of preference, from the stage's own
``metrics.jsonl`` (a run in progress), from ``--from-run`` (a short benchmark
run with the same modules, matched by module name) or from ``--assume``
(``module=seconds_per_step``). The result covers GPU instance time only:
storage, bandwidth and idle time are billed separately by vast.ai.
"""

import json
from itertools import pairwise
import os
from argparse import ArgumentParser
from pathlib import Path

from .config import load
from .training.pipeline import Pipeline


def seconds_per_step(folder, skip=25):
    """Median seconds per step from a trainer's metrics.jsonl or stdout log."""
    rows = []
    path = Path(folder) / "metrics.jsonl"
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("kind") == "train" and d.get("step") and d.get("wall") is not None:
                rows.append((d["step"], d["wall"]))
    rows = [r for r in rows if r[0] >= skip]
    if len(rows) < 2:
        return None
    rates = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in pairwise(rows) if b[0] > a[0]]
    rates.sort()
    return rates[len(rates) // 2] if rates else None


def estimate(cfg, reference=None, assume=None, hourly=None):
    pipe = Pipeline(cfg)
    assume = dict(assume or {})
    if reference:
        ref = Pipeline(load(reference)) if str(reference).endswith(".yaml") else None
        folder = ref.run if ref else Path(reference)
        for row in (ref.listing() if ref else []):
            if row["kind"] == "train":
                s = seconds_per_step(folder / row["name"])
                if s:
                    assume.setdefault(row["module"], s)
        if not ref:
            for sub in Path(reference).iterdir():
                args = sub / "args.json"
                s = seconds_per_step(sub)
                if s and args.is_file():
                    assume.setdefault(sub.name, s)
    rows = []
    total = 0.0
    for row in pipe.listing():
        if row["kind"] != "train":
            continue
        s = seconds_per_step(pipe.out(row["name"])) or assume.get(row["name"]) or assume.get(row["module"])
        hours = s * row["steps"] / 3600 if s else None
        if hours:
            total += hours
        rows.append(
            {
                "stage": row["name"],
                "module": row["module"],
                "steps": row["steps"],
                "sec_per_step": s,
                "sec_per_1000": s * 1000 if s else None,
                "hours": hours,
                "usd": hours * hourly if hours and hourly else None,
                "usd_per_1000": s * 1000 / 3600 * hourly if s and hourly else None,
            }
        )
    return {
        "stages": rows,
        "serial_hours": total,
        "serial_usd": total * hourly if hourly else None,
        "hourly_usd": hourly,
        "note": "GPU instance time only; parallel stages (jobs > 1) shorten wall time. Estimates, not measurements.",
    }


def main():
    p = ArgumentParser(prog="python -m darian_jp.cost")
    p.add_argument("--config", required=True)
    p.add_argument("--from-run", help="Configuration or run folder whose metrics give seconds per step")
    p.add_argument("--assume", nargs="*", default=[], help="module=seconds_per_step")
    p.add_argument("--hourly", type=float, default=float(os.environ.get("VAST_HOURLY_COST_USD") or 0) or None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    assume = {k: float(v) for k, v in (x.split("=", 1) for x in a.assume)}
    info = estimate(load(a.config), a.from_run, assume, a.hourly)
    if a.json:
        print(json.dumps(info, indent=1))
        return
    for r in info["stages"]:
        h = f"{r['hours']:.2f} h" if r["hours"] else "unknown"
        usd = f"${r['usd']:.2f}" if r["usd"] else ""
        print(f"{r['stage']:<8} {r['steps']:>6} steps  {h:>9} {usd}")
    print(f"total (serial): {info['serial_hours']:.2f} h", f"${info['serial_usd']:.2f}" if info["serial_usd"] else "")
    print(info["note"])


if __name__ == "__main__":
    main()
