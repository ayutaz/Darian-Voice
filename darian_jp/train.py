"""Command line: run Japanese training stages.

    python -m darian_jp.train --config configs/ja/clear.yaml --stage all
    python -m darian_jp.train --config configs/ja/clear.yaml --stage r1 v1
    python -m darian_jp.train --config configs/ja/clear.yaml --list --json

A finished stage is skipped; an interrupted training stage resumes from its
last state. ``--stage aligner|reader|vocoder|distill`` are shortcuts for the
matching groups of stages.
"""

import json
from argparse import ArgumentParser

from .config import load
from .training.pipeline import Pipeline

GROUPS = {
    "aligner": ["aligner", "align"],
    "reader": ["r1", "r2", "r3", "mix"],
    "vocoder": ["v1", "v2", "v3"],
    "distill": ["nr", "nv1", "nv2", "echo", "nano", "pico"],
}


def main():
    p = ArgumentParser(prog="python -m darian_jp.train")
    p.add_argument("--config", required=True)
    p.add_argument("--stage", nargs="+", default=["all"])
    p.add_argument("--device", help="cuda or cpu (default: from the configuration)")
    p.add_argument("--threads", type=int)
    p.add_argument("--jobs", type=int, help="Stages to run at the same time")
    p.add_argument("--resume", action="store_true", help="Accepted for clarity; resuming is automatic")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--through-gates", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    cfg = load(a.config)
    pipe = Pipeline(cfg, a.device, a.threads)
    if a.list:
        rows = pipe.listing()
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                mark = "done" if r["done"] else "    "
                steps = f"{r['steps']}/{r['schedule']}" if r["steps"] else ""
                print(f"{mark} {r['name']:<14} {r['kind']:<8} {steps:<14} <- {', '.join(r['depends'])}")
        return
    targets = []
    for s in a.stage:
        targets += [g for g in GROUPS[s] if g in pipe.stages] if s in GROUPS else [s]
    pipe.execute(targets, a.jobs or int(cfg.get("jobs", 1)), a.dry_run, a.through_gates)


if __name__ == "__main__":
    main()
