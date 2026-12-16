"""Command line: show the progress of every stage of a configuration.

    python -m darian_jp.status --config configs/ja/clear.yaml [--json]
"""

import json
import os
from argparse import ArgumentParser

from .config import load
from .training.pipeline import Pipeline


def _progress(out):
    path = out / "progress.json"
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except ValueError:
            return {}
    return {}


def collect(cfg):
    pipe = Pipeline(cfg)
    state_path = pipe.run / "pipeline.json"
    state = json.loads(state_path.read_text()).get("stages", {}) if state_path.is_file() else {}
    rows = []
    for row in pipe.listing():
        p = _progress(pipe.out(row["name"]))
        status = "done" if row["done"] else state.get(row["name"], {}).get("status", "pending")
        rows.append(
            dict(
                row,
                status=status,
                step=p.get("step"),
                steps_per_sec=p.get("steps_per_sec"),
                eta_seconds=p.get("eta_seconds"),
                cost_usd=p.get("cost_so_far_usd", p.get("cost_usd")),
                train_loss=p.get("train_loss", p.get("last_train_loss")),
                dev=p.get("dev", p.get("last_dev")),
            )
        )
    return {"run": str(pipe.run), "hourly_usd": os.environ.get("VAST_HOURLY_COST_USD"), "stages": rows}


def main():
    p = ArgumentParser(prog="python -m darian_jp.status")
    p.add_argument("--config", required=True)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    info = collect(load(a.config))
    if a.json:
        print(json.dumps(info, indent=1))
        return
    print(info["run"])
    for r in info["stages"]:
        step = f"{r['step']}/{r['steps']}" if r["step"] is not None and r["steps"] else ""
        speed = f"{r['steps_per_sec']:.2f} it/s" if r["steps_per_sec"] else ""
        eta = f"eta {r['eta_seconds'] / 60:.0f} min" if r["eta_seconds"] and r["status"] != "done" else ""
        loss = f"loss {r['train_loss']:.4f}" if isinstance(r["train_loss"], (int, float)) else ""
        print(f"{r['status']:<8} {r['name']:<14} {step:<13} {speed:<11} {eta:<12} {loss}")


if __name__ == "__main__":
    main()
