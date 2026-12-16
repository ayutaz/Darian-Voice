"""Command line: compare seconds per training step on CPU and GPU.

    python -m darian_jp.speed --data $DARIAN_SMOKE_DATA --devices cuda cpu --out speed.json

Runs 100 steps of each representative stage (aligner, Clear reader, Clear
vocoder, vocoder with phase critic) with the real batch sizes and reports the
seconds per step between steps 25 and 100 (startup and the first steps are
excluded). Use the result to choose between a GPU and a CPU-heavy instance.
"""

import json
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from pathlib import Path

CASES = {
    "aligner": ["darian.train_aligner", "--steps", "14000"],
    "reader": ["darian.train_reader", "--edges", "--steps", "66000", "--crop", "152"],
    "vocoder": ["darian.train_vocoder", "--model", "base", "--steps", "34000"],
    "vocoder_phase": ["darian.train_vocoder", "--model", "base", "--steps", "21600", "--frames", "42",
                      "--critic", "0.32", "--phase", "--stream"],
}


def measure(folder):
    rows = {}
    for line in (folder / "metrics.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d.get("kind") == "train":
            rows[d["step"]] = d["wall"]
    return (rows[100] - rows[25]) / 75 if 25 in rows and 100 in rows else None


def main():
    p = ArgumentParser(prog="python -m darian_jp.speed")
    p.add_argument("--data", required=True)
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument("--amp", default="none")
    p.add_argument("--out")
    a = p.parse_args()
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for device in a.devices:
            for case in a.cases:
                module, *args = CASES[case]
                out = Path(tmp) / f"{device}-{case}"
                cmd = [sys.executable, "-m", module, a.data, str(out), *args, "--until", "100",
                       "--every", "100000", "--threads", str(a.threads), "--device", device]
                if device != "cpu" and a.amp != "none":
                    cmd += ["--amp", a.amp]
                done = subprocess.run(cmd, capture_output=True, text=True, check=False)
                sec = measure(out) if done.returncode == 0 else None
                result[f"{device}/{case}"] = {"sec_per_step": sec, "ok": done.returncode == 0,
                                              "error": done.stderr[-400:] if done.returncode else None}
                print(f"{device:<6} {case:<14} {sec if sec is None else round(sec, 4)}", flush=True)
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
