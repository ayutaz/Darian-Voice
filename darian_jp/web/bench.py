"""Speed and size of the WebAssembly engine in Node, next to the native engine.

    python -m darian_jp.web.bench voice.bin [voice.bin ...] [--runs 3] [--out bench.json]

For each voice: compile the .wasm and the native program, synthesize the fixed
evaluation sentences (symbols from the voice's frontend; the first sentence is
repeated once as warm-up) ``--runs`` times, and report the total audio
seconds, total milliseconds, real-time factor and ms per sentence (median
run), the Node startup (instantiate + weight expansion) and the sizes.
Run it with nothing else busy: the numbers are wall clock.
"""

import argparse
import gzip
import json
import platform
import shutil
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ..native import build as build_native
from ..native import sidecar
from . import compile_engine, eval_symbols
from .parity import CLI


def parse(out):
    lines = out.decode().strip().splitlines()
    startup = float(lines[0].split("\t")[1])
    rows = [[float(v) for v in line.split("\t")[:2]] for line in lines[2:]]
    return startup, rows[1:]  # drop the warm-up line


def run(cmd, symbols):
    text = "\n".join([symbols[0], *symbols]) + "\n"
    return parse(subprocess.run(cmd, input=text.encode(), capture_output=True, check=True).stdout)


def summarize(results):
    totals = []
    for startup, rows in results:
        audio = sum(r[0] for r in rows)
        ms = sum(r[1] for r in rows)
        totals.append(
            {
                "startup_ms": startup,
                "audio_s": audio,
                "ms": ms,
                "rtf": ms / 1000 / audio,
                "realtime_x": audio / (ms / 1000),
                "ms_per_sentence": ms / len(rows),
            }
        )
    mid = sorted(totals, key=lambda t: t["ms"])[len(totals) // 2]
    return {**mid, "realtime_x_range": [min(t["realtime_x"] for t in totals), max(t["realtime_x"] for t in totals)],
            "startup_ms_median": statistics.median(t["startup_ms"] for t in totals)}  # fmt: skip


def measure(model, runs=3):
    model = Path(model)
    fset = sidecar(model).get("fset", "full")
    symbols = [r["symbols"] for r in eval_symbols(model)]
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        wasm = compile_engine(model.read_bytes(), folder / "engine.wasm", fset=fset)
        exe = build_native(model.read_bytes(), folder / "darian-ja", fset)
        node = shutil.which("node")
        web = [
            run([node, str(CLI), str(folder / "engine.wasm"), "--bench"], symbols) for _ in range(runs)
        ]
        cpp = [run([str(exe), "--bench"], symbols) for _ in range(runs)]
        return {
            "voice": str(model),
            "sentences": len(symbols),
            "model_bytes": model.stat().st_size,
            "wasm_bytes": len(wasm),
            "wasm_gzip_bytes": len(gzip.compress(wasm, 9)),
            "native_bytes": exe.stat().st_size,
            "node": summarize(web),
            "native": summarize(cpp),
        }


def main():
    p = argparse.ArgumentParser(prog="python -m darian_jp.web.bench")
    p.add_argument("voices", type=Path, nargs="+")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    node = subprocess.run(
        ["node", "--version"], capture_output=True, text=True, check=False
    ).stdout.strip()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    machine = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "node": node,
        "commit": commit,
    }
    rows = []
    for v in a.voices:
        r = measure(v, a.runs)
        rows.append(r)
        print(json.dumps(r))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"machine": machine, "voices": rows}, indent=1))


if __name__ == "__main__":
    main()
