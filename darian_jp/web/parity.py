"""Compare the WebAssembly engine (run in Node) with the native C++ engine and Python.

    python -m darian_jp.web.parity voice.bin [--count 5] [--seed 73] [--out results.json]

Builds the native ``darian-ja`` and the ``.wasm`` for the voice in a temporary
folder, converts the first ``--count`` fixed evaluation sentences with the
voice's frontend (or takes ``--phonemes``), and reports per sentence:

* ``tokens``: tokens and stress equal (wasm, native, ``prosody.encode``)
* ``features_vs_native`` / ``features_vs_python``: max abs difference (36 dims)
* ``durations_vs_native`` / ``durations_vs_python``: tokens with equal frames
* ``reader_vs_native`` / ``reader_vs_python``: max abs difference of the
  f x 85 reader frames (normalized), when the durations are equal
* ``pcm_vs_native``: max abs difference of the 16-bit samples (same seed, same
  noise generator) and the waveform correlation
* ``vocoder_corr``: correlation with the Python vocoder run on the wasm reader
  frames with the engine's noise (xorshift + Box-Muller, phase 0.31)
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from darian.features import normalized, restored

from ..frontend.prosody import encode
from ..inference.voice import JapaneseVoice
from ..native import build as build_native
from ..native import sidecar
from ..native_parity import native_noise, peak
from . import HERE, compile_engine, eval_symbols

CLI = HERE / "cli.mjs"


def node_run(wasm, symbols, *args):
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node is not installed")
    out = subprocess.run(
        [node, str(CLI), str(wasm), *args, "--phonemes", symbols], capture_output=True, check=True
    )
    return out.stdout


def native_run(exe, symbols, *args):
    return subprocess.run(
        [str(exe), *args, "--phonemes", symbols], capture_output=True, check=True
    ).stdout


def compare(voice, wasm, exe, symbols, seed=73):
    web = json.loads(node_run(wasm, symbols, "--dump-frames", "--seed", str(seed)))
    cpp = json.loads(native_run(exe, symbols, "--dump-frames", "--seed", str(seed)))
    tokens, stress, feat, _ = encode(symbols, voice.fset)
    wf = np.array(web["features"], np.float32)
    r = {
        "n_tokens": len(tokens),
        "tokens": web["tokens"] == cpp["tokens"] == tokens and web["stress"] == cpp["stress"] == stress,
        "features_vs_native": float(np.abs(wf - np.array(cpp["features"], np.float32)).max()),
        "features_vs_python": float(np.abs(wf - feat).max()),
        "durations_vs_native": sum(
            a == b for a, b in zip(web["durations"], cpp["durations"], strict=True)
        ),
        "frames": web["frames"],
    }
    x = torch.tensor(web["reader"], dtype=torch.float32)[None]
    if web["durations"] == cpp["durations"]:
        r["reader_vs_native"] = float(
            (x - torch.tensor(cpp["reader"], dtype=torch.float32)[None]).abs().max()
        )
    with torch.inference_mode():
        turns = torch.tensor([voice.profiles["neutral"]]).float()
        py, lens, _ = voice.reader.inference(
            torch.tensor([tokens]), torch.tensor([stress]), torch.from_numpy(feat)[None],
            torch.tensor([0]), turns, variation=0.0, seed=seed,
        )  # fmt: skip
        lens = lens[0].tolist()
        r["durations_vs_python"] = sum(a == b for a, b in zip(web["durations"], lens, strict=True))
        if lens == web["durations"]:
            r["reader_vs_python"] = float((normalized(py[:, :, :85]) - x).abs().max())
        a = np.frombuffer(node_run(wasm, symbols, "--raw", "--seed", str(seed)), "<i2").astype(np.int32)
        b = np.frombuffer(native_run(exe, symbols, "--raw", "--seed", str(seed)), "<i2").astype(
            np.int32
        )
        r["samples"] = [len(a), len(b)]
        if len(a) == len(b):
            r["pcm_vs_native_max"] = int(np.abs(a - b).max())
            r["pcm_vs_native_corr"] = float(np.corrcoef(a, b)[0, 1])
        noise = native_noise(seed, x.shape[1] * 256)
        ref = peak(voice.vocoder(restored(x), noise, torch.tensor([0.31]), suppress=True)[0]).numpy()
        r["vocoder_corr"] = float(np.corrcoef(ref, a / 32767)[0, 1])
    return r


def summarize(rows):
    def worst(key, fn=max):
        vals = [r[key] for r in rows if key in r]
        return fn(vals) if vals else None

    return {
        "sentences": len(rows),
        "tokens_equal": all(r["tokens"] for r in rows),
        "features_vs_native_max": worst("features_vs_native"),
        "features_vs_python_max": worst("features_vs_python"),
        "durations_vs_native": [
            sum(r["durations_vs_native"] for r in rows),
            sum(r["n_tokens"] for r in rows),
        ],
        "durations_vs_python": [
            sum(r["durations_vs_python"] for r in rows),
            sum(r["n_tokens"] for r in rows),
        ],
        "reader_vs_native_max": worst("reader_vs_native"),
        "reader_vs_python_max": worst("reader_vs_python"),
        "pcm_vs_native_max": worst("pcm_vs_native_max"),
        "pcm_vs_native_corr_min": worst("pcm_vs_native_corr", min),
        "vocoder_corr_min": worst("vocoder_corr", min),
    }


def measure(model, items, seed=73):
    model = Path(model)
    fset = sidecar(model).get("fset", "full")
    voice = JapaneseVoice.open(model)
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        wasm = folder / "engine.wasm"
        compile_engine(model.read_bytes(), wasm, fset=fset)
        exe = build_native(model.read_bytes(), folder / "darian-ja", fset)
        rows = [{"id": i, "symbols": s, **compare(voice, wasm, exe, s, seed)} for i, s in items]
    return rows, summarize(rows)


def main():
    p = argparse.ArgumentParser(prog="python -m darian_jp.web.parity")
    p.add_argument("voice", type=Path)
    p.add_argument("--count", type=int, default=5, help="Evaluation sentences to use.")
    p.add_argument("--phonemes", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    items = [(f"phonemes_{i}", s) for i, s in enumerate(a.phonemes)]
    if not items:
        items = [(r["id"], r["symbols"]) for r in eval_symbols(a.voice)[: a.count]]
    rows, summary = measure(a.voice, items, a.seed)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    print(json.dumps({"summary": summary}))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps({"voice": str(a.voice), "rows": rows, "summary": summary}, indent=1)
        )


if __name__ == "__main__":
    main()
