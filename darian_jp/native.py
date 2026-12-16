"""Build a native Japanese Darian engine from a packed voice.

    python -m darian_jp.native voice.bin darian-ja          # command line program
    python -m darian_jp.native voice.bin libdarian-ja.a     # static library (darian/darian_c.h)

The program takes Japanese prosody symbols (``--phonemes "^ k o [ N n i ch i w a $"``)
and runs the reader and vocoder as :mod:`darian_jp.inference.voice` does, with
none of the English rules. Text to symbols (Open JTalk) stays in Python:
``python -m darian_jp.g2p`` or :func:`darian_jp.frontend.g2p.g2p` produce the
input. The binary has no English lexicon or pronunciation model.

The feature set comes from the ``<voice>.json`` sidecar (``fset``) unless
``--fset`` is given.
"""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from darian.native import compile_header, emit

from .frontend.prosody import FEATURE_SETS

ROOT = Path(__file__).parents[1] / "darian"
DEFAULT_SEED = 73  # JapaneseVoice.synthesize default


def sidecar(path):
    meta = Path(path).with_suffix(".json")
    data = json.loads(meta.read_text()) if meta.is_file() else {}
    if data.get("lang", "ja") != "ja":
        raise ValueError(f"{path} is not a Japanese voice")
    return data


def header(data, fset="full", seed=DEFAULT_SEED, credit=""):
    """Yield voice.h for a Japanese phoneme input build."""
    if fset not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {fset}")
    yield "#define DARIAN_JAPANESE 1"
    yield f"constexpr int jp_fset={FEATURE_SETS.index(fset)};"
    yield from emit(data, None, seed, credit)


def build(data, out, fset="full", seed=DEFAULT_SEED, credit=""):
    """Compile a program, or a static library when ``out`` ends in ``.a``."""
    out = Path(out)
    lines = list(header(data, fset, seed, credit))
    if out.suffix == ".wasm":
        raise ValueError("Japanese WebAssembly builds are not supported yet")
    if out.suffix != ".a":
        compile_header(lines, out)
        return out
    with TemporaryDirectory() as folder:
        obj = Path(folder) / "darian_c.o"
        compile_header(lines, obj, source=ROOT / "darian_c.cc", extra=["-c"])
        ar = shlex.split(os.environ.get("AR", "ar"))
        subprocess.run([*ar, "rcs", str(out), str(obj)], check=True)
    return out


def main():
    p = argparse.ArgumentParser(prog="python -m darian_jp.native")
    p.add_argument("voice", type=Path, help="Packed Japanese voice (.bin) with its .json sidecar.")
    p.add_argument("out", type=Path, help="Program path, or a .a static library.")
    p.add_argument("--fset", choices=FEATURE_SETS, help="Override the sidecar feature set.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--credit", default="")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output path")
    meta = sidecar(a.voice)
    build(a.voice.read_bytes(), a.out, a.fset or meta.get("fset", "full"), a.seed, a.credit)


if __name__ == "__main__":
    main()
