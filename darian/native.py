import argparse
import json
import os
import shlex
import subprocess
from collections import Counter
from heapq import heapify, heappop, heappush
from pathlib import Path
from tempfile import TemporaryDirectory

from . import VOICES
from .lexicon import common, expand
from .web import language, voice


def array(data):
    return "{" + ",".join(str(x) for x in data) + "}"


def literal(data):
    return '"' + "".join(f"\\{n:03o}" for n in data) + '"'


def encode_lexicon(lex, span=32):
    tree, roots, rows, links = [], [], [], []
    for i, (word, phones) in enumerate(sorted(lex.items())):
        if i % span == 0:
            prev = last = b""
        word = word.encode()
        if (
            len(word) > 128
            or len(phones) > 255
            or (len(word) == 1 and len(phones) > 16)
            or any(not q or q % 80 >= 76 or q >= 240 for q in phones)
        ):
            raise ValueError("Invalid dictionary entry")
        a, b = common(word, prev), common(phones, last)
        rows.append(((a,), (len(word) - a,), word[a:], (b,), (len(phones) - b,), phones[b:]))
        prev, last = word, phones

    codes = []
    for j in range(6):
        counts = Counter(v for row in rows for v in row[j])
        heap = [(freq, v) for v, freq in counts.items()] or [(0, 0)]
        heapify(heap)
        while len(heap) > 1:
            x, a = heappop(heap)
            y, b = heappop(heap)
            heappush(heap, (x + y, 256 + len(tree)))
            tree.append((a, b))
        root = heap[0][1]
        roots.append(root)
        paths = {}
        stack = [(root, ())]
        while stack:
            v, path = stack.pop()
            if v < 256:
                paths[v] = path
            else:
                stack.extend((u, path + (i,)) for i, u in enumerate(tree[v - 256]))
        codes.append(paths)
    data = bytearray()
    n = 0
    for i, row in enumerate(rows):
        if i % span == 0:
            links.append(n)
        for table, seq in zip(codes, row, strict=True):
            for sym in seq:
                for b in table[sym]:
                    if not n % 8:
                        data.append(0)
                    data[-1] |= b << (n % 8)
                    n += 1
    yield f"constexpr unsigned entries={len(rows)},span={span},links[]={array(links or [0])};"
    yield f"constexpr uint16_t roots[]={array(roots)},branch[][2]={array(map(array, tree or [(0, 0)]))};"
    yield "static const char dict[]=" + literal(data) + ";"


TIMING = frozenset("phone stress style info profile time duration prosody takes".split())


def timing_weight(name):
    return name in ("g.emb", "g.proj.0") or (name.startswith("r.") and name.split(".")[1] in TIMING)


def emit(data, english, seed=376, credit="", frames=None, window=None, compact=False):
    """Yield the lines of voice.h. With ``english=None`` the header has no
    pronunciation model, rules or dictionary (for phoneme input builds)."""
    expression = [1.19, 0.55, 0.15, 0.043]
    cfg, w = voice(data)
    if english is None:
        if frames is not None:
            raise ValueError("Device builds need the English pronunciation model")
        en = {"c": 0, "bits": cfg["bits"], "bytes": 0, "layout": [], "labels": [0]}
    else:
        en = language(english)
    if cfg["cycle"] or cfg.get("depth") or cfg.get("detail") or cfg.get("contours"):
        raise ValueError("Use the direct reader and waveform generator")
    if not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if not 16 <= cfg["vc"] <= cfg["c"] <= 256 or cfg["c"] % 4:
        raise ValueError("Unsupported channel counts")
    if english is not None and en["alphabet"] != "_^$'abcdefghijklmnopqrstuvwxyz":
        raise ValueError("Unsupported spelling alphabet")
    offset = 0
    index = {}
    sizes = []
    for name, n in en["layout"] + cfg["layout"]:
        if name:
            index[name] = offset
        sizes.append(n)
        offset += abs(n)
    if any(k.startswith(("r.bridge.", "r.guide", "r.tint", "r.origin")) for k in index):
        raise ValueError("Unsupported reader conditioning")
    yield f"constexpr int G={en['c']},C={cfg['c']},V={cfg['vc']},D={dict(cfg['layout'])['r.duration.0'] // cfg['c']};"
    yield f"constexpr uint32_t Seed={seed}u;"
    yield f"constexpr int eb={en['bits']},wb={cfg['bits']};"
    speech = english[11 : 11 + en["bytes"]] if english is not None else b""
    if (window is not None or compact) and frames is None:
        raise ValueError("Set a device frame limit for windowed or compact synthesis")
    if frames is None:
        yield f"alignas(64) static float weights[{offset}];"
        yield f"constexpr int sizes[]={array(sizes)},english_count={len(en['layout'])};"
        yield "static const char packed[]=" + literal(speech + w) + ";"
    else:
        from .device import storage

        yield from storage(index, en, cfg, speech, w, frames, window, compact)
    pointer = "const Weight*" if compact else "const float*" if frames is not None else "float*"
    for name in [
        "g.emb",
        "g.proj.0",
        "r.phone",
        "r.stress",
        "r.info",
        "r.profile",
        "r.style",
        "r.post",
        "r.duration.0",
        "r.time.0",
        "r.prosody.0",
        "r.pcond",
        "r.f0code.0",
        "r.out.0",
        "r.takes",
        "r.breath",
        "v.pre",
        "v.proj",
    ]:
        optional = ("r.takes", "r.breath") + (("g.emb", "g.proj.0") if english is None else ())
        if name not in index and name not in optional:
            raise ValueError(f"Missing layer {name}")
        key = name.removesuffix(".0").replace(".", "_")
        dtype, bank = (
            ("const float*", "timing") if compact and timing_weight(name) else (pointer, "weights")
        )
        address = f"{bank}+{index[name]}" if name in index else "nullptr"
        yield f"static {dtype} {key}={address};"
    for field, dilations in {
        "g.body": [1, 1, 2],
        "r.encode": [],
        "r.before": [1, 2, 4, 8, 1],
        "r.after": [1, 2, 4, 2, 1, 4, 1, 1],
        "v.temporal": [1, 2, 4, 1],
        "v.fine": [],
    }.items():
        if english is None and field.startswith("g."):
            continue
        blocks = []
        i = 0
        while (base := f"{field}.{i}") + ".norm" in index:
            proj = cfg.get("shared", {}).get(base, base)
            attn = proj + ".qkv" in index
            dilation = 0 if attn else dilations[i] if i < len(dilations) else 1
            blocks.append(
                array([index[base + ".norm"], index[proj + (".qkv" if attn else ".up")], dilation])
            )
            i += 1
        if not blocks:
            raise ValueError(f"No layers in {field}")
        yield f"constexpr int {field.replace('.', '_')}[][3]={array(blocks)};"
        if field.startswith("v."):
            yield f"static {pointer} const {field[2:]}_norm=weights+{index[field + '.' + str(i)]};"
    names = cfg["styles"]
    for key in ["neutral", "excited"]:
        yield f"constexpr double {key}[]={array(cfg['profiles'].get(key, cfg['profiles']['neutral']))};"
    yield f"constexpr double expr[]={array(expression)}, partial[]={array(cfg['partial'])};"
    yield f"constexpr double peaks[]={array(cfg['peaks'])};"
    yield "constexpr unsigned char labels[]=" + array(en["labels"]) + ";"
    yield (
        "constexpr int styles[]="
        + array([names.index(k) for k in ["neutral", "excited", "curious", "amused", "relieved"]])
        + ";"
    )
    if english is None:
        yield "static const char notice[]=" + literal(credit.encode()) + ";"
        return
    for k in ("initials", "weak", "helpers", "objects"):
        yield f'constexpr char {k}[]=" ' + " ".join(en[k]) + ' ";'
    for k in ("reduce", "verbs", "nouns"):
        yield (
            f"constexpr Rule {k}[]="
            + array([array([json.dumps(a), literal(bytes(b))]) for a, b in en[k].items()])
            + ";"
        )
    lex, notice = expand(english[11 + en["bytes"] :])
    yield from encode_lexicon(lex)
    yield "static const char notice[]=" + literal(credit.encode() + b"\n" + notice) + ";"


FLAGS = ["-std=c++17", "-O3", "-ffast-math", "-fno-exceptions", "-fno-rtti"]


def build(voice, english, out, seed=376, credit="", frames=None, window=None):
    compile_header(emit(voice, english, seed, credit, frames, window), out, frames)


def compile_header(lines, out, frames=None, source=None, extra=()):
    """Write ``lines`` as voice.h and compile ``source`` (native.cc by default) to ``out``."""
    wasm = Path(out).suffix == ".wasm"
    with TemporaryDirectory() as folder:
        header = Path(folder) / "voice.h"
        with header.open("w", encoding="ascii") as f:
            for line in lines:
                print(line, file=f)
        flags = shlex.split(os.environ.get("CXXFLAGS", ""))
        compiler = shlex.split(os.environ.get("CXX", "zig c++" if wasm else "c++"))
        source = source or Path(__file__).with_name("embed.cc" if wasm else "native.cc")
        if wasm:
            flags += [
                "-target",
                "wasm32-wasi",
                "-msimd128",
                "-mexec-model=reactor",
                "-nostdlib++",
                f"-Wl,-z,stack-size={196608 if frames else 524288}",
                "-Wl,--strip-all",
            ]
            flags.extend(
                f"-Wl,--export={name}"
                for name in ("start", "line", "limit", "credit", "speak", "audio")
                if name != "audio" or frames is None
            )
        subprocess.run(
            [*compiler, *FLAGS, *flags, *extra, "-I", folder, str(source), "-o", str(out)],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m darian.native")
    p.add_argument("voice", help="Use pico, nano, clear or a model file.")
    p.add_argument("english", type=Path, nargs="?", help="Supply the dictionary for a model file.")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=376)
    p.add_argument("--credit", default="")
    p.add_argument("--frames", type=int)
    p.add_argument("--window", type=int)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output path")
    if a.english is None:
        if a.voice not in VOICES:
            p.error("Use a voice name or supply a model file and a dictionary.")
        model, a.english, frames, window = VOICES[a.voice]
        if a.frames is None:
            a.frames = frames
            if a.window is None:
                a.window = window
    else:
        model = Path(a.voice)
    build(model.read_bytes(), a.english.read_bytes(), a.out, a.seed, a.credit, a.frames, a.window)
