import json
import zlib
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import torch

from .features import melmap
from .pack import unpack
from .rhythm import STYLES

ROOT = Path(__file__).parent


def compile_wasm(cc="clang++"):
    flags = "-std=c++17 --target=wasm32 -ffast-math -O3 -flto -msimd128 -ffreestanding -fno-exceptions -fno-rtti -nostdlib -Wl,--no-entry,--export-all,--strip-all,--allow-undefined"
    with TemporaryDirectory() as folder:
        out = Path(folder) / "engine.wasm"
        run([cc, *flags.split(), *sorted(ROOT.glob("*.cpp")), "-o", out], check=True)
        return out.read_bytes()


def layout(model, prefix):
    return [
        [
            prefix + "." + key[:-7] if key.endswith(".weight") else "",
            w.numel() if w.ndim == 2 else -w.numel(),
        ]
        for key, w in model.state_dict().items()
    ]


def voice(data):
    reader, vocoder, profiles = unpack(data)
    pos = 36 + int.from_bytes(data[32:36], "little")
    bits = json.loads(data[36:pos])[1]
    peaks = (melmap() * torch.arange(513)).sum(-1).tolist()
    cfg = {
        "c": reader.c,
        "vc": vocoder.pre.out_features,
        "cycle": vocoder.cycle,
        "profiles": profiles,
        "styles": STYLES,
        "temporal": len(vocoder.temporal) - 1,
        "fine": len(vocoder.fine) - 1,
        "depth": len(getattr(reader, "motion", getattr(reader, "coupling", ()))),
        "partial": reader.partial.tolist(),
        "peaks": peaks,
        "bits": bits,
        "layout": layout(reader, "r") + layout(vocoder, "v"),
    }
    shared = {
        f"r.{name}.{i}": f"r.{name}.{block.source}"
        for name in ("encode", "before", "after")
        for i, block in enumerate(getattr(reader, name))
        if hasattr(block, "source")
    }
    if shared:
        cfg["shared"] = shared
    if hasattr(reader, "guide"):
        cfg["contours"] = reader.scale.tolist()
    if hasattr(reader, "cosines"):
        cfg["scale"] = reader.scale.tolist()
    if hasattr(reader, "detail"):
        cfg["detail"] = {
            "depth": len(reader.detail.blocks),
            "c": reader.detail.cond.out_features,
            "scale": reader.detail.scale.tolist(),
            "peaks": reader.detail.peaks.tolist(),
        }
    return cfg, data[pos:]


def language(data):
    from .english import HELPERS, INITIALS, NOUNS, OBJECTS, REDUCE, VERBS, WEAK
    from .letters import ALPHABET, CODES
    from .spelling import network

    if not data.startswith(b"LEX1"):
        raise ValueError("Compile the pronunciation model first")
    model, rest = network(data)
    return {
        "c": model.emb.embedding_dim,
        "bytes": len(data) - len(rest) - 11,
        "bits": data[6],
        "layout": layout(model, "g"),
        "labels": list(CODES),
        "alphabet": ALPHABET,
        "reduce": REDUCE,
        "verbs": VERBS,
        "nouns": NOUNS,
        "objects": OBJECTS,
        "helpers": HELPERS,
        "weak": sorted(WEAK),
        "initials": sorted(INITIALS),
    }


def build(data, table, name, source, steps=8, temperature=0.58, seed=73):
    return studio([(data, name, source, steps, temperature, seed)], table, name)


def compress(body, bases, meta, index):
    packed = zlib.compress(body, 9)
    if len(body) in bases:
        base, other = bases[len(body)]
        diff = int.from_bytes(body, "little") ^ int.from_bytes(other, "little")
        delta = zlib.compress(diff.to_bytes(len(body), "little"), 9)
        if len(delta) + 16 < len(packed):
            meta["base"] = base
            return delta
    else:
        bases[len(body)] = index, body
    return packed


def studio(models, table, name="Voice playground", settings=None, blind=False):
    import base64
    from html import escape

    def encode(x):
        return base64.b64encode(x).decode()

    g = language(table)
    core = compile_wasm()
    files = {
        "wasm": encode(zlib.compress(core, 9)),
        "table": encode(table),
        "language": g,
        "models": [],
    }
    choices = []
    bases = {}
    for data, label, source, steps, temperature, seed in models:
        meta, body = voice(data)
        meta["sampling"] = {
            "steps": steps,
            "temperature": temperature,
            **(settings or {}).get(label, {}),
        }
        styles = list(meta["profiles"])
        if meta["sampling"].pop("auto", False):
            if not {"neutral", "excited", "curious", "amused", "relieved"}.issubset(styles):
                raise ValueError("Automatic delivery needs expressive voice profiles")
            meta["sampling"]["sentences"] = True
            styles.insert(0, "auto")
        meta["body"] = encode(compress(body, bases, meta, len(choices)))
        files["models"].append(meta)
        weights = sum(abs(k) for _, k in meta["layout"] + g["layout"])
        weights += sum(map(len, meta["profiles"].values()))
        choices.append(
            {
                "name": label,
                "source": source,
                "styles": styles,
                "seed": seed,
                "params": f"{weights:,}",
                "bytes": f"{len(data):,}",
            }
        )
    if not choices:
        raise ValueError("Select a voice")
    script = "\n".join(
        (ROOT / f"{key}.mjs").read_text().replace("export ", "")
        for key in ("engine", "language", "worker")
    )

    def js(x):
        return json.dumps(x, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")

    info = {
        "NAME": escape(name),
        "BLIND": '<a href="compare.html" target="_blank" rel="noopener">Blind test</a>'
        if blind
        else "",
        "CHOICES": js(choices),
        "WORDS": f"{len(table):,}",
        "WASM": f"{len(core):,}",
        "CODE": js(script),
        "BUNDLE": js(files),
    }
    template = (ROOT / "studio.html").read_text()
    for k, v in info.items():
        template = template.replace("{{" + k + "}}", v)
    return template


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("voice", type=Path)
    p.add_argument("language", type=Path)
    p.add_argument("out")
    p.add_argument("--name", default="Darian")
    p.add_argument("--source", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.58)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    doc = build(
        args.voice.read_bytes(),
        args.language.read_bytes(),
        args.name,
        args.source,
        args.steps,
        args.temperature,
        args.seed,
    )
    with open(args.out, "x", encoding="utf-8") as f:
        f.write(doc)
    print(len(doc.encode()))
