import json
import re
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from .dataset import signal
from .features import extract
from .languages import text_key
from .say import frontend


def manifest(root, phones):
    seen = {}
    records = []
    keys = set()
    for line in (root / "manifest.jsonl").read_text().splitlines():
        d = json.loads(line)
        key = str(d["i"])
        if key in keys or not re.fullmatch(r"[\w-]+", key):
            raise ValueError(key)
        keys.add(key)
        seq = text_key(d)
        if not seq or seen.setdefault(seq, d["split"]) != d["split"]:
            raise ValueError("Split overlap or empty text")
        if "tokens" not in d:
            d["tokens"], d["stress"] = phones(d["text"], False)
        records.append(d)
    return records


def prepare(root, phones):
    data = manifest(root, phones)
    folder = root / "cond"
    folder.mkdir(exist_ok=True)
    (root / "texts.json").write_text(json.dumps(data))
    for i, d in enumerate(data):
        if d["split"] not in ("train", "dev"):
            continue
        key = str(d["i"])
        dest = folder / f"{key}.npy"
        wave = signal(root / "audio" / f"{key}.flac")
        z = extract(wave).numpy().astype(np.float16)
        if not np.isfinite(z).all():
            raise ValueError(key)
        with dest.with_suffix(".tmp").open("wb") as f:
            np.save(f, z)
        dest.with_suffix(".tmp").replace(dest)
        if i % 250 == 0:
            print(i, len(data), flush=True)
    if all("dur" in d for d in data if d["split"] in ("train", "dev")):
        items = [dict(d, frames=sum(d["dur"])) for d in data if d["split"] in ("train", "dev")]
        (root / "items.json").write_text(json.dumps(items))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dictionary")
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare(args.root, frontend(args.dictionary))
