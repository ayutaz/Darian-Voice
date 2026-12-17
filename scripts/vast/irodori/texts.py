"""Select the sentences for the synthetic corpus from the Common Voice Japanese text (CC0 1.0).

Downloads two files of common-voice/common-voice at a pinned commit, checks their SHA-256,
keeps sentences of 6-70 characters that are mostly Japanese, removes duplicates and the
fixed evaluation sentences, and writes ``id|text`` lines. Standard library only.

    python3 scripts/vast/irodori/texts.py --out texts.txt [--limit N]
"""

import argparse
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

COMMIT = "b10152c6cbca9d4c7fb88a2ecfd1f826fd41b176"
FILES = {
    "sentence-collector.txt": "964acfaa4c6ed0f968fbeb152300ab800bb30fce5b2e4c234201ffb3a971598b",
    "yumie-text-1.txt": "97e4f3214c4477c3b6402cd719b784b73c8b7c29968b0f37b2bd8290d68f97ae",
}
URL = "https://raw.githubusercontent.com/common-voice/common-voice/{commit}/server/data/ja/{name}"
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
LATIN = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")


def fetch(name, cache):
    path = cache / name
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(commit=COMMIT, name=name), timeout=60) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FILES[name]:
        raise SystemExit(f"sha256 mismatch for {name}: {digest}")
    return path.read_text(encoding="utf-8")


def keep(text):
    n = len(text)
    if not 6 <= n <= 70:
        return False
    if len(JAPANESE.findall(text)) < 0.6 * n:
        return False
    return len(LATIN.findall(text)) <= 4


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default="cache/commonvoice")
    p.add_argument("--eval", default="configs/ja/eval_sentences.jsonl")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=1217)
    a = p.parse_args()
    held = set()
    if Path(a.eval).is_file():
        held = {json.loads(x)["text"] for x in Path(a.eval).read_text(encoding="utf-8").splitlines() if x.strip()}
    seen, rows = set(), []
    for name in FILES:
        for line in fetch(name, Path(a.cache)).splitlines():
            text = unicodedata.normalize("NFKC", line).strip()
            text = text.replace(" ", "") if JAPANESE.search(text) else text
            if not text or text in seen or text in held or not keep(text):
                continue
            seen.add(text)
            rows.append(text)
    random.Random(a.seed).shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    Path(a.out).write_text("".join(f"cv_{i:05d}|{t}\n" for i, t in enumerate(rows)), encoding="utf-8")
    print(f"{len(rows)} sentences, {sum(map(len, rows))} characters -> {a.out}")


if __name__ == "__main__":
    main()
