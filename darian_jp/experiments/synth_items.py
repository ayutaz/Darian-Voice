"""Synthesize prepared items from their symbols (no G2P) for Experiments B and F.

Reads a JSON list of records with ``i`` and ``symbols`` (``texts.json`` of a
prepared data folder), keeps the ids given by ``--ids`` (a folder of wav files,
e.g. the Experiment A originals, matched by stem) and writes ``<id>.wav`` with
the voice. Driving the voice with the reference symbols keeps G2P errors out of
acoustic comparisons.

CLI::

    python -m darian_jp.experiments.synth_items --model clear-jp.bin \
        --items work/texts.json --ids runs/clear/reconstruct/original --out DIR \
        [--write-items DIR/items.json]
"""

import json
from argparse import ArgumentParser
from pathlib import Path


def select(records, ids):
    by_id = {r["i"]: r for r in records}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError("Items not found: " + ", ".join(missing[:5]))
    return [by_id[i] for i in ids]


def main(argv=None):
    p = ArgumentParser(prog="python -m darian_jp.experiments.synth_items")
    p.add_argument("--model", help="packed voice (.bin); omit to only write --write-items")
    p.add_argument("--items", type=Path, required=True, help="JSON list of records with i and symbols")
    p.add_argument("--ids", type=Path, required=True, help="folder whose wav stems select the items")
    p.add_argument("--out", type=Path)
    p.add_argument("--write-items", type=Path, help="also write the selected records (for quantization --items)")
    p.add_argument("--seed", type=int, default=73)
    a = p.parse_args(argv)
    ids = sorted(f.stem for f in a.ids.glob("*.wav"))
    rows = select(json.loads(a.items.read_text()), ids)
    if a.write_items:
        a.write_items.parent.mkdir(parents=True, exist_ok=True)
        a.write_items.write_text(json.dumps(rows, ensure_ascii=False))
    if a.model:
        from ..inference.voice import JapaneseVoice, write_wav

        voice = JapaneseVoice.open(a.model)
        a.out.mkdir(parents=True, exist_ok=True)
        for r in rows:
            wave, _ = voice.synthesize(phonemes=r["symbols"], seed=a.seed)
            write_wav(a.out / f"{r['i']}.wav", wave)
    print(f"{len(rows)} items" + (f" -> {a.out}" if a.model else ""))


if __name__ == "__main__":
    main()
