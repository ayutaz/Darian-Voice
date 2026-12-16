"""Experiment: compare the Open JTalk and Mecari G2P backends.

    python -m darian_jp.experiments.g2p_compare --data $DARIAN_DATA --out g2p_compare.json
    python -m darian_jp.experiments.g2p_compare --texts sentences.txt --out g2p_compare.json

Reads ``texts.json`` or ``manifest.jsonl`` of a prepared corpus (or one
sentence per line) and reports, over all sentences: exact match of the full
prosody symbol string, exact match of the phonemes only, phoneme error rate
and prosody-mark error rate (edit distances, Open JTalk as the reference), and
the most frequent differences. Neither backend is ground truth; this measures
how much switching the frontend changes the training inputs.
"""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from ..frontend.g2p import g2p

MARKS = {"^", "$", "?", "!", ".", "_", "#", "[", "]"}


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def load_texts(data=None, texts=None):
    if texts:
        lines = [t.strip() for t in Path(texts).read_text(encoding="utf-8").splitlines() if t.strip()]
        return [t.split("|", 1)[1] if "|" in t else t for t in lines]  # "id|text" lines
    data = Path(data)
    if (data / "manifest.jsonl").is_file():
        rows = [json.loads(x) for x in (data / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x]
        return list(dict.fromkeys(r["text"] for r in rows))
    return list(dict.fromkeys(json.loads((data / "texts.json").read_text(encoding="utf-8")).values()))


def compare(texts):
    totals = Counter()
    examples = []
    for text in texts:
        try:
            a = g2p(text, backend="openjtalk")[0].split()
            b = g2p(text, backend="mecari")[0].split()
        except Exception as error:  # noqa: BLE001
            totals["failed"] += 1
            examples.append({"text": text, "error": str(error)})
            continue
        pa, pb = [x for x in a if x not in MARKS], [x for x in b if x not in MARKS]
        ma, mb = [x for x in a if x in MARKS], [x for x in b if x in MARKS]
        totals["sentences"] += 1
        totals["exact"] += a == b
        totals["phones_exact"] += pa == pb
        totals["phones"] += len(pa)
        totals["phone_edits"] += distance(pa, pb)
        totals["marks"] += len(ma)
        totals["mark_edits"] += distance(ma, mb)
        if pa != pb:
            if len(examples) < 40:
                examples.append({"text": text, "openjtalk": " ".join(a), "mecari": " ".join(b)})
    n = max(1, totals["sentences"])
    return {
        "sentences": totals["sentences"],
        "failed": totals["failed"],
        "exact_match": totals["exact"] / n,
        "phones_exact_match": totals["phones_exact"] / n,
        "phone_error_rate": totals["phone_edits"] / max(1, totals["phones"]),
        "mark_error_rate": totals["mark_edits"] / max(1, totals["marks"]),
        "examples": examples,
    }


def main():
    p = ArgumentParser(prog="python -m darian_jp.experiments.g2p_compare")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="Prepared corpus folder")
    src.add_argument("--texts", help="Text file, one sentence per line")
    p.add_argument("--limit", type=int)
    p.add_argument("--out")
    a = p.parse_args()
    texts = load_texts(a.data, a.texts)[: a.limit or None]
    result = compare(texts)
    summary = {k: v for k, v in result.items() if k != "examples"}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
