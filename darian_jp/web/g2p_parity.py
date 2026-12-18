"""Check that darian_jp/web/g2p.mjs gives the same symbols as the Python Mecari path.

Runs ``darian_jp.frontend.g2p.g2p(text, backend="mecari")`` on each sentence while
recording every pymecari analysis, then has Node convert the same analyses with
g2p.mjs and compares the symbol strings. Mecari itself is not run in JavaScript
here; this checks normalization, sentence splitting and the prosody conversion.

    python -m darian_jp.web.g2p_parity [--texts id|text file] [--limit N] [--out report.json]
        [--wasm artifacts/web/mecari]

With ``--wasm`` it also runs Google Mecari's WebAssembly build in Node
(mecari_parity.mjs) and compares its symbols with the Python ones.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = Path("configs/ja/eval_sentences.jsonl")
EDGE = [
    "今日は2026年12月18日です。",
    "価格は¥1,980、送料は$12.50です。",
    "気温は-3.5℃、湿度は45%でした。",
    "会議は9:00から10:30まで。",
    "容量は128GB、速度は2.4GHzです。",
    "本当？それとも冗談！",
    "えっ、そうなの？？",
    "CPUとGPUの違いは何ですか?",
    "ファイルをダウンロードしてください。",
    "東京スカイツリーの高さは634mです。",
    "ヴァイオリンとヴィオラ、どっちが好き？",
    "あ",
    "「はい」と彼は言った。",
    "1行目\n2行目",
    "スマホ📱を忘れた…",
    "ぎゃあぎゃあ騒ぐな。",
]


class Recorder:
    def __init__(self, analyzer):
        self.analyzer, self.seen = analyzer, {}

    def analyze(self, text):
        result = self.analyzer.analyze(text)
        self.seen[text] = {
            "text": result.text,
            "hasPitchAccent": bool(result.has_pitch_accent),
            "tokens": [
                {"parts": [
                    {"pron": p.pron, "isSpecial": p.is_special, "hasAccent": p.has_accent,
                     "phraseStart": p.phrase_start, "accentType": p.accent_type or 0}
                    for p in t.pron_parts
                ]}
                for t in result.tokens
            ],
        }  # fmt: skip
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texts", type=Path, help="extra sentences, id|text per line")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path)
    p.add_argument("--wasm", type=Path, help="folder from scripts/local/fetch_mecari_web.sh")
    a = p.parse_args()

    import pymecari

    from ..frontend import g2p as g2p_module

    texts = [json.loads(x)["text"] for x in EVAL.read_text(encoding="utf-8").splitlines() if x.strip()]
    texts += EDGE
    if a.texts:
        extra = [
            x.split("|", 1)[1] for x in a.texts.read_text(encoding="utf-8").splitlines() if "|" in x
        ]
        texts += extra[: a.limit] if a.limit else extra
    recorder = Recorder(pymecari.Analyzer("prons_pitch"))
    g2p_module._ANALYZER[:] = [recorder]
    cases = []
    for text in texts:
        try:
            symbols, _ = g2p_module.g2p(text, backend="mecari")
        except ValueError:
            symbols = None
        cases.append({"text": text, "expected": symbols})
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "fixture.json"
        fixture.write_text(json.dumps({"cases": cases, "analyses": recorder.seen}, ensure_ascii=False))
        run = subprocess.run(
            ["node", str(HERE / "g2p_parity.mjs"), str(fixture)],
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(run.stdout)
        if a.wasm:
            names = Path(tmp) / "texts.json"
            names.write_text(json.dumps([c["text"] for c in cases], ensure_ascii=False))
            wasm = subprocess.run(
                ["node", str(HERE / "mecari_parity.mjs"), str(a.wasm), str(names)],
                capture_output=True,
                text=True,
                check=True,
            )
            got = json.loads(wasm.stdout)
            diff = [
                {
                    "text": c["text"],
                    "python": c["expected"],
                    "wasm": r["symbols"],
                    "error": r.get("error"),
                }
                for c, r in zip(cases, got["results"], strict=True)
                if c["expected"] != r["symbols"]
            ]
            report["wasm"] = {
                "load_ms": got["load_ms"],
                "g2p_ms": got["g2p_ms"],
                "same": len(cases) - len(diff),
            }
            report["mismatches"] += [dict(d, source="wasm") for d in diff]
    print(json.dumps({k: v for k, v in report.items() if k != "mismatches"}, ensure_ascii=False))
    for m in report["mismatches"][:10]:
        print(json.dumps(m, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    raise SystemExit(1 if report["mismatches"] else 0)


if __name__ == "__main__":
    main()
