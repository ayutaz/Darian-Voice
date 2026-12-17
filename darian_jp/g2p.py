"""Command line: show the Japanese frontend output.

    python -m darian_jp.g2p --text "こんにちは、今日はいい天気ですね。"
    python -m darian_jp.g2p --text "東京へ行きます" --backend mecari
    python -m darian_jp.g2p --phonemes "^ k o [ N n i ch i w a $"
"""

import json
from argparse import ArgumentParser

from .frontend.g2p import BACKENDS, g2p
from .frontend.prosody import FEATURE_SETS, describe, encode


def main():
    p = ArgumentParser(prog="python -m darian_jp.g2p")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="Japanese text (kanji, hiragana or katakana)")
    src.add_argument("--phonemes", help="Prosody symbol string")
    p.add_argument("--fset", default="full", choices=FEATURE_SETS)
    p.add_argument("--backend", default="mecari", choices=BACKENDS, help="G2P: Google Mecari (default) or Open JTalk")
    p.add_argument("--json", action="store_true", help="Print JSON")
    p.add_argument("--table", action="store_true", help="Print one row per token")
    a = p.parse_args()
    info = {}
    symbols = a.phonemes
    if a.text is not None:
        symbols, info = g2p(a.text, backend=a.backend)
    tokens, stress, _, _ = encode(symbols, a.fset)
    if a.json:
        print(json.dumps(dict(info, symbols=symbols, tokens=tokens, stress=stress), ensure_ascii=False))
        return
    if info:
        print("normalized:", info["normalized"])
        if info["removed"]:
            print("removed:", "".join(info["removed"]))
    print("symbols:", symbols)
    print("tokens:", " ".join(map(str, tokens)))
    if a.table:
        for row in describe(symbols, a.fset):
            print("{symbol:>5} {id:>3} {pitch:>1} phrase={phrase:>2} mora={mora:>2} nucleus={nucleus}".format(**row))


if __name__ == "__main__":
    main()
