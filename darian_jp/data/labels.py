"""Manually checked prosody symbols (jsut-label ``e2e_symbol/phoneme.yaml``).

jsut-label (CC-BY-SA 4.0) gives, for every JSUT BASIC5000 utterance, the
phonemes and accent marks checked by hand, in the same ESPnet style as
:func:`darian_jp.frontend.g2p.g2p` but separated by ``-`` and without vowel
devoicing. Training on them removes G2P errors from the training inputs; at
inference a G2P backend still reads arbitrary text (see ``devoice``).
"""

from pathlib import Path

DEVOICED = {"A": "a", "I": "i", "U": "u", "E": "e", "O": "o"}


def load(path):
    """``{utterance id: symbol string}`` in this package's format."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        symbols = value.strip().split("-")
        # "... ? $" ends a question; this package ends it with "?" alone.
        if len(symbols) > 2 and symbols[-1] == "$" and symbols[-2] == "?":
            symbols = symbols[:-1]
        out[key.strip()] = " ".join(symbols)
    return out


def voiced(symbols):
    """Replace devoiced vowels with voiced ones (for voices trained on labels)."""
    return " ".join(DEVOICED.get(x, x) for x in symbols.split())
