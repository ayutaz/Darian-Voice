"""Japanese grapheme-to-phoneme conversion with accent marks.

Text goes through :func:`normalize.clean`, is split into sentences and each
sentence is converted to HTS full-context labels by Open JTalk
(``pyopenjtalk``, or ``pyopenjtalk-plus`` which installs the same module). The
labels become a prosody symbol string (see :mod:`prosody`). Full-context labels
from other sources, such as the manually checked JSUT labels, use the same
conversion through :func:`labels_to_symbols`.
"""

import re

from .normalize import clean, sentences

_P3 = re.compile(r"\-(.*?)\+")
_A1 = re.compile(r"/A:([0-9\-]+)\+")
_A2 = re.compile(r"\+(\d+)\+")
_A3 = re.compile(r"\+(\d+)/")
_F1 = re.compile(r"/F:(\d+)_")
_E3 = re.compile(r"!(\d+)_")


def _num(regex, label):
    m = regex.search(label)
    return int(m.group(1)) if m else -50


def labels_to_symbols(labels):
    """Convert full-context labels of one sentence to prosody symbols.

    The rules match ``pyopenjtalk_g2p_prosody`` in ESPnet: ``#`` marks an
    accent phrase boundary, ``]`` the mora after which pitch falls and ``[`` the
    rise after the first mora. The return value excludes the start and end
    marks; the second value is True for an interrogative ending.
    """
    out = []
    question = False
    n = len(labels)
    for i, lab in enumerate(labels):
        p3 = _P3.search(lab).group(1)
        if p3 == "sil":
            if i == n - 1 and i > 0:
                question = _num(_E3, lab) == 1
            continue
        if p3 == "pau":
            if out and out[-1] != "_":
                out.append("_")
            continue
        out.append(p3)
        a1, a2, a3 = _num(_A1, lab), _num(_A2, lab), _num(_A3, lab)
        f1 = _num(_F1, lab)
        nxt = _num(_A2, labels[i + 1]) if i + 1 < n else -50
        if a3 == 1 and nxt == 1 and p3 in "aeiouAEIOUNcl":
            out.append("#")
        elif a1 == 0 and nxt == a2 + 1 and a2 != f1:
            out.append("]")
        elif a2 == 1 and nxt == 2:
            out.append("[")
    while out and out[-1] in ("_", "#"):
        out.pop()
    return out, question


def _extract(text):
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        import pyopenjtalk  # pyopenjtalk-plus prints an optional-dependency notice on import

    return pyopenjtalk.extract_fullcontext(text)


def g2p(text, extract=_extract):
    """Convert Japanese text to a prosody symbol string.

    Returns ``(symbols, info)`` where ``info`` lists the normalized text, the
    sentences and the characters removed by normalization.
    """
    normalized, removed = clean(text)
    parts = sentences(normalized)
    symbols = ["^"]
    used = []
    for body, mark in parts:
        ending = {"$": "。", "?": "？", "!": "！"}[mark]
        seq, question = labels_to_symbols(extract(body + ending))
        if not any(s not in ("_", "#", "[", "]") for s in seq):
            continue
        if question and mark == "$":
            mark = "?"
        if len(symbols) > 1:
            symbols.append({"$": ".", "?": "?", "!": "!"}[used[-1][1]])
        symbols.extend(seq)
        used.append((body, mark))
    if not used:
        raise ValueError(f"No pronounceable Japanese text: {text!r}")
    symbols.append(used[-1][1])
    return " ".join(symbols), {"normalized": normalized, "sentences": used, "removed": removed}


def kana_to_symbols(text):
    """Convert hiragana or katakana to prosody symbols.

    Open JTalk reads kana directly; accent marks come from its default rules
    for the reading, which may differ from the intended word.
    """
    return g2p(text)


def plain(symbols):
    """Return the phonemes of a prosody string without any marks."""
    marks = {"^", "$", "?", "!", ".", "_", "#", "[", "]"}
    return " ".join(s for s in symbols.split() if s not in marks)
