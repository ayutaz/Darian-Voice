"""Parse Japanese prosody symbol strings into Darian reader inputs.

A prosody string is a space-separated list of symbols::

    ^ k o [ N n i ch i w a _ ky o ] o w a # i [ i t e N k i d e s U n e $

``^`` starts the utterance and one of ``$ ? !`` ends it. ``.``, ``?`` and ``!``
inside the string end a sentence. ``_`` is a pause, ``#`` an accent phrase
boundary, ``[`` a pitch rise and ``]`` the accent nucleus (a pitch fall). The
scheme follows ESPnet and piper-plus, so their phoneme strings can be used as
input without a dictionary.

The same parser serves text input (through :mod:`darian_jp.frontend.g2p`) and
direct phoneme input, so training and inference always build identical
features.
"""

from dataclasses import dataclass, field

import numpy as np

from .phonemes import (
    BOUNDARY,
    DEVOICED,
    END,
    ENDINGS,
    EXCLAMATION,
    FIRST_PHONE,
    MARKS,
    NUCLEI,
    PAUSE,
    PHONES,
    PITCH,
    QUESTION,
    SPLIT,
    START,
    VOICED_VOWELS,
)

FEATURE_SETS = ("phone", "accent", "mora", "full")
NFEAT = 36
GROUPS = {"phone": slice(0, 10), "accent": slice(10, 16), "mora": slice(16, 22), "full": slice(22, 36)}


@dataclass
class Utterance:
    """Token sequence with per-token mora and accent annotations."""

    tokens: list = field(default_factory=list)
    names: list = field(default_factory=list)
    mora: list = field(default_factory=list)  # mora index within the accent phrase, -1 for symbols
    phrase: list = field(default_factory=list)  # accent phrase index, -1 for symbols
    nucleus: list = field(default_factory=list)  # True for the phone that closes a mora
    phrases: list = field(default_factory=list)  # dicts: morae, nucleus, high, sentence, group
    sentences: list = field(default_factory=list)  # ending token of each sentence

    @property
    def symbols(self):
        return " ".join(self.names)


def _tokens(text):
    if isinstance(text, str):
        items = text.split()
    else:
        items = list(text)
    out = []
    for item in items:
        if item in SPLIT:
            out.extend(SPLIT[item])
        elif item in PHONES or item in MARKS or item in ENDINGS or item in PITCH or item == "^":
            out.append(item)
        elif len(item) >= 2 and item[-1] in "yw" and item[:-1] in PHONES:
            out.extend((item[:-1], item[-1]))  # unlisted palatalized or labialized consonant
        elif item in ("sil", "pau"):
            out.append("_" if item == "pau" else item)
        else:
            raise ValueError(f"Unknown Japanese prosody symbol: {item!r}")
    return [x for x in out if x != "sil"]


def parse(text):
    """Parse a prosody symbol string into an :class:`Utterance`."""
    items = _tokens(text)
    if items and items[0] == "^":
        items = items[1:]
    if not items or items[-1] not in ENDINGS:
        items.append("$")
    u = Utterance()
    u.tokens.append(START)
    u.names.append("^")
    for key in ("mora", "phrase", "nucleus"):
        getattr(u, key).append(-1 if key != "nucleus" else False)

    phrase = None
    group = 0
    sentence = 0
    pending = []  # consonant indices waiting for their nucleus

    def open_phrase():
        nonlocal phrase
        if phrase is None:
            phrase = {"morae": 0, "nucleus": 0, "rise": 0, "marks": [], "sentence": sentence, "group": group}
            u.phrases.append(phrase)
        return phrase

    def close_phrase():
        nonlocal phrase
        phrase = None

    def symbol(token, name):
        u.tokens.append(token)
        u.names.append(name)
        u.mora.append(-1)
        u.phrase.append(-1)
        u.nucleus.append(False)

    for k, item in enumerate(items):
        last = k == len(items) - 1
        if item in PITCH:
            p = open_phrase()
            p["marks"].append((item, p["morae"]))
            u.names.append(item)
            continue
        if item == "#":
            close_phrase()
            symbol(BOUNDARY, "#")
            continue
        if item == "_":
            close_phrase()
            group += 1
            symbol(PAUSE, "_")
            continue
        if item in ENDINGS:
            close_phrase()
            u.sentences.append(ENDINGS[item])
            symbol(ENDINGS[item], "." if item == "$" else item)
            if not last:
                sentence += 1
                group += 1
            continue
        p = open_phrase()
        idx = len(u.tokens)
        u.tokens.append(PHONES[item])
        u.names.append(item)
        u.phrase.append(len(u.phrases) - 1)
        if item in NUCLEI:
            u.mora.append(p["morae"])
            u.nucleus.append(True)
            for j in pending:
                u.mora[j] = p["morae"]
            pending.clear()
            p["morae"] += 1
        else:
            u.mora.append(-1)
            u.nucleus.append(False)
            pending.append(idx)
    # A consonant without a following nucleus joins the last mora of its phrase.
    for j in pending:
        u.mora[j] = max(0, u.phrases[u.phrase[j]]["morae"] - 1)
    u.tokens.append(END)
    u.names.append("</s>")
    u.mora.append(-1)
    u.phrase.append(-1)
    u.nucleus.append(False)
    for p in u.phrases:
        _pitch(p)
    return u


def _pitch(p):
    """Resolve the high/low pitch of each mora from the rise and fall marks.

    A mark at position m sits after m complete morae. Tokyo Japanese starts a
    phrase low unless the accent nucleus is on the first mora.
    """
    n = p["morae"]
    marks = p["marks"]
    falls = [m for kind, m in marks if kind == "]" and m > 0]
    rises = [m for kind, m in marks if kind == "["]
    p["nucleus"] = falls[0] if falls else 0  # mora number (1-based) of the nucleus, 0 for flat
    p["rise"] = rises[0] if rises else 0
    level = 1 if marks and marks[0][0] == "]" else 0
    high = []
    events = sorted(marks, key=lambda x: x[1])
    e = 0
    for m in range(n):
        while e < len(events) and events[e][1] <= m:
            level = 1 if events[e][0] == "[" else 0
            e += 1
        high.append(level)
    p["high"] = high


def _distance(marks, j):
    if not len(marks):
        return np.full(len(j), 1e3), np.full(len(j), 1e3)
    left = marks[(np.searchsorted(marks, j, side="right") - 1).clip(min=0)]
    right = marks[np.searchsorted(marks, j, side="left").clip(max=len(marks) - 1)]
    return np.where(left <= j, j - left, 1e3), np.where(right >= j, right - j, 1e3)


def encode(text, fset="full"):
    """Return ``(tokens, stress, features, utterance)`` for a prosody string.

    ``fset`` selects the feature groups for ablations: ``phone`` keeps only the
    phone class flags, ``accent`` adds high/low pitch, ``mora`` adds mora
    positions and ``full`` adds accent phrase and sentence context. Disabled
    groups are zero, so every set has the same width as the English
    descriptors and the same model shape.
    """
    if fset not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {fset}")
    u = parse(text) if not isinstance(text, Utterance) else text
    n = len(u.tokens)
    t = np.asarray(u.tokens)
    names = [x for x in u.names if x not in PITCH]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    stress = np.zeros(n, dtype=np.int64)
    phone = t >= FIRST_PHONE
    question = u.sentences and u.sentences[-1] == QUESTION
    exclaim = u.sentences and u.sentences[-1] == EXCLAMATION
    j = np.arange(n)

    f[:, 0] = phone
    f[:, 1] = u.nucleus
    f[:, 2] = [x in VOICED_VOWELS for x in names]
    f[:, 3] = [x in DEVOICED for x in names]
    f[:, 4] = [x == "N" for x in names]
    f[:, 5] = [x == "cl" for x in names]
    f[:, 6] = t == PAUSE
    f[:, 7] = t == BOUNDARY
    f[:, 8] = (t >= 6) & (t <= 8)
    f[:, 9] = (t == START) | (t == END)

    count = len(u.phrases)
    for i in range(n):
        q = u.phrase[i]
        if q < 0:
            continue
        p = u.phrases[q]
        m = u.mora[i]
        total = max(1, p["morae"])
        high = p["high"]
        h = high[m] if m < len(high) else 0
        stress[i] = 1 if h else 2
        f[i, 10] = h
        f[i, 11] = p["nucleus"] == m + 1
        f[i, 12] = p["rise"] == m and m > 0
        f[i, 13] = p["nucleus"] == 0
        f[i, 14] = high[m + 1] if m + 1 < len(high) else 0
        f[i, 15] = high[m - 1] if m > 0 else 0
        f[i, 16] = (m + 0.5) / total
        f[i, 17] = (total - m - 0.5) / total
        f[i, 18] = np.log1p(total) / 3
        f[i, 19] = np.exp(-0.45 * m)
        f[i, 20] = np.exp(-0.45 * (total - 1 - m))
        f[i, 21] = not u.nucleus[i]
        sentence = [x for x in u.phrases if x["sentence"] == p["sentence"]]
        group = [x for x in u.phrases if x["group"] == p["group"]]
        f[i, 22] = (q + 0.5) / count
        f[i, 23] = (count - q - 0.5) / count
        f[i, 24] = np.tanh((m + 1 - p["nucleus"]) / 3) if p["nucleus"] else 0
        f[i, 25] = p["nucleus"] / total
        f[i, 26] = question
        f[i, 27] = exclaim
        place = next(k for k, x in enumerate(group) if x is p)
        f[i, 28] = (place + 0.5) / len(group)
        f[i, 29] = np.log1p(sum(x["morae"] for x in group)) / 4
        f[i, 33] = sentence[0] is p
        f[i, 34] = sentence[-1] is p
    edges = np.flatnonzero((t == PAUSE) | (t == START) | (t == END) | ((t >= 6) & (t <= 8)))
    a, b = _distance(edges, j)
    f[:, 30] = np.exp(-a * 0.08)
    f[:, 31] = np.exp(-b * 0.08)
    ends = np.flatnonzero(((t >= 6) & (t <= 8)) | (t == END))
    f[:, 32] = np.exp(-_distance(ends, j)[1] * 0.45)
    f[:, 35] = (j + 0.5) / n

    keep = FEATURE_SETS.index(fset)
    for name in FEATURE_SETS[keep + 1 :]:
        f[:, GROUPS[name]] = 0
    if keep < FEATURE_SETS.index("accent"):
        stress[:] = 0
    return t.tolist(), stress.tolist(), f, u


def describe(text, fset="full"):
    """Return a readable table of tokens, pitch and mora positions."""
    tokens, stress, f, u = encode(text, fset)
    names = [x for x in u.names if x not in PITCH]
    rows = []
    for i, (tok, s) in enumerate(zip(tokens, stress, strict=True)):
        rows.append(
            {
                "symbol": names[i],
                "id": tok,
                "pitch": {0: "", 1: "H", 2: "L"}[s],
                "phrase": u.phrase[i],
                "mora": u.mora[i],
                "nucleus": bool(f[i, 11]),
            }
        )
    return rows
