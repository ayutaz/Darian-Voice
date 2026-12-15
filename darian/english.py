from pathlib import Path

from .normalize import words
from .spelling import open_table

PUNCT = {q: k + 5 for k, q in enumerate(",.?!;:")}
WEAK = frozenset(
    (
        "a an the of on in to for from by with has have had was were are is am be been as "
        "than that at or and but his her its him he she you your our we it their they them i my can could "
        "would should will shall may might do does if this so there"
    ).split()
)
INITIALS = frozenset("ai uk us usa cpu api tts tv pc id la dna ufo fbi ceo nyc io usb html".split())
HELPERS = "i you we they can could will would may might must should shall to please do did don't didn't let's i'll you'll we'll they'll".split()
OBJECTS = "a an the it this that these those my your our their his her up down".split()
NOUNS = {
    "record": [36, 130, 21, 45, 20],
    "wind": [38, 127, 33, 20],
}
VERBS = {
    "wind": [38, 140, 33, 20],
    "live": [35, 127, 24],
    "lead": [35, 129, 20],
    "close": [21, 35, 142, 28],
    "use": [37, 137, 28],
    "object": [44, 18, 40, 130, 21, 19],
    "present": [17, 36, 48, 28, 130, 33, 19],
    "project": [17, 36, 43, 40, 130, 21, 19],
    "conduct": [21, 53, 33, 20, 132, 21, 19],
    "record": [36, 43, 21, 147, 20],
}
REDUCE = {
    "a": [44],
    "an": [44, 33],
    "the": [26, 43],
    "to": [19, 43],
    "my": [32, 60],
    "your": [37, 71],
    "of": [52, 24],
    "and": [51, 33, 20],
    "are": [66],
    "was": [38, 52, 28],
    "with": [38, 47, 26],
    "for": [23, 67],
    "his": [31, 47, 28],
    "i": [60],
    "you": [37, 57],
    "her": [31, 45],
}


class English:
    def __init__(self, path, guess=None):
        self.lex, self.notice, predict = open_table(Path(path).read_bytes())
        self.guess = guess or predict

    def letters(self, w):
        return b"".join(
            bytes([139]) if c == "a" else self.lex[c]
            for c in w.lower()
            if c in "abcdefghijklmnopqrstuvwxyz"
        )

    def lookup(self, w):
        if w in self.lex:
            return self.lex[w]
        if self.guess:
            candidate = self.guess(w)
            if candidate:
                return candidate
        for suffix in ("'s", "s", "ing", "ed", "ly", "er", "ness", "less", "ment", "able"):
            if not w.endswith(suffix):
                continue
            stem = w[: -len(suffix)]
            for root in [stem, stem + "e", stem[:-1] if stem[-2:] == stem[-1:] * 2 else ""]:
                if len(root) < 2 or root not in self.lex:
                    continue
                a = self.lex[root]
                q = a[-1] % 80
                if suffix.endswith("s") and len(suffix) <= 2:
                    b = (
                        [47, 28]
                        if q in (27, 28, 29, 30, 39, 40)
                        else [27]
                        if q in (17, 19, 21, 23, 25)
                        else [28]
                    )
                elif suffix == "ed":
                    b = (
                        [47, 20]
                        if q in (19, 20)
                        else [19]
                        if q in (17, 21, 23, 25, 27, 29, 39)
                        else [20]
                    )
                else:
                    b = {
                        "ly": [35, 48],
                        "er": [45],
                        "ing": [47, 34],
                        "ness": [33, 43, 27],
                        "less": [35, 43, 27],
                        "ment": [32, 43, 33, 19],
                        "able": [43, 18, 74],
                    }[suffix]
                return a + bytes(b)
        for j in range(len(w) - 3, 2, -1):
            if w[:j] in self.lex and w[j:] in self.lex:
                return self.lex[w[:j]] + self.lex[w[j:]]
        return self.letters(w)

    def pronounce(self, raw, prev, next_word):
        w = raw.lower()
        if raw.isupper() and 1 < len(w) <= 5 and (not any(c in "aeiouy" for c in w) or w in INITIALS):
            return self.letters(w)
        if w == "read" and prev not in {"had", "has", "have", "already", "just"}:
            return bytes([36, 129, 20])
        start = not prev or prev in PUNCT
        if w in VERBS and (prev in HELPERS or (start and next_word in OBJECTS)):
            return bytes(VERBS[w])
        if w in NOUNS:
            return bytes(NOUNS[w])
        v = self.lookup(w)
        if w in WEAK and (next_word or w in {"a", "the", "i"}):
            if w in ("to", "the") and next_word and self.lookup(next_word)[0] % 80 >= 43:
                return bytes([26, 47] if w == "the" else [19, 56])
            return bytes(REDUCE.get(w, [q % 80 for q in v]))
        return v

    def __call__(self, text, finish=True):
        tokens = words(text, finish)
        ids = [1]
        stress = [0]
        for i, raw in enumerate(tokens):
            if raw in PUNCT:
                if ids[-1] != PUNCT[raw]:
                    ids.append(PUNCT[raw])
                    stress.append(0)
                continue
            prev = tokens[i - 1].lower() if i else ""
            nxt = tokens[i + 1].lower() if i + 1 < len(tokens) and tokens[i + 1] not in PUNCT else ""
            if ids[-1] >= 17 and not (
                raw.lower() == "the"
                and prev in ("in", "of", "to", "on", "at", "for", "with", "from", "and")
            ):
                ids.append(3)
                stress.append(0)
            for c in self.pronounce(raw, prev, nxt):
                ids.append(c % 80)
                stress.append(c // 80)
        return ids + [2], stress + [0]
