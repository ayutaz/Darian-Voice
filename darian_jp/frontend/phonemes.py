"""Japanese phoneme inventory and its mapping to Darian token IDs.

Darian assigns meaning to token ID ranges, and the Python, C++ and JavaScript
code test those ranges directly (``tok >= 17`` for a phone, ``tok >= 43`` for a
vowel-like phone). The Japanese inventory keeps the same contract, so the
reader, the aligner and the native engines need no language-specific checks:

* 0-16: non-phone symbols, shared with English
  (0 padding, 1 start, 2 end, 3 boundary, 4 audible edge,
  5 pause, 6 statement end, 7 question end, 8 exclamation end)
* 17-42: consonant-like phones (26 slots). Stops keep the English positions
  17-22, because the articulation loss treats ``tok <= 22`` as a stop.
* 43-75: vowel-like phones. Japanese places every mora nucleus here
  (vowels, devoiced vowels, N and cl) and the glides y and w.

Open JTalk phones without a slot are written as two phones: ``ty`` is ``t y``,
``dy`` is ``d y``, ``fy`` is ``f y``, ``kw`` is ``k w`` and ``gw`` is ``g w``.
"""

PAD, START, END, BOUNDARY, EDGE, PAUSE, PERIOD, QUESTION, EXCLAMATION = 0, 1, 2, 3, 4, 5, 6, 7, 8
FIRST_PHONE = 17
FIRST_VOWEL = 43
VOCABULARY = 76

CONSONANTS = {
    "p": 17,
    "b": 18,
    "t": 19,
    "d": 20,
    "k": 21,
    "g": 22,
    "f": 23,
    "v": 24,
    "ts": 25,
    "ky": 26,
    "s": 27,
    "z": 28,
    "sh": 29,
    "gy": 30,
    "h": 31,
    "m": 32,
    "n": 33,
    "ny": 34,
    "hy": 35,
    "ry": 36,
    "by": 37,
    "py": 38,
    "ch": 39,
    "j": 40,
    "r": 41,
    "my": 42,
}
VOWELS = {
    "a": 43,
    "i": 44,
    "u": 45,
    "e": 46,
    "o": 47,
    "A": 48,
    "I": 49,
    "U": 50,
    "E": 51,
    "O": 52,
    "N": 53,
    "cl": 54,
    "y": 55,
    "w": 56,
}
PHONES = {**CONSONANTS, **VOWELS}
SPLIT = {"ty": ("t", "y"), "dy": ("d", "y"), "fy": ("f", "y"), "vy": ("v", "y"), "kw": ("k", "w"), "gw": ("g", "w")}
NUCLEI = frozenset("a i u e o A I U E O N cl".split())
VOICED_VOWELS = frozenset("aiueo")
DEVOICED = frozenset("AIUEO")

# Prosody symbols, compatible with the ESPnet and piper-plus Japanese scheme.
# "!" is an extension that marks an exclamation at the end of a sentence.
MARKS = {"_": PAUSE, "#": BOUNDARY}
ENDINGS = {"$": PERIOD, ".": PERIOD, "?": QUESTION, "!": EXCLAMATION}
PITCH = {"[", "]"}
SYMBOLS = {"^", *MARKS, *ENDINGS, *PITCH, *PHONES, *SPLIT}

NAMES = {v: k for k, v in PHONES.items()}
NAMES.update({PAD: "<pad>", START: "^", END: "<end>", BOUNDARY: "#", EDGE: "<edge>", PAUSE: "_"})
NAMES.update({PERIOD: ".", QUESTION: "?", EXCLAMATION: "!"})


def check_layout():
    """Verify the inventory against the shared ID range contract."""
    for name, i in CONSONANTS.items():
        if not FIRST_PHONE <= i < FIRST_VOWEL:
            raise AssertionError(name)
    for name, i in VOWELS.items():
        if not FIRST_VOWEL <= i < VOCABULARY:
            raise AssertionError(name)
    if len(set(PHONES.values())) != len(PHONES):
        raise AssertionError("Duplicate phone IDs")
    return True
