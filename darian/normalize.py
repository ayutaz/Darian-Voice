import re
import unicodedata

SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def number(n):
    if n < 20:
        return SMALL[n]
    if n < 100:
        q, r = divmod(n, 10)
        return TENS[q] + (" " + SMALL[r] if r else "")
    if n >= 10**15:
        return " ".join(SMALL[int(d)] for d in str(n))
    for d, name in [
        (10**12, "trillion"),
        (10**9, "billion"),
        (10**6, "million"),
        (1000, "thousand"),
        (100, "hundred"),
    ]:
        if n >= d:
            q, r = divmod(n, d)
            return number(q) + " " + name + (" " + number(r) if r else "")


def numeric(match):
    raw = match[0].replace(",", "").lower()
    if raw.startswith("$"):
        dollars, _, cents = raw[1:].partition(".")
        n = int(dollars)
        m = int((cents + "00")[:2])
        a = number(n) + (" dollar" if n == 1 else " dollars")
        b = number(m) + (" cent" if m == 1 else " cents")
        return a if not m else b if not n else a + " and " + b
    if ":" in raw:
        h, m = raw.split(":")
        return number(int(h)) + (
            " o'clock" if m == "00" else (" oh " if m.startswith("0") else " ") + number(int(m))
        )
    if "." in raw:
        first, second = raw.split(".")
        return number(int(first)) + " point " + " ".join(SMALL[int(d)] for d in second)
    if raw[-1].isalpha():
        parts = number(int(raw[:-2])).split()
        last = parts[-1]
        parts[-1] = {
            "one": "first",
            "two": "second",
            "three": "third",
            "five": "fifth",
            "eight": "eighth",
            "nine": "ninth",
            "twelve": "twelfth",
        }.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
        return " ".join(parts)
    if raw.startswith("0") and len(raw) > 1:
        return " ".join(SMALL[int(d)] for d in raw)
    n = int(raw)
    if 1100 <= n <= 1999 or 2010 <= n < 2100:
        q, r = divmod(n, 100)
        return number(q) + (" hundred" if not r else (" oh " if r < 10 else " ") + number(r))
    return number(n)


def words(text, finish=True):
    s = text.translate(
        str.maketrans(
            {
                "’": "'",
                "‘": "'",
                "—": ",",
                "–": ",",
                "…": ".",
                "&": " and ",
                "%": " percent ",
                "+": " plus ",
            }
        )
    )
    s = re.sub(r"(?<![\w.])\.(?=\d)", "0.", s)
    s = re.sub(r"(?<!\w)[−-](?=\$?\d)", " minus ", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    titles = {
        "mr": "mister",
        "mrs": "missus",
        "dr": "doctor",
        "st": "saint",
        "ms": "miz",
        "jr": "junior",
        "sr": "senior",
        "prof": "professor",
    }
    s = re.sub(
        r"\b(mrs?|dr|ms|jr|sr|prof|st)\.", lambda m: titles[m[1].lower()] + " ", s, flags=re.IGNORECASE
    )
    s = re.sub(
        r"\b(?:[A-Za-z]\.){2,}",
        lambda m: " ".join("ay" if c.lower() == "a" else c for c in m[0][::2]) + " ",
        s,
    )
    s = re.sub(
        r"(?<=\d)\s*([ap])m\b",
        lambda m: " ay m" if m[1].lower() == "a" else " p m",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\d{1,2}:[0-5]\d|\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+(?:\.\d+|(?:st|nd|rd|th)\b)?",
        lambda m: " " + numeric(m) + " ",
        s,
        flags=re.IGNORECASE,
    )
    tokens = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)*|[,.;:?!]", s)
    if not any(t[0].isalpha() for t in tokens):
        raise ValueError("No words")
    if finish and tokens[-1][0].isalpha():
        tokens.append(".")
    return tokens


def sentences(text):
    part = []
    for w in words(text):
        if w[0].isalpha() or part:
            part.append(w)
        if part and w in ".?!":
            yield " ".join(part)
            part = []
    if part:
        yield " ".join(part)
