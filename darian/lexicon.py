import re
import struct
import zlib
from argparse import ArgumentParser
from pathlib import Path

VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
CONSONANTS = "P B T D K G F V TH DH S Z SH ZH HH M N NG L R Y W CH JH".split()
MAP = dict(zip(VOWELS, [53, 51, 52, 55, 63, 60, 50, 58, 59, 47, 49, 62, 61, 56, 57], strict=True))
MAP.update(zip(CONSONANTS, range(17, 41), strict=True))
RHOTIC = {"AA": 66, "AO": 67, "EH": 70, "UH": 71, "IH": 69}
WEAK = {"AH": 43, "ER": 45, "IY": 48}


def convert(seq):
    ids = []
    i = 0
    while i < len(seq):
        q = seq[i]
        stress = int(q[-1]) if q[-1].isdigit() else 0
        base = q.rstrip("012")
        code = MAP[base]
        if not stress:
            code = WEAK.get(base, code)
        a = seq[i + 1] if i + 1 < len(seq) else ""
        b = seq[i + 2] if i + 2 < len(seq) else ""
        if a == "R" and base in RHOTIC and (not b or b in CONSONANTS):
            code = RHOTIC[base]
            i += 1
        elif q == "AH0" and a == "L" and (not b or b in CONSONANTS):
            code = 74
            i += 1
        elif q == "T" and ids and (ids[-1] > 80 or ids[-1] in (45, 58, 66, 67, 68)) and a.endswith("0"):
            code = 41
        if i == 0 and q == "AH0":
            code = 44
        if q == "AO1" and a == "G":
            code = 54
        if q == "ER0" and a and a[-1].isdigit():
            ids.append(45)
            code = 36
        ids.append(code + 80 * stress)
        i += 1
    return bytes(ids)


def english(path):
    lex = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        word, *p = line.partition("#")[0].split()
        if re.fullmatch("[a-z']+", word) and p:
            lex[word] = convert(p)
    return lex


def common(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y, strict=False)) if a != b), min(len(x), len(y)))


def compress(entries, license_text):
    prev = ""
    last = b""
    a, b, c, d = bytearray(), bytearray(), bytearray(), bytearray()
    for word, phones in sorted(entries.items()):
        i = common(word, prev)
        j = common(phones, last)
        a.extend([i, len(word) - i])
        b.extend(word[i:].encode())
        c.extend([j, len(phones) - j])
        d.extend(phones[j:])
        prev, last = word, phones
    header = struct.pack("<III", len(entries), len(b), len(d))
    return zlib.compress(header + a + b + c + d + license_text, 9)


def expand(data):
    raw = zlib.decompress(data)
    n, chars, sounds = struct.unpack_from("<III", raw)
    i = 12 + 2 * n
    j = i + chars
    k = j + 2 * n
    end = k + sounds
    result = {}
    word = ""
    phones = b""
    for r in range(0, 2 * n, 2):
        a, m = raw[12 + r : 14 + r]
        b, h = raw[j + r : j + r + 2]
        word = word[:a] + raw[i : i + m].decode()
        phones = phones[:b] + raw[k : k + h]
        result[word] = phones
        i += m
        k += h
    if i != j or k != end or len(result) != n:
        raise ValueError("Invalid dictionary")
    return result, raw[end:]


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("dictionary", type=Path)
    p.add_argument("out")
    args = p.parse_args()
    entries = english(args.dictionary)
    notice = args.dictionary.with_name("LICENSE").read_bytes()
    payload = compress(entries, notice)
    assert expand(payload) == (entries, notice)
    with open(args.out, "xb") as f:
        f.write(payload)
    print(len(entries), len(payload))
