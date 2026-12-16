"""Japanese text normalization before G2P.

Open JTalk already reads kanji, kana, digits, dates and most symbols. This step
handles what it reads poorly or inconsistently: full-width forms, digit group
separators, decimal points, common units, sentence splitting and characters
that cannot be pronounced (emoji, control characters). Removed characters are
reported so callers can log them.
"""

import re
import unicodedata

SENTENCE_END = "。．.！!？?"
UNITS = {
    "km/h": "キロメートル毎時",
    "km": "キロメートル",
    "cm": "センチメートル",
    "mm": "ミリメートル",
    "kg": "キログラム",
    "mg": "ミリグラム",
    "ml": "ミリリットル",
    "mL": "ミリリットル",
    "GB": "ギガバイト",
    "MB": "メガバイト",
    "KB": "キロバイト",
    "kB": "キロバイト",
    "TB": "テラバイト",
    "GHz": "ギガヘルツ",
    "MHz": "メガヘルツ",
    "kHz": "キロヘルツ",
    "Hz": "ヘルツ",
    "%": "パーセント",
    "℃": "度",
    "°C": "度",
    "m": "メートル",
    "g": "グラム",
    "L": "リットル",
}
_UNIT = re.compile(
    r"(?<=\d)\s*(" + "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + r")(?![A-Za-z])"
)
_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DECIMAL = re.compile(r"(\d)\.(\d+)")
_CURRENCY = re.compile(r"[¥￥]\s*([\d,]+)")
_DOLLAR = re.compile(r"\$\s*([\d,.]+)")
_TIME = re.compile(r"(\d{1,2}):(\d{2})")
_KEEP = {"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "No", "Zs"}
_PUNCT = set("、。，．,.！!？?・「」『』（）()[]【】〜~ー―‐-…:：;；\"'“”‘’")


def _decimal(m):
    digits = "".join("ゼロ" if c == "0" else c for c in m.group(2))
    return f"{m.group(1)}点{digits}"


def clean(text):
    """Return ``(text, removed)``: normalized text and the dropped characters."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("　", " ")
    text = _CURRENCY.sub(lambda m: m.group(1) + "円", text)
    text = _DOLLAR.sub(lambda m: m.group(1) + "ドル", text)
    text = _SEPARATOR.sub("", text)
    text = _TIME.sub(lambda m: f"{int(m.group(1))}時{int(m.group(2))}分", text)
    text = _UNIT.sub(lambda m: UNITS[m.group(1)], text)
    text = _DECIMAL.sub(_decimal, text)
    removed = []
    out = []
    for c in text:
        if c in _PUNCT or unicodedata.category(c) in _KEEP or c in "+=&#@*/<>":
            out.append(c)
        else:
            removed.append(c)
    text = re.sub(r"\s+", " ", "".join(out)).strip()
    return text, removed


def sentences(text):
    """Split normalized text into ``(sentence, ending)`` pairs.

    ``ending`` is one of ``$``, ``?`` or ``!``.
    """
    parts = []
    buf = []
    for c in text:
        if c in SENTENCE_END:
            body = "".join(buf).strip()
            mark = "?" if c in "？?" else "!" if c in "！!" else "$"
            if body:
                parts.append((body, mark))
            elif parts and mark != "$":
                parts[-1] = (parts[-1][0], mark)
            buf = []
        else:
            buf.append(c)
    body = "".join(buf).strip()
    if body:
        parts.append((body, "$"))
    return parts
