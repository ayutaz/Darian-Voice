"""Japanese text normalization before G2P.

Open JTalk already reads kanji, kana, digits, dates and most symbols. This step
handles what it reads poorly or inconsistently: full-width forms, digit group
separators, decimal points, common units, sentence splitting and characters
that cannot be pronounced (emoji, control characters). Removed characters are
reported so callers can log them.
"""

import re
import unicodedata

SENTENCE_END = "。．！!？?\n"
# Replaced before NFKC, which would turn these into ambiguous ASCII ("m2", "1⁄2").
PRE = {
    "km²": "平方キロメートル",
    "cm²": "平方センチメートル",
    "m²": "平方メートル",
    "m³": "立方メートル",
    "½": "2分の1",
    "⅓": "3分の1",
    "¼": "4分の1",
    "¾": "4分の3",
}
# An ASCII period ends a sentence only after a non-ASCII character and before
# whitespace or the end of the text, so "v1.2.3", "e.g." and "3.5" stay intact.
_PERIOD = re.compile(r"(?<=[^\x00-\x7f])\.(?=\s|$)")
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
_DECIMAL = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?![.\d])")
_CURRENCY = re.compile(r"[¥￥]\s*([\d,]+)")
_DOLLAR = re.compile(r"\$\s*([\d,.]+)")
_TIME = re.compile(r"(\d{1,2}):(\d{2})")
_KEEP = {"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "No", "Zs"}
_PUNCT = set("、。，．,.！!？?・「」『』（）()[]【】〜~ー―‐-…:：;；\"'“”‘’")


def _decimal(m):
    digits = "".join("ゼロ" if c == "0" else c for c in m.group(2))
    return f"{m.group(1)}点{digits}"


def _clock(m):
    hour, minute = int(m.group(1)), int(m.group(2))
    return f"{hour}時" if minute == 0 else f"{hour}時{minute}分"


def clean(text):
    """Return ``(text, removed)``: normalized text and the dropped characters.

    Line breaks are kept; :func:`sentences` treats them as sentence ends.
    """
    for k in sorted(PRE, key=len, reverse=True):
        text = text.replace(k, PRE[k])
    text = unicodedata.normalize("NFKC", text).replace("\r", "\n")
    text = text.replace("　", " ")
    text = _PERIOD.sub("。", text)
    text = _CURRENCY.sub(lambda m: m.group(1) + "円", text)
    text = _DOLLAR.sub(lambda m: m.group(1) + "ドル", text)
    text = _SEPARATOR.sub("", text)
    text = _TIME.sub(_clock, text)
    text = _UNIT.sub(lambda m: UNITS[m.group(1)], text)
    text = _DECIMAL.sub(_decimal, text)
    removed = []
    out = []
    for c in text:
        if c == "\n" or c in _PUNCT or unicodedata.category(c) in _KEEP or c in "+=&#@*/<>":
            out.append(c)
        else:
            removed.append(c)
    text = re.sub(r"[ \t]+", " ", "".join(out))
    text = re.sub(r" *\n[\s]*", "\n", text).strip()
    return text, removed


def sentences(text):
    """Split normalized text into ``(sentence, ending)`` pairs; line breaks end sentences.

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
