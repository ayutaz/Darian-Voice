"""Corpus readers. Each returns records ``{"i", "text", "wav"}``.

* ``jsut``: the JSUT corpus (``<root>/<subset>/transcript_utf8.txt`` and
  ``<root>/<subset>/wav/<id>.wav``).
* ``list``: a generic corpus: a transcript file with ``id|text`` or
  ``id:text`` lines and a folder of WAV or FLAC files. An optional third
  field ``id|text|style`` sets the speaking style (one of
  ``darian.rhythm.STYLES``); records without it are ``neutral``.
"""

from pathlib import Path


def _lines(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip().lstrip("﻿")
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            key, text, *rest = line.split("|")
            yield key.strip(), text.strip(), (rest[0].strip() if rest else None)
        else:
            key, text = line.split(":", 1)
            yield key.strip(), text.strip(), None


def jsut(root, subsets=("basic5000",)):
    root = Path(root)
    out = []
    for subset in subsets:
        folder = root / subset
        for key, text, _ in _lines(folder / "transcript_utf8.txt"):
            out.append({"i": key, "text": text, "wav": str(folder / "wav" / f"{key}.wav"), "subset": subset})
    return out


def listed(transcript, audio):
    audio = Path(audio)
    out = []
    from darian.rhythm import STYLES

    for key, text, style in _lines(transcript):
        if style and style not in STYLES:
            raise ValueError(f"{key}: unknown style {style!r}; use one of {', '.join(STYLES)}")
        for ext in (".wav", ".flac"):
            if (audio / f"{key}{ext}").is_file():
                row = {"i": key, "text": text, "wav": str(audio / f"{key}{ext}")}
                if style:
                    row["style"] = style
                out.append(row)
                break
        else:
            raise FileNotFoundError(audio / f"{key}.wav")
    return out


def read(cfg):
    kind = cfg.get("kind", "jsut")
    if kind == "jsut":
        return jsut(cfg["root"], cfg.get("subsets", ["basic5000"]))
    if kind == "list":
        return listed(cfg["transcript"], cfg["audio"])
    raise ValueError(f"Unknown corpus kind: {kind}")
