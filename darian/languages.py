"""Language dispatch for training records.

Records without a ``lang`` field are English and use the original code paths.
Other languages provide their own phoneme descriptors and aligner labels through
an extension package (for Japanese: ``darian_jp``). The token ID layout contract
is shared by every language: 0-16 are non-phone symbols, 17-42 are consonant-like
phones and 43-75 are vowel-like (syllabic) phones.
"""

from importlib import import_module

ENGLISH = "en"
PACKAGES = {"ja": "darian_jp.frontend.features"}


def language(record):
    return record.get("lang", ENGLISH) if isinstance(record, dict) else ENGLISH


def _module(lang):
    if lang not in PACKAGES:
        raise ValueError(f"Unsupported language: {lang}")
    return import_module(PACKAGES[lang])


def features(record):
    """Return the per-token descriptor matrix (tokens x NFEAT) for a record."""
    lang = language(record)
    if lang == ENGLISH:
        from .rhythm import descriptors

        return descriptors(record["tokens"], record["stress"])
    return _module(lang).record_descriptors(record)


def text_key(record):
    """Return the normalized text used to keep each sentence in one split."""
    import re

    if language(record) == ENGLISH:
        return re.sub("[^a-z0-9]", "", record["text"].lower())
    return re.sub(r"[\W_]", "", record["text"].lower())
