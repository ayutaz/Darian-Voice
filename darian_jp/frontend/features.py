"""Descriptors for Japanese training records.

``darian.languages`` calls :func:`record_descriptors` for records whose
``lang`` is ``ja``. A record carries its prosody symbols and its feature set,
so the descriptors always match the tokens and stress written at preparation.
"""

import torch

from .prosody import encode


def record_descriptors(record):
    tokens, stress, f, _ = encode(record["symbols"], record.get("fset", "full"))
    if tokens != list(record["tokens"]) or stress != list(record["stress"]):
        raise ValueError(f"Prosody symbols do not match the tokens of {record.get('i')}")
    return torch.from_numpy(f)


def record(symbols, fset="full", **fields):
    """Build the Japanese fields of a manifest record from prosody symbols."""
    tokens, stress, _, _ = encode(symbols, fset)
    return dict(fields, lang="ja", symbols=symbols, fset=fset, tokens=tokens, stress=stress)
