"""YAML configuration with environment variable expansion.

Values may contain ``${NAME}`` or ``${NAME:-default}``. Paths stay relative to
the current directory unless they are absolute.
"""

import os
import re
from pathlib import Path

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(value):
    if isinstance(value, str):
        def sub(m):
            got = os.environ.get(m.group(1))
            return got if got not in (None, "") else (m.group(2) or "")

        return _VAR.sub(sub, value)
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    return value


def load(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("extends", None)
    if base:
        parent = load(path.parent / base)
        raw = merge(parent, raw)
    cfg = expand(raw)
    cfg.setdefault("name", path.stem)
    cfg["_path"] = str(path)
    return cfg


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
