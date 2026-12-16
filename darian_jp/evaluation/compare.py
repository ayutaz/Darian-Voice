"""Static audio-comparison page generator.

Builds a single self-contained HTML page that lets listeners compare the same
sentences rendered by several systems (vocoders, acoustic models, quantization
levels, sampling steps, references ...). The page offers per-clip playback,
sequential playback, seamless system switching at the same time position,
client-side waveform/spectrogram drawing, a blind MOS-style rating mode and an
A/B preference mode with JSON/CSV export. No external resources are used, so
the page works when opened from ``file://``.

Spec format (dict or JSON file)::

    {
      "title": "...", "notes": "...",
      "systems": [{"id": "pico", "label": "Pico", "group": "vocoder",
                   "size_bytes": 123456, "params": 93087, "rtf": 0.01,
                   "metrics": {"UTMOS": 3.9}, "description": "..."}],
      "items": [{"id": "001", "text": "...",
                 "entries": {"pico": "pico/001.wav"},
                 "metrics": {"pico": {"CER": 0.02}}}]
    }

Relative audio paths are resolved against the spec file's directory (or
``base_dir`` / the current directory for dict input). Unknown keys are kept.

The page data is embedded as one JSON blob in
``<script type="application/json" id="spec">`` so other pages (e.g. a WASM
demo) can reuse the template by injecting their own data.
"""

from __future__ import annotations

import argparse
import base64
import copy
import html
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

__all__ = ["build_page", "spec_from_directory", "load_spec", "validate_spec", "render_html", "main"]

TEMPLATE_PATH = Path(__file__).parent / "templates" / "compare.html"
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")
MIME = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg"}
NUMERIC_SYSTEM_KEYS = ("size_bytes", "params", "rtf")


def natural_key(text) -> tuple:
    """Sort key that orders "item2" before "item10"."""
    parts = re.split(r"(\d+)", str(text))
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in parts if p != "")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_metrics(metrics, where: str) -> None:
    if not isinstance(metrics, dict):
        raise ValueError(f"{where}: 'metrics' must be an object mapping names to values")
    for name, value in metrics.items():
        if not (value is None or _is_number(value) or isinstance(value, str)):
            raise ValueError(f"{where}: metric {name!r} must be a number or a string, got {value!r}")


def validate_spec(spec: dict) -> dict:
    """Validate a spec and return a normalized deep copy (labels, ids as str, defaults)."""
    if not isinstance(spec, dict):
        raise ValueError("spec must be a JSON object")
    spec = copy.deepcopy(spec)
    title = spec.get("title", "Audio comparison")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("spec 'title' must be a non-empty string")
    spec["title"] = title
    notes = spec.get("notes", "")
    if notes is None:
        notes = ""
    if not isinstance(notes, str):
        raise ValueError("spec 'notes' must be a string")
    spec["notes"] = notes

    systems = spec.get("systems")
    if not isinstance(systems, list) or not systems:
        raise ValueError("spec 'systems' must be a non-empty list")
    seen: set[str] = set()
    for i, system in enumerate(systems):
        where = f"systems[{i}]"
        if not isinstance(system, dict):
            raise ValueError(f"{where} must be an object")
        sid = system.get("id")
        if isinstance(sid, int) and not isinstance(sid, bool):
            sid = str(sid)
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"{where}: 'id' must be a non-empty string")
        if sid in seen:
            raise ValueError(f"{where}: duplicate system id {sid!r}")
        seen.add(sid)
        system["id"] = sid
        label = system.get("label", sid)
        if not isinstance(label, str) or not label:
            raise ValueError(f"{where}: 'label' must be a non-empty string")
        system["label"] = label
        for key in ("group", "description"):
            if system.get(key) is not None and not isinstance(system[key], str):
                raise ValueError(f"{where}: {key!r} must be a string")
        for key in NUMERIC_SYSTEM_KEYS:
            if system.get(key) is not None and not _is_number(system[key]):
                raise ValueError(f"{where}: {key!r} must be a number, got {system[key]!r}")
        if system.get("metrics") is not None:
            _check_metrics(system["metrics"], where)

    items = spec.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("spec 'items' must be a non-empty list")
    seen_items: set[str] = set()
    for i, item in enumerate(items):
        where = f"items[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be an object")
        iid = item.get("id")
        if isinstance(iid, int) and not isinstance(iid, bool):
            iid = str(iid)
        if not isinstance(iid, str) or not iid:
            raise ValueError(f"{where}: 'id' must be a non-empty string")
        if iid in seen_items:
            raise ValueError(f"{where}: duplicate item id {iid!r}")
        seen_items.add(iid)
        item["id"] = iid
        where = f"item {iid!r}"
        text = item.get("text", "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError(f"{where}: 'text' must be a string")
        item["text"] = text
        entries = item.get("entries", {})
        if not isinstance(entries, dict):
            raise ValueError(f"{where}: 'entries' must be an object mapping system id to audio path")
        for sid, path in entries.items():
            if sid not in seen:
                raise ValueError(f"{where}: entry for unknown system {sid!r} (known: {sorted(seen)})")
            if not isinstance(path, (str, os.PathLike)) or not str(path):
                raise ValueError(f"{where}: audio path for system {sid!r} must be a non-empty string")
        item["entries"] = {sid: os.fspath(p) for sid, p in entries.items()}
        metrics = item.get("metrics")
        if metrics is not None:
            if not isinstance(metrics, dict):
                raise ValueError(f"{where}: 'metrics' must map system id to an object of metrics")
            for sid, values in metrics.items():
                if sid not in seen:
                    raise ValueError(f"{where}: metrics for unknown system {sid!r}")
                _check_metrics(values, f"{where} system {sid!r}")
    return spec


def load_spec(spec, base_dir=None) -> tuple[dict, Path]:
    """Return (validated spec, directory that relative audio paths are resolved against)."""
    if isinstance(spec, (str, os.PathLike)):
        path = Path(spec)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"spec file {path} is not valid JSON: {exc}") from exc
        base = Path(base_dir) if base_dir is not None else path.resolve().parent
        return validate_spec(data), base
    if isinstance(spec, dict):
        return validate_spec(spec), Path(base_dir) if base_dir is not None else Path.cwd()
    raise ValueError(f"spec must be a dict or a path to a JSON file, got {type(spec).__name__}")


def _safe_name(text: str) -> str:
    name = re.sub(r"[^\w.\-]+", "_", text, flags=re.UNICODE).strip("._")
    return name or "x"


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _url(path: Path, root: Path) -> str:
    return quote(path.relative_to(root).as_posix())


def _json_for_script(data) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/").replace("<!--", "<\\u0021--")


def render_html(page_data: dict) -> str:
    """Fill the template with page data (already containing playable ``src`` URLs)."""
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    values = {
        "TITLE": html.escape(page_data["title"]),
        "NOTES": html.escape(page_data.get("notes", "")),
        "SPEC": _json_for_script(page_data),
    }
    return re.sub(r"@@(TITLE|NOTES|SPEC)@@", lambda m: values[m.group(1)], template)


def build_page(spec, output, embed: bool = False, base_dir=None) -> Path:
    """Write the comparison page and return the path of the HTML file.

    ``output`` ending in ``.html`` writes exactly that file; audio already inside
    its directory tree is referenced relatively, other audio is copied to
    ``<stem>_audio/<system>/<item>.<ext>``. Otherwise ``output`` is a directory
    that receives ``index.html`` and copies under ``audio/<system>/<item>.<ext>``
    (audio already inside that directory is referenced in place). With
    ``embed=True`` audio is inlined as base64 data URIs and nothing is copied.
    """
    data, base = load_spec(spec, base_dir)
    output = Path(output)
    if output.suffix.lower() in (".html", ".htm"):
        html_path = output
        root = output.parent
        audio_dir = root / f"{output.stem}_audio"
    else:
        html_path = output / "index.html"
        root = output
        audio_dir = output / "audio"
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()

    sys_names: dict[str, str] = {}
    for system in data["systems"]:
        name = _safe_name(system["id"])
        while name in sys_names.values():
            name += "_"
        sys_names[system["id"]] = name
    used_targets: set[Path] = set()

    for item in data["items"]:
        entries = {}
        for system in data["systems"]:
            sid = system["id"]
            if sid not in item["entries"]:
                continue
            src = Path(item["entries"][sid]).expanduser()
            if not src.is_absolute():
                src = base / src
            src = src.resolve()
            if not src.is_file():
                raise FileNotFoundError(f"item {item['id']!r}, system {sid!r}: audio file not found: {src}")
            suffix = src.suffix.lower() or ".wav"
            download = f"{_safe_name(item['id'])}_{sys_names[sid]}{suffix}"
            if embed:
                payload = base64.b64encode(src.read_bytes()).decode("ascii")
                url = f"data:{MIME.get(suffix, 'application/octet-stream')};base64,{payload}"
            elif _within(src, root_resolved):
                url = _url(src, root_resolved)
            else:
                target = audio_dir / sys_names[sid] / f"{_safe_name(item['id'])}{suffix}"
                while target in used_targets:
                    target = target.with_name(target.stem + "_" + target.suffix)
                used_targets.add(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                url = _url(target.resolve(), root_resolved)
            entries[sid] = {"src": url, "file": download}
        item["entries"] = entries

    data["generated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data["embedded"] = bool(embed)
    html_path.write_text(render_html(data), encoding="utf-8")
    return html_path


def _read_texts(root: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    jsonl = root / "sentences.jsonl"
    if jsonl.is_file():
        for n, line in enumerate(jsonl.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{jsonl}:{n}: invalid JSON line: {exc}") from exc
            if "id" in row and "text" in row:
                texts[str(row["id"])] = str(row["text"])
    path = root / "texts.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} must map item id to text")
        texts.update({str(k): str(v) for k, v in data.items()})
    return texts


def spec_from_directory(root, title=None, texts=None, metrics=None, systems=None) -> dict:
    """Build a spec from ``<root>/<system>/<item>.wav``.

    Texts come from ``<root>/sentences.jsonl`` / ``<root>/texts.json`` and the
    ``texts`` argument (highest priority). ``<root>/metrics.json`` (or the
    ``metrics`` argument, merged on top) may provide per-system info and
    per-item metrics. ``systems`` restricts and orders the systems.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")

    def audio_files(d: Path) -> dict[str, Path]:
        return {p.stem: p.resolve() for p in d.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES}

    info: dict = {"systems": {}, "items": {}}
    for source in (root / "metrics.json", metrics):
        if source is None:
            continue
        if isinstance(source, Path):
            if not source.is_file():
                continue
            source = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(source, dict):
            raise ValueError("metrics must be an object with optional 'systems' and 'items'")
        for sid, values in (source.get("systems") or {}).items():
            info["systems"].setdefault(sid, {}).update(values)
        for iid, per_sys in (source.get("items") or {}).items():
            for sid, values in per_sys.items():
                info["items"].setdefault(str(iid), {}).setdefault(sid, {}).update(values)

    found = {d.name: audio_files(d) for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")}
    found = {k: v for k, v in found.items() if v}
    if systems is not None:
        missing = [s for s in systems if s not in found]
        if missing:
            raise ValueError(f"systems without audio under {root}: {missing}")
        order = list(systems)
    else:
        listed = [s for s in info["systems"] if s in found]
        order = listed + sorted((s for s in found if s not in listed), key=natural_key)
    if not order:
        raise ValueError(f"no <system>/<item>.wav audio found under {root}")

    all_texts = _read_texts(root)
    all_texts.update({str(k): v for k, v in (texts or {}).items()})

    spec_systems = []
    for sid in order:
        system = {"id": sid, "label": sid}
        system.update(copy.deepcopy(info["systems"].get(sid, {})))
        system["id"] = sid
        spec_systems.append(system)

    item_ids = sorted({stem for sid in order for stem in found[sid]}, key=natural_key)
    items = []
    for iid in item_ids:
        item = {
            "id": iid,
            "text": all_texts.get(iid, ""),
            "entries": {sid: str(found[sid][iid]) for sid in order if iid in found[sid]},
        }
        item_metrics = {s: m for s, m in info["items"].get(iid, {}).items() if s in order}
        if item_metrics:
            item["metrics"] = item_metrics
        items.append(item)
    return {"title": title or root.resolve().name, "notes": "", "systems": spec_systems, "items": items}


def _relative_spec(spec: dict, spec_path: Path) -> dict:
    """Rewrite absolute audio paths relative to the spec file location (when possible)."""
    spec = copy.deepcopy(spec)
    base = spec_path.resolve().parent
    for item in spec["items"]:
        for sid, path in item["entries"].items():
            try:
                item["entries"][sid] = Path(os.path.relpath(path, base)).as_posix()
            except ValueError:  # different drive on Windows
                pass
    return spec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m darian_jp.compare",
        description="Build a static HTML page to compare audio from several TTS systems.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", type=Path, help="JSON spec file")
    source.add_argument("--from-dir", type=Path, metavar="ROOT", help="layout ROOT/<system>/<item>.wav")
    parser.add_argument("--output", type=Path, required=True, help="output directory or .html file")
    parser.add_argument("--embed", action="store_true", help="inline audio as base64 (self-contained page)")
    parser.add_argument("--title", help="page title (overrides the spec)")
    parser.add_argument("--notes", help="notes shown under the title (overrides the spec)")
    parser.add_argument("--systems", help="comma-separated system ids to include, in order (--from-dir)")
    parser.add_argument("--write-spec", type=Path, metavar="PATH", help="also write the spec as JSON")
    args = parser.parse_args(argv)

    try:
        if args.from_dir is not None:
            systems = [s for s in args.systems.split(",") if s] if args.systems else None
            spec = spec_from_directory(args.from_dir, title=args.title, systems=systems)
        else:
            spec, spec_dir = load_spec(args.spec)
            for item in spec["items"]:
                item["entries"] = {
                    sid: str((spec_dir / Path(path).expanduser()).resolve())
                    for sid, path in item["entries"].items()
                }
        if args.title:
            spec["title"] = args.title
        if args.notes is not None:
            spec["notes"] = args.notes
        if args.write_spec is not None:
            args.write_spec.parent.mkdir(parents=True, exist_ok=True)
            out = _relative_spec(spec, args.write_spec)
            args.write_spec.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        path = build_page(spec, args.output, embed=args.embed)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
