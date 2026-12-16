import base64
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from darian_jp.evaluation.compare import (
    build_page,
    main,
    natural_key,
    spec_from_directory,
    validate_spec,
)


def _sine(path: Path, freq: float, seconds: float = 0.05, sr: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr, subtype="PCM_16")
    return path


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.spec_text, self.scripts, self.title, self._in = None, [], "", None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self._in = "spec" if attrs.get("id") == "spec" else "script"
        elif tag == "title":
            self._in = "title"

    def handle_endtag(self, tag):
        self._in = None

    def handle_data(self, data):
        if self._in == "spec":
            self.spec_text = (self.spec_text or "") + data
        elif self._in == "script":
            self.scripts.append(data)
        elif self._in == "title":
            self.title += data


def _parse(path: Path):
    text = path.read_text(encoding="utf-8")
    page = _Page()
    page.feed(text)
    return text, page, json.loads(page.spec_text)


@pytest.fixture
def layout(tmp_path):
    root = tmp_path / "layout"
    for sid, freq in (("ref", 220), ("pico", 330), ("clear", 440)):
        for item in ("s1", "s2", "s10"):
            if sid == "clear" and item == "s10":
                continue  # missing entry on purpose
            _sine(root / sid / f"{item}.wav", freq)
    (root / "sentences.jsonl").write_text(
        "\n".join(
            json.dumps({"id": i, "text": t}, ensure_ascii=False)
            for i, t in (("s1", "今日は良い天気です。"), ("s2", "雨が降る</script>"))
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "metrics.json").write_text(
        json.dumps(
            {
                "systems": {
                    "ref": {"label": "Reference", "group": "reference"},
                    "pico": {
                        "label": "Pico",
                        "group": "vocoder",
                        "size_bytes": 123456,
                        "params": 93087,
                        "rtf": 0.012,
                        "metrics": {"UTMOS": 3.5},
                    },
                },
                "items": {"s1": {"pico": {"CER": 0.1}}},
            }
        ),
        encoding="utf-8",
    )
    return root


def test_natural_key_orders_numbers():
    assert sorted(["s10", "s2", "s1"], key=natural_key) == ["s1", "s2", "s10"]


def test_spec_from_directory(layout):
    spec = spec_from_directory(layout, texts={"s10": "ten"})
    assert spec["title"] == "layout"
    assert [s["id"] for s in spec["systems"]] == ["ref", "pico", "clear"]  # metrics.json order first
    pico = spec["systems"][1]
    assert pico["label"] == "Pico" and pico["params"] == 93087 and pico["metrics"] == {"UTMOS": 3.5}
    assert [i["id"] for i in spec["items"]] == ["s1", "s2", "s10"]
    assert spec["items"][0]["text"] == "今日は良い天気です。"
    assert spec["items"][2]["text"] == "ten"
    assert "clear" not in spec["items"][2]["entries"]
    assert spec["items"][0]["metrics"] == {"pico": {"CER": 0.1}}
    only = spec_from_directory(layout, systems=["pico", "ref"], title="T")
    assert [s["id"] for s in only["systems"]] == ["pico", "ref"] and only["title"] == "T"
    with pytest.raises(ValueError, match="nope"):
        spec_from_directory(layout, systems=["nope"])


def test_build_page_directory_copies_and_escapes(layout, tmp_path):
    spec = spec_from_directory(layout, title="Cmp <b>&</b>")
    spec["notes"] = "line1\n<script>alert(1)</script>"
    out = tmp_path / "out"
    html_path = build_page(spec, out)
    assert html_path == out / "index.html"
    text, page, data = _parse(html_path)
    assert "<b>&</b>" not in text and "&lt;b&gt;&amp;&lt;/b&gt;" in text
    assert "<script>alert(1)</script>" not in text
    assert page.title == "Cmp <b>&</b>"
    assert "雨が降る<\\/script>" in text  # "</" escaped inside the JSON blob
    assert data["items"][1]["text"] == "雨が降る</script>"
    entry = data["items"][0]["entries"]["pico"]
    assert entry["src"] == "audio/pico/s1.wav" and (out / entry["src"]).is_file()
    assert "clear" not in data["items"][2]["entries"]
    assert not re.search(r"(src|href)=\"https?://", text)
    assert len(page.scripts) == 1 and "decodeAudioData" in page.scripts[0]


def test_build_page_html_file_references_in_tree_audio(tmp_path):
    inside = _sine(tmp_path / "site" / "wavs" / "a.wav", 300)
    outside = _sine(tmp_path / "elsewhere" / "b.wav", 400)
    spec = {
        "title": "File mode",
        "systems": [{"id": "x", "label": "X"}, {"id": "y", "label": "Y"}],
        "items": [{"id": "1", "text": "t", "entries": {"x": str(inside), "y": "../elsewhere/b.wav"}}],
    }
    spec_file = tmp_path / "site" / "spec.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    html_path = build_page(spec_file, tmp_path / "site" / "page.html")
    assert html_path == tmp_path / "site" / "page.html"
    _, _, data = _parse(html_path)
    entries = data["items"][0]["entries"]
    assert entries["x"]["src"] == "wavs/a.wav"
    assert entries["y"]["src"] == "page_audio/y/1.wav"
    assert (tmp_path / "site" / "page_audio" / "y" / "1.wav").read_bytes() == outside.read_bytes()


def test_build_page_embed(layout, tmp_path):
    out = tmp_path / "embed.html"
    build_page(spec_from_directory(layout), out, embed=True)
    _, _, data = _parse(out)
    src = data["items"][0]["entries"]["ref"]["src"]
    assert src.startswith("data:audio/wav;base64,")
    assert base64.b64decode(src.split(",", 1)[1]) == (layout / "ref" / "s1.wav").read_bytes()
    assert data["embedded"] is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["embed.html", "layout"]  # nothing copied


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda s: s.pop("systems"), "systems"),
        (lambda s: s["systems"].append({"id": "a"}), "duplicate system"),
        (lambda s: s["items"][0]["entries"].update(zzz="x.wav"), "unknown system"),
        (lambda s: s["systems"][0].update(params="many"), "params"),
        (lambda s: s["items"].append({"id": "i1"}), "duplicate item"),
        (lambda s: s["items"][0].update(metrics={"a": {"m": [1]}}), "metric"),
    ],
)
def test_validate_spec_errors(mutate, message):
    spec = {
        "title": "t",
        "systems": [{"id": "a"}],
        "items": [{"id": "i1", "text": "", "entries": {"a": "x.wav"}}],
    }
    mutate(spec)
    with pytest.raises(ValueError, match=message):
        validate_spec(spec)


def test_validate_keeps_unknown_keys_and_defaults():
    spec = validate_spec(
        {"systems": [{"id": "a", "extra": 1}], "items": [{"id": 7, "entries": {}}], "x": True}
    )
    assert spec["x"] is True and spec["systems"][0]["extra"] == 1 and spec["systems"][0]["label"] == "a"
    assert spec["items"][0]["id"] == "7" and spec["items"][0]["text"] == ""


def test_missing_audio_file(tmp_path):
    spec = {
        "title": "t",
        "systems": [{"id": "a"}],
        "items": [{"id": "1", "entries": {"a": "nope.wav"}}],
    }
    with pytest.raises(FileNotFoundError, match="nope.wav"):
        build_page(spec, tmp_path / "o", base_dir=tmp_path)


def test_cli_from_dir_and_spec(layout, tmp_path, capsys):
    spec_path = tmp_path / "specs" / "spec.json"
    assert (
        main(
            [
                "--from-dir",
                str(layout),
                "--output",
                str(tmp_path / "cli"),
                "--title",
                "CLI",
                "--write-spec",
                str(spec_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "cli" / "index.html").is_file()
    assert capsys.readouterr().out.strip().endswith("index.html")
    written = json.loads(spec_path.read_text(encoding="utf-8"))
    assert written["title"] == "CLI"
    assert written["items"][0]["entries"]["ref"] == "../layout/ref/s1.wav"  # relative to the spec file
    assert main(["--spec", str(spec_path), "--output", str(tmp_path / "cli2.html"), "--embed"]) == 0
    _, _, data = _parse(tmp_path / "cli2.html")
    assert data["title"] == "CLI" and data["items"][0]["entries"]["ref"]["src"].startswith("data:")
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path / "x")])
