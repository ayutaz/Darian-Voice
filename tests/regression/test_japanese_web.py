"""The Japanese WebAssembly engine (Node) against Python and the native engine.

Builds a tiny random Japanese voice, compiles it with ``darian_jp.web`` (clang
--target=wasm32, no libc) and runs it in Node through ``darian_jp/web/cli.mjs``.
Needs no trained voice.
"""

import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from darian.features import normalized, restored
from darian.pack import bundle
from darian.reader import make_reader
from darian.vocoder import make_vocoder
from darian_jp.frontend.prosody import encode
from darian_jp.inference.voice import JapaneseVoice
from darian_jp.native_parity import native_noise, peak
from darian_jp.web import compile_engine, compiler
from darian_jp.web.parity import CLI

pytestmark = pytest.mark.skipif(
    not shutil.which("node") or not shutil.which("wasm-ld") or compiler() is None,
    reason="Requires clang with the wasm32 target, wasm-ld and Node",
)

LINES = [
    "^ k o [ N n i ch i w a _ ky o ] o w a # i ] i # t e ] N k i d e s u n e $",
    "^ h o [ N t o o n i ] s o o n a N d e s U k a ?",
]


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    folder = tmp_path_factory.mktemp("jaweb")
    torch.manual_seed(809)
    args = {"c": 32, "model": "nano", "method": "fold"}
    (folder / "args.json").write_text(json.dumps(args))
    (folder / "profiles.json").write_text('{"neutral":[0.1,-0.2,0.05,0,0.3]}')
    r, v = folder / "r", folder / "v"
    torch.save(make_reader(**args).state_dict(), r)
    torch.save(make_vocoder("nano").state_dict(), v)
    path = folder / "tiny-ja.bin"
    path.write_bytes(bundle(r, v, 5))
    (folder / "tiny-ja.json").write_text('{"lang":"ja","fset":"full","g2p":"openjtalk"}')
    wasm = folder / "tiny-ja.wasm"
    compile_engine(path.read_bytes(), wasm, "full")
    return JapaneseVoice.packed(path), wasm, path


def node(wasm, *args, line=None, check=True):
    cmd = ["node", str(CLI), str(wasm), *args]
    if line is not None:
        cmd += ["--phonemes", line]
    return subprocess.run(cmd, capture_output=True, check=check)


def test_reader_and_audio_match_python(voice):
    jv, wasm, _ = voice
    for line in LINES:
        web = json.loads(node(wasm, "--dump-frames", "--seed", "91", line=line).stdout)
        tokens, stress, feat, _ = encode(line, jv.fset)
        assert web["tokens"] == tokens and web["stress"] == stress
        np.testing.assert_allclose(np.array(web["features"], np.float32), feat, rtol=0, atol=1e-6)
        with torch.inference_mode():
            x, lens, _ = jv.reader.inference(
                torch.tensor([tokens]),
                torch.tensor([stress]),
                torch.from_numpy(feat)[None],
                torch.tensor([0]),
                torch.tensor([jv.profiles["neutral"]]).float(),
                variation=0.0,
            )
        assert web["durations"] == lens[0].tolist()
        frames = torch.tensor(web["reader"], dtype=torch.float32)
        torch.testing.assert_close(frames, normalized(x[0, :, :85]), rtol=0, atol=1e-4)
        wave = np.frombuffer(node(wasm, "--raw", "--seed", "91", line=line).stdout, "<i2") / 32767
        assert len(wave) == web["frames"] * 256
        assert np.isfinite(wave).all() and 0.001 < np.abs(wave).max() <= 0.8501
        with torch.inference_mode():
            ref = peak(
                jv.vocoder(
                    restored(frames[None]),
                    native_noise(91, len(wave)),
                    torch.tensor([0.31]),
                    suppress=True,
                )[0]
            )
        assert np.corrcoef(ref.numpy(), wave)[0, 1] > 0.999


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
def test_matches_native(voice, tmp_path):
    from darian_jp.native import build

    _, wasm, path = voice
    exe = build(path.read_bytes(), tmp_path / "tiny-ja", "full")
    for line in LINES:
        web = json.loads(node(wasm, "--dump", "--speed", "1.2", "--pause", "0.5", line=line).stdout)
        cpp = json.loads(
            subprocess.check_output(
                [exe, "--dump", "--speed", "1.2", "--pause", "0.5", "--phonemes", line]
            )
        )
        assert web["tokens"] == cpp["tokens"] and web["durations"] == cpp["durations"]
        np.testing.assert_array_equal(np.float32(web["features"]), np.float32(cpp["features"]))
        a = np.frombuffer(node(wasm, "--raw", line=line).stdout, "<i2").astype(float)
        b = np.frombuffer(subprocess.check_output([exe, "--raw", "--phonemes", line]), "<i2").astype(
            float
        )
        assert len(a) == len(b) and np.corrcoef(a, b)[0, 1] > 0.9999


def test_errors_and_controls(voice):
    _, wasm, _ = voice
    bad = node(wasm, "--dump", line="^ x $", check=False)
    assert bad.returncode == 1 and b"Unknown Japanese prosody symbol: x" in bad.stderr
    assert b"Too many" in node(wasm, "--dump", line="k a " * 400, check=False).stderr
    assert b"Speed" in node(wasm, "--dump", "--speed", "3", line=LINES[0], check=False).stderr

    def frames(*args):
        return json.loads(node(wasm, "--dump", *args, line=LINES[0]).stdout)["frames"]

    assert frames("--speed", "2") < frames() < frames("--speed", "0.5")
    one = node(wasm, "--raw", "--seed", "5", line=LINES[0]).stdout
    assert one == node(wasm, "--raw", "--seed", "5", line=LINES[0]).stdout
    assert one != node(wasm, "--raw", "--seed", "6", line=LINES[0]).stdout


def test_page(voice, tmp_path):
    pytest.importorskip("pyopenjtalk")
    from darian_jp.web import build_page

    _, _, path = voice
    out = tmp_path / "page.html"
    written = build_page([path], out, embed=True)
    assert written == [out]
    html = out.read_text(encoding="utf-8")
    assert "{{" not in html and "class JapaneseEngine" in html and "export " not in html
    start = html.index("const VOICES = ") + len("const VOICES = ")
    voices = json.loads(html[start : html.index(";\n", start)])
    assert voices[0]["name"] == "tiny-ja" and len(voices[0]["sentences"]) == 21
    assert all(s["symbols"].startswith("^ ") for s in voices[0]["sentences"])
    split = build_page([path], tmp_path / "split.html")
    assert [p.name for p in split] == ["split.html", "split.tiny-ja.wasm"]
    assert split[1].read_bytes()[:4] == b"\0asm"
    assert "JSUT で学習した声は非商用" in html
    custom = build_page([path], tmp_path / "pub.html", embed=True, notice='<div id="lic">CC0</div>')
    text = custom[0].read_text(encoding="utf-8")
    assert '<div id="lic">CC0</div>' in text and "JSUT で学習した声は非商用" not in text


def test_publishable_rejects_jsut():
    from darian_jp.web.__main__ import publishable

    assert not publishable({"data": "/workspace/datasets/jsut/work_label"})
    assert not publishable({"data": "x", "labels": "datasets/jsut-label/phoneme.yaml"})
    assert publishable({"data": "/workspace/datasets/irodori_a/work"})


def test_g2p_module_matches_python_mecari():
    """g2p.mjs turns recorded pymecari analyses into the same symbols as the Python frontend."""
    pytest.importorskip("pymecari")
    import shutil
    import subprocess
    import sys

    if not shutil.which("node"):
        pytest.skip("node not found")
    run = subprocess.run(
        [sys.executable, "-m", "darian_jp.web.g2p_parity"], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_page_with_mecari_copies_files(voice, tmp_path):
    pytest.importorskip("pyopenjtalk")
    from darian_jp.web import MECARI_FILES, build_page

    _, _, path = voice
    fake = tmp_path / "mecari_src"
    fake.mkdir()
    for name in MECARI_FILES:
        (fake / name).write_bytes(b"x")
    written = build_page([path], tmp_path / "site" / "index.html", embed=True, mecari=fake)
    assert sorted(p.name for p in written[1:]) == sorted(MECARI_FILES)
    html = written[0].read_text(encoding="utf-8")
    assert "function textToSymbols" in html and "async function loadMecari" in html
    assert 'const MECARI = {"base": "mecari/"}' in html and "{{" not in html
    plain = build_page([path], tmp_path / "plain.html", embed=True)[0].read_text(encoding="utf-8")
    assert "const MECARI = null" in plain and "function textToSymbols" not in plain
