"""The native Japanese engine against Python inference.

Builds a tiny random Japanese voice, compiles it with ``darian_jp.native`` and
checks the C++ prosody parser (tokens, stress, features), the durations, the
reader frames, the audio and the C interface.
"""

import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from darian.features import normalized, restored
from darian.pack import bundle
from darian.reader import make_reader
from darian.vocoder import make_vocoder
from darian_jp.frontend.phonemes import ENDINGS, MARKS, PHONES, PITCH, SPLIT
from darian_jp.frontend.prosody import FEATURE_SETS, encode
from darian_jp.inference.voice import JapaneseVoice
from darian_jp.native import build
from darian_jp.native_parity import native_noise, peak

pytestmark = pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")

EXAMPLES = [
    "^ k o [ N n i ch i w a _ ky o ] o w a # i [ i t e N k i d e s U n e $",
    "^ a [ sh I t a ] n o # k a ] i g i w a # g o ] g o # s a ] N j i k a r a d e s U $",
    "^ h o [ N t o o n i ] s o o n a N d e s U k a ?",
    "^ s u [ g o ] i ! a [ r i g a t o o $",
]
EDGES = [
    "",
    "a # a $",
    "k # a i u",
    "[ ] [ $",
    "_ [ $",
    "a ] ] [ a [ i ?",
    "sil ^ a",
    "k",
    "] a",
    "a . i . u !",
    "a\t\ti　u",
    "a # a # a _ a # a $",
    "ty a dy u fy u vy i kw a gw a pau N cl",
]


def symbols(seed, count):
    rng = random.Random(seed)
    phones = list(PHONES) + list(SPLIT)
    other = [*MARKS, *ENDINGS, *PITCH, "sil", "pau"]
    rows = []
    while len(rows) < count:
        row = ["^"] if rng.random() < 0.7 else []
        for _ in range(rng.randint(1, 50)):
            row.append(rng.choice(phones) if rng.random() < 0.6 else rng.choice(other))
        rows.append(" ".join(row))
    return rows


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ja")
    torch.manual_seed(808)
    args = {"c": 32, "model": "nano", "method": "fold"}
    (folder / "args.json").write_text(json.dumps(args))
    (folder / "profiles.json").write_text('{"neutral":[0.1,-0.2,0.05,0,0.3]}')
    r, v = folder / "r", folder / "v"
    torch.save(make_reader(**args).state_dict(), r)
    torch.save(make_vocoder("nano").state_dict(), v)
    path = folder / "tiny-ja.bin"
    path.write_bytes(bundle(r, v, 5))
    (folder / "tiny-ja.json").write_text('{"lang":"ja","fset":"full"}')
    exe = build(path.read_bytes(), folder / "tiny-ja", "full")
    return JapaneseVoice.packed(path), exe, folder


def dump(exe, lines, *args):
    out = subprocess.run(
        [exe, "--dump", *args],
        input=("\n".join(lines) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    return [json.loads(x) for x in out.stdout.splitlines()]


@pytest.mark.parametrize("fset", FEATURE_SETS)
def test_features_match_python(voice, fset):
    _, exe, _ = voice
    every = " ".join(["^", *PHONES, *SPLIT, *MARKS, *PITCH, "sil", "pau", "?"])
    lines = [every, *EXAMPLES, *[x for x in EDGES if x.strip()], *symbols(17, 300)]
    rows = dump(exe, lines, "--fset", fset)
    assert len(rows) == len(lines)
    for line, row in zip(lines, rows, strict=True):
        tokens, stress, feat, _ = encode(line, fset)
        assert row["tokens"] == tokens, line
        assert row["stress"] == stress, line
        np.testing.assert_allclose(np.array(row["features"], np.float32), feat, rtol=0, atol=1e-6)
    empty = json.loads(subprocess.check_output([exe, "--dump", "--fset", fset, "--phonemes", ""]))
    assert empty["tokens"] == encode("", fset)[0]


def test_invalid_symbols(voice):
    _, exe, _ = voice
    for line in ["a x $", "a ^ i", "^ ^ a", "ka"]:
        with pytest.raises((ValueError, KeyError)):
            encode(line)
        result = subprocess.run([exe, "--dump", "--phonemes", line], capture_output=True, check=False)
        assert result.returncode == 1 and result.stderr
    # Valid for Python, but longer than the engine's 640 tokens.
    result = subprocess.run(
        [exe, "--dump", "--phonemes", "k a " * 400], capture_output=True, check=False
    )
    assert result.returncode == 1 and b"Too many" in result.stderr


def ties(reader, tokens, stress, feat, profiles, speed, pause):
    """Indices where torch's float32 length is within 1e-3 of a rounding tie."""
    with torch.inference_mode():
        _, d = reader.tokens(
            torch.tensor([tokens]),
            torch.tensor([stress]),
            torch.from_numpy(feat)[None],
            torch.tensor([0]),
            torch.tensor([profiles["neutral"]]).float(),
        )
    n = d[0, :, 0].clamp(0, 5).expm1() / speed
    n = torch.where(torch.tensor(tokens) >= 17, n, n * pause)
    return {i for i, v in enumerate(n.tolist()) if abs(v - int(v) - 0.5) < 1e-3}


@pytest.mark.parametrize(("speed", "pause"), [(1.0, 1.0), (1.3, 0.5), (0.75, 2.0)])
def test_durations_and_frames(voice, speed, pause):
    jv, exe, _ = voice
    for line in EXAMPLES:
        cpp = json.loads(
            subprocess.check_output(
                [exe, "--dump-frames", "--speed", str(speed), "--pause", str(pause), "--phonemes", line]
            )
        )
        tokens, stress, feat, _ = encode(line, jv.fset)
        with torch.inference_mode():
            x, lens, _ = jv.reader.inference(
                torch.tensor([tokens]),
                torch.tensor([stress]),
                torch.from_numpy(feat)[None],
                torch.tensor([0]),
                torch.tensor([jv.profiles["neutral"]]).float(),
                speed,
                pause,
                variation=0.0,
            )
        py = lens[0].tolist()
        differ = {i for i, (a, b) in enumerate(zip(py, cpp["durations"], strict=True)) if a != b}
        assert differ <= ties(jv.reader, tokens, stress, feat, jv.profiles, speed, pause)
        if differ:
            continue
        assert cpp["frames"] == sum(py)
        frames = torch.tensor(cpp["reader"], dtype=torch.float32)
        torch.testing.assert_close(frames, normalized(x[0, :, :85]), rtol=0, atol=1e-4)


def test_audio(voice, tmp_path):
    jv, exe, _ = voice
    line = EXAMPLES[0]
    info = json.loads(
        subprocess.check_output([exe, "--dump-frames", "--seed", "91", "--phonemes", line])
    )
    raw = subprocess.check_output([exe, "--raw", "--seed", "91", "--phonemes", line])
    wave = np.frombuffer(raw, "<i2") / 32767
    assert len(wave) == info["frames"] * 256
    assert np.isfinite(wave).all() and 0.001 < np.abs(wave).max() <= 0.8501
    out = tmp_path / "ja.wav"
    subprocess.run([exe, "-o", out, "--seed", "91", line], check=True)
    pcm, rate = sf.read(out, dtype="int16")
    assert rate == 24000 and pcm.astype("<i2").tobytes() == raw
    assert subprocess.run([exe, "-o", out, line], capture_output=True, check=False).returncode != 0
    # Deterministic part: the Python vocoder with the native noise and phase.
    frames = restored(torch.tensor(info["reader"], dtype=torch.float32)[None])
    with torch.inference_mode():
        ref = peak(
            jv.vocoder(frames, native_noise(91, len(wave)), torch.tensor([0.31]), suppress=True)[0]
        )
    assert np.corrcoef(ref.numpy(), wave)[0, 1] > 0.999
    assert subprocess.check_output([exe, "--raw", "--seed", "92", line]) != raw


def test_controls(voice):
    _, exe, _ = voice
    line = EXAMPLES[0]

    def frames(*args):
        return json.loads(subprocess.check_output([exe, "--dump", *args, line]))["frames"]

    assert frames("--speed", "2") < frames() < frames("--speed", "0.5")
    assert frames("--pause", "0") <= frames() <= frames("--pause", "4")
    for bad in [
        ["--speed", "3"],
        ["--speed", "-1"],
        ["--pause", "5"],
        ["--fset", "word"],
        ["--seed", "x"],
    ]:
        assert (
            subprocess.run([exe, "--dump", *bad, line], capture_output=True, check=False).returncode
            == 2
        )
    stdin = ("\n".join([line, "", EXAMPLES[1]]) + "\n").encode()
    both = subprocess.check_output([exe, "--raw"], input=stdin)
    one = subprocess.check_output([exe, "--raw", line])
    two = subprocess.check_output([exe, "--raw", EXAMPLES[1]])
    assert both == one + two
    bench = subprocess.check_output([exe, "--bench"], input=stdin).decode().splitlines()
    assert bench[0].startswith("startup_ms") and bench[1].split() == [
        "audio_s",
        "render_ms",
        "realtime_x",
        "cpu_ms",
        "peak_KiB",
    ]
    assert len(bench) == 4 and float(bench[2].split()[0]) == pytest.approx(
        len(one) / 2 / 24000, abs=1e-4
    )
    data = Path(exe).read_bytes()
    assert b"where when how" not in data and b"CMU" not in data


@pytest.mark.skipif(not shutil.which("cc"), reason="Requires a C compiler")
def test_library(voice, tmp_path):
    _, exe, folder = voice
    lib = build((folder / "tiny-ja.bin").read_bytes(), tmp_path / "libtiny-ja.a", "full")
    main = tmp_path / "main.c"
    main.write_text(r"""
#include <stdio.h>
#include "darian_c.h"
int main(int argc,char** argv){
    darian_engine* e=darian_create();
    darian_options o;
    darian_default_options(&o);
    o.seed=91;
    darian_audio a;
    int s=darian_synthesize_phonemes(e,argv[1],&o,&a);
    if(s){fprintf(stderr,"%s\n",darian_error_message(s));return 1;}
    fwrite(a.samples,sizeof(float),a.count,stdout);
    darian_free_audio(&a);
    if(darian_synthesize_phonemes(e,"^ x $",NULL,&a)!=DARIAN_ERROR_SYMBOL||a.samples||a.count)return 2;
    o.speed=9;
    if(darian_synthesize_phonemes(e,argv[1],&o,&a)!=DARIAN_ERROR_CONTROL)return 3;
    darian_destroy(e);
    return 0;
}
""")
    include = Path(__file__).parents[2] / "darian"
    obj = tmp_path / "main.o"
    subprocess.run(
        ["cc", "-std=c99", "-Wall", "-Werror", "-I", include, "-c", main, "-o", obj], check=True
    )
    prog = tmp_path / "speak"
    subprocess.run(["c++", obj, lib, "-o", prog], check=True)
    samples = np.frombuffer(subprocess.check_output([prog, EXAMPLES[0]]), "<f4")
    raw = subprocess.check_output([exe, "--raw", "--seed", "91", EXAMPLES[0]])
    pcm = np.frombuffer(raw, "<i2")
    assert len(samples) == len(pcm)
    assert np.array_equal(np.rint(32767 * np.clip(samples, -1, 1)).astype("<i2"), pcm)
