import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from darian.letters import Letters
from darian.lexicon import compress
from darian.native import build, emit, encode_lexicon
from darian.pack import bundle
from darian.reader import make_reader
from darian.spelling import compile_table
from darian.vocoder import make_vocoder


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(302)
    settings = tmp_path / "args.json"
    settings.write_text('{"c":32,"depth":3}')
    net = tmp_path / "g"
    torch.save(Letters(c=32, depth=3).state_dict(), net)
    lex = tmp_path / "lex"
    lex.write_bytes(compress({"wood": bytes([38, 136, 20])}, b"notice"))
    table = compile_table(lex, net)
    args = {"c": 32, "model": "micro", "method": "plain", "layers": 2}
    settings.write_text(json.dumps(args))
    (tmp_path / "profiles.json").write_text('{"neutral":[0,0,0,0,0]}')
    r, v = tmp_path / "r", tmp_path / "v"
    torch.save(make_reader(**args).state_dict(), r)
    torch.save(make_vocoder("micro").state_dict(), v)
    return bundle(r, v, 5), table


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
def test_binary(tmp_path, model):
    exe = tmp_path / "speak"
    build(*model, exe)

    def speak(*words):
        return subprocess.check_output([exe, *words])

    assert b"notice" in speak("--license")
    raw = speak("Wood?")
    x, sr = sf.read(io.BytesIO(raw))
    assert sr == 24000 and len(x) % 256 == 0 and 0.001 < np.abs(x).max() <= 0.8501
    assert speak("--raw", "Wood?") == raw[44:]
    assert subprocess.check_output([exe, "--raw"], input=b"Wood?\nWood?\n") == raw[44:] * 2
    bench = speak("--bench", "Wood?").splitlines()
    assert len(bench) == 3 and int(bench[-1].split()[-1]) > 0
    assert subprocess.run([exe, "--speed", "0", "Wood?"], check=False, capture_output=True).returncode
    assert speak("--seed", "91", "Wood?") != raw
    assert speak("Dr. Smith at 4:05.") == speak("doctor Smith at four oh five.")
    assert speak("It costs $3.10.") == speak("It costs three dollars and ten cents.")
    assert speak("21st in 2017") == speak("twenty first in twenty seventeen")
    assert speak("−.35%") == speak("minus zero point three five percent")
    for line in ["", "???", "a" * 129]:
        assert subprocess.run([exe, line], check=False, capture_output=True).returncode


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
def test_stream_cli(tmp_path, model):
    exe, out = tmp_path / "live", tmp_path / "test.wav"
    build(*model, exe, frames=512, window=144)
    words = "Wood wood wood wood wood wood wood. Wood?"
    raw = subprocess.check_output([exe, "--raw", words])
    assert len(raw) > 144 * 512
    after_pause = words.replace(". ", ". , ")
    assert subprocess.check_output([exe, "--raw", after_pause]) == raw
    assert subprocess.check_output([exe, "--raw"], input=f"{words}\n{words}\n".encode()) == raw * 2
    subprocess.run([exe, "-o", out, words], check=True)
    assert subprocess.run([exe, "-o", out, words], check=False).returncode != 0
    x, rate = sf.read(out, dtype="int16")
    assert rate == 24000 and x.astype("<i2").tobytes() == raw
    data = subprocess.check_output([exe, "--bench", words]).splitlines()
    stats = dict(zip(data[1].split(), map(float, data[2].split()), strict=True))
    assert 0 <= stats[b"first_audio_ms"] <= stats[b"render_ms"]


@pytest.mark.skipif(not (shutil.which("zig") and shutil.which("node")), reason="Requires Zig and Node")
def test_embedded(tmp_path, model):
    wasm = tmp_path / "voice.wasm"
    build(*model, wasm, 94)
    script = """
const data=require("fs").readFileSync(process.argv[1])
const m=new WebAssembly.Module(data)
const x=new WebAssembly.Instance(m).exports
const seed=x.start()
const bytes=Buffer.from(x.memory.buffer)
const run=(text,rate=1)=>x.speak(bytes.write(text,x.line()),rate,seed)
const n=run("Wood?")
const p=x.credit()
if(seed!==94||!bytes.toString("utf8",p,bytes.indexOf(0,p)).includes("notice")) throw Error("metadata")
if(n<=0||n%256||n!==run("wood?")||run("")||run("wood",3)||x.speak(x.limit()+1,1,seed)) throw Error("input")
process.stdout.write(bytes.subarray(x.audio(),x.audio()+4*n))
"""
    y = subprocess.check_output(["node", "-e", script, wasm])
    assert 0.001 < np.abs(np.frombuffer(y, "<f")).max() <= 0.8501
    build(*model, wasm, 94, frames=512, window=144)
    script = """
const m=new WebAssembly.Module(require("fs").readFileSync(process.argv[1]))
const blocks=[]
function emit(p,n){
    if(n<1||n>512)throw Error("block")
    blocks.push(Buffer.from(bytes.subarray(p,p+4*n)))
}
const x=new WebAssembly.Instance(m,{env:{emit}}).exports
const bytes=Buffer.from(x.memory.buffer)
const n=x.speak(bytes.write("Wood?",x.line()),1,x.start())
if(x.audio||blocks.length<2||x.speak(0,1,0))throw Error("stream")
const pcm=Buffer.concat(blocks)
if(pcm.length!==4*n)throw Error("length")
process.stdout.write(pcm)
"""
    z = subprocess.check_output(["node", "-e", script, wasm])
    assert len(y) == len(z)
    assert np.corrcoef(np.frombuffer(y, "<f"), np.frombuffer(z, "<f"))[0, 1] > 0.999


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
def test_random_access_pronunciations(tmp_path):
    lex = {
        f"as{a}{b}": bytes([38, 136, 20, 17 + (i + j) % 16])
        for i, a in enumerate("abcdefghi")
        for j, b in enumerate("abcdefghij")
    }
    words = sorted(lex)
    targets = [*words[::-1], "a", "ask", "zzz", "asaba", "asih"]
    src = "\n".join(
        [
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <cstring>",
            *encode_lexicon(lex),
            "template<class T,int N> constexpr int countof(const T (&)[N]){return N;}",
            '#include "lexicon.h"',
            "int main(int n,char** v){for(int i=1;i<n;i++){auto p=lex(v[i]);if(p)fputs(p,stdout);putchar(0);}}",
        ]
    )
    exe = tmp_path / "words"
    subprocess.run(
        ["c++", "-std=c++17", "-I", Path(__file__).parents[1] / "darian", "-x", "c++", "-", "-o", exe],
        input=src.encode(),
        check=True,
    )
    result = subprocess.check_output([exe, *targets])
    assert result == b"".join(lex.get(word, b"") + b"\0" for word in targets)


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
def test_stream(tmp_path, model):
    words = "Wood wood wood wood wood wood wood. Wood?"
    prompts = [words, "Wood, " * 14 + "wood?", "Wood " * 38 + "wood."]

    def render(window=None, compact=False):
        header = emit(*model, frames=512, window=window, compact=compact)
        (tmp_path / "voice.h").write_text("\n".join(header))
        f = tmp_path / "stream.cc"
        f.write_text("""
#include "speech.h"
int main(int argc,char** argv){
    if(argc>2){
        char buf[2049];
        for(int i=1;i<argc;i++){
            auto phones=lookup(argv[i],buf);
            fwrite(phones,1,strlen(phones)+1,stdout);
        }
        return 0;
    }
    auto write=[](const float* p,int n){
        if(n<1||n>512||fwrite(p,sizeof(float),n,stdout)!=size_t(n))exit(2);
    };
    if(stream("",write)||stream("Wood",write,0))return 3;
    return !stream(argv[1],write);
}
""")
        exe = tmp_path / "device"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-I",
                tmp_path,
                "-I",
                Path(__file__).parents[1] / "darian",
                f,
                "-o",
                exe,
            ],
            check=True,
        )
        audio = [np.frombuffer(subprocess.check_output([exe, line]), "<f4") for line in prompts]
        sample = np.random.default_rng(32).integers(97, 123, (1024, 9), dtype=np.uint8)
        return audio, subprocess.check_output([exe, *(row.tobytes() for row in sample)])

    for invalid in [0, 128, 145, 528]:
        with pytest.raises(ValueError):
            list(emit(*model, frames=512, window=invalid))
    reference, phones = render()
    for expected, actual in zip(reference, render(144)[0], strict=True):
        assert np.array_equal(actual, expected)
        assert len(actual) % 256 == 0 and np.isfinite(actual).all()
    x = reference[0]
    assert len(x) > 144 * 256
    compact, reduced = render(144, True)
    assert reduced == phones
    small = compact[0]
    assert len(x) == len(small) and np.corrcoef(x, small)[0, 1] > 0.95
    desktop = tmp_path / "desktop"
    build(*model, desktop)
    y = np.frombuffer(subprocess.check_output([desktop, "--raw", words]), "<i2")
    assert len(y) == len(x) and np.corrcoef(x, y)[0, 1] > 0.999


def test_calibration(model, tmp_path):
    from darian.calibrate import calibrate

    voice, _ = model
    real, synthetic = tmp_path / "real.wav", tmp_path / "synthetic.wav"
    signal = np.random.default_rng(17).normal(0, 0.05, 22050)
    sf.write(real, signal, 22050)
    assert calibrate(voice, [(real, real)]) == voice
    sf.write(synthetic, np.convolve(signal, [0.5, 0.5]), 24000)
    result = calibrate(voice, [(real, synthetic)])
    assert len(result) == len(voice)
    assert result[32:-1284] == voice[32:-1284]
    assert result[-1284:] != voice[-1284:]
    assert calibrate(result, [(real, real)]) == result
    with pytest.raises(ValueError):
        calibrate(voice, [])
    sf.write(real, np.zeros(4800), 24000)
    with pytest.raises(ValueError):
        calibrate(voice, [(real, synthetic)])
