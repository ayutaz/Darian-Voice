"""Check the Unity plugin and DarianVoice.cs against the native CLI and Python.

    .venv/bin/python bindings/unity/tests/check.py VOICE.bin [--work DIR] [--text T ... | --phonemes S ...]

Steps (outputs under ``--work``, default ``work/unity/check/<voice>``):

1. ``bindings/unity/build_plugin.sh`` builds ``libdarian_ja.dylib`` (macOS) from the voice.
2. ``python -m darian_jp.native`` builds the command line program from the same voice.
3. ``dotnet`` builds ``bindings/unity/tests`` and runs it on the symbol strings
   (the C# wrapper loads the plugin; it also checks errors, Dispose and threads).
4. Each plugin waveform is compared with
   * ``cli``: ``darian-ja --raw`` (int16) for the same seed: ``int16_equal`` is
     true when the plugin floats rounded like the CLI give the same bytes;
   * ``python``: the Python reader and vocoder (``JapaneseVoice``) fed with the
     engine's noise (xorshift + Box-Muller, phase 0.31), the deterministic
     part of Python inference, plus ``darian_jp.native_parity.compare``
     (``logmel_db`` against ``JapaneseVoice.synthesize`` with torch noise next
     to ``noise_floor_db`` between two Python seeds).

Prints one JSON object. Exit code 1 if the C# checks fail or the plugin and
CLI disagree.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EXAMPLES = [
    "^ k o [ N n i ch i w a _ ky o ] o w a # i [ i t e N k i d e s U n e $",
    "^ h o [ N t o o n i ] s o o n a N d e s U k a ?",
]


def dotnet():
    found = os.environ.get("DOTNET") or shutil.which("dotnet")
    if not found and Path("/usr/local/share/dotnet/dotnet").exists():
        found = "/usr/local/share/dotnet/dotnet"
    return found


def build(voice, work, target):
    plugin_dir = work / "plugin"
    env = {**os.environ, "TARGET": target, "PYTHON": sys.executable}
    subprocess.run(
        ["bash", str(HERE.parent / "build_plugin.sh"), str(voice), str(plugin_dir)],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    exe = work / "darian-ja"
    exe.unlink(missing_ok=True)
    subprocess.run(
        [sys.executable, "-m", "darian_jp.native", str(voice), str(exe)], check=True, cwd=ROOT
    )
    return plugin_dir / "libdarian_ja.dylib", exe


def run_csharp(tool, plugin, symbols, work, seed, repeat):
    env = {
        **os.environ,
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_NOLOGO": "1",
        "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
    }
    out = work / "dotnet"
    subprocess.run(
        [tool, "build", str(HERE), "-c", "Release", "-o", str(out), "--nologo", "-v", "q"],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    listing = work / "symbols.txt"
    listing.write_text("\n".join(symbols) + "\n", encoding="utf-8")
    waves = work / "csharp"
    result = subprocess.run(
        [
            tool,
            str(out / "DarianVoice.Tests.dll"),
            str(listing),
            str(waves),
            "--plugin",
            str(plugin),
            "--seed",
            str(seed),
            "--repeat",
            str(repeat),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if not result.stdout.strip():
        raise RuntimeError(f"C# check produced no report: {result.stderr}")
    report = json.loads(result.stdout.strip().splitlines()[-1])
    report["exit"] = result.returncode
    report["waves"] = [np.fromfile(waves / f"{i}.f32", "<f4") for i in range(len(symbols))]
    return report


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def against_cli(exe, symbols, seed, wave):
    raw = subprocess.check_output([str(exe), "--raw", "--seed", str(seed), "--phonemes", symbols])
    pcm = np.frombuffer(raw, "<i2")
    if len(pcm) != len(wave):
        return {"length": [len(wave), len(pcm)], "int16_equal": False}
    rounded = np.rint(32767 * np.clip(wave, -1, 1)).astype("<i2")
    return {
        "int16_equal": bool(np.array_equal(rounded, pcm)),
        "max_abs": float(np.abs(wave - pcm / 32767).max()),
        "corr": corr(wave, pcm / 32767),
    }


def against_python(voice, exe, symbols, seed, wave):
    import torch

    from darian_jp.frontend.prosody import encode
    from darian_jp.native_parity import compare, native_noise, peak

    tokens, stress, feat, _ = encode(symbols, voice.fset)
    with torch.inference_mode():
        x, _, _ = voice.reader.inference(
            torch.tensor([tokens]),
            torch.tensor([stress]),
            torch.from_numpy(feat)[None],
            torch.tensor([0]),
            torch.tensor([voice.profiles["neutral"]]).float(),
            variation=0.0,
            seed=seed,
        )
        out = {"length": [len(wave), x.shape[1] * 256]}
        if x.shape[1] * 256 == len(wave):
            noise = native_noise(seed, len(wave))
            ref = peak(voice.vocoder(x, noise, torch.tensor([0.31]), suppress=True)[0]).numpy()
            out["max_abs"] = float(np.abs(ref - wave).max())
            out["corr"] = corr(ref, wave)
    parity = compare(voice, str(exe), symbols, seed)
    out.update({k: parity[k] for k in ("logmel_db", "noise_floor_db") if k in parity})
    return out


def main():
    p = argparse.ArgumentParser(prog="bindings/unity/tests/check.py")
    p.add_argument("voice", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--target", default="macos-arm64", help="macos-arm64 or macos-universal")
    p.add_argument("--phonemes", nargs="*", default=[])
    p.add_argument("--text", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--no-python", action="store_true", help="Skip the torch comparison.")
    a = p.parse_args()
    tool = dotnet()
    if not tool:
        p.error("dotnet not found (set DOTNET)")
    voice_path = a.voice.resolve()
    work = (a.work or ROOT / "work" / "unity" / "check" / voice_path.stem).resolve()
    work.mkdir(parents=True, exist_ok=True)
    symbols = list(a.phonemes)
    if a.text:
        from darian_jp.frontend.g2p import g2p

        symbols += [g2p(t)[0] for t in a.text]
    symbols = symbols or EXAMPLES
    plugin, exe = build(voice_path, work, a.target)
    report = run_csharp(tool, plugin, symbols, work, a.seed, a.repeat)
    voice = None
    if not a.no_python:
        from darian_jp.inference.voice import JapaneseVoice

        voice = JapaneseVoice.open(str(voice_path))
    items = []
    for i, (line, wave) in enumerate(zip(symbols, report.pop("waves"), strict=True)):
        item = {"symbols": line, **report["items"][i], "cli": against_cli(exe, line, a.seed, wave)}
        if voice is not None:
            item["python"] = against_python(voice, exe, line, a.seed, wave)
        items.append(item)
    ok = report["exit"] == 0 and all(x["cli"]["int16_equal"] for x in items)
    summary = {
        "voice": str(a.voice),
        "plugin": str(plugin),
        "plugin_bytes": plugin.stat().st_size,
        "runtime": report["runtime"],
        "failures": report["failures"],
        "items": items,
        "ok": ok,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
