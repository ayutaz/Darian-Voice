"""The Unity plugin (bindings/unity) against the native CLI and Python.

Builds ``libdarian_ja.dylib`` from a Japanese voice with
``bindings/unity/build_plugin.sh``, runs the C# wrapper through the dotnet
console check and compares its samples with ``darian-ja --raw`` and with the
Python reader and vocoder on the engine's noise
(``bindings/unity/tests/check.py``). Uses the local smoke voice when present,
otherwise a tiny random voice. Skipped without macOS, a C++ compiler or dotnet.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SMOKE = ROOT / "runs" / "smoke_local" / "pico_export" / "pico-jp.bin"
DOTNET = shutil.which("dotnet") or (
    "/usr/local/share/dotnet/dotnet" if Path("/usr/local/share/dotnet/dotnet").exists() else None
)

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="The plugin script builds macOS dylibs"),
    pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17"),
    pytest.mark.skipif(DOTNET is None, reason="Requires the .NET SDK"),
]


def tiny_voice(folder):
    import torch

    from darian.pack import bundle
    from darian.reader import make_reader
    from darian.vocoder import make_vocoder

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
    return path


def test_plugin_matches_cli_and_python(tmp_path):
    voice = SMOKE if SMOKE.is_file() else tiny_voice(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bindings" / "unity" / "tests" / "check.py"),
            str(voice),
            "--work",
            str(tmp_path / "check"),
            "--repeat",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env={**os.environ, "DOTNET": DOTNET},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] and report["failures"] == []
    assert len(report["items"]) == 2
    for item in report["items"]:
        assert item["cli"]["int16_equal"]
        assert item["cli"]["max_abs"] <= 1 / 32767
        py = item["python"]
        assert py["length"][0] == py["length"][1] == item["samples"]
        assert py["corr"] > 0.999
