"""Japanese browser build: the native phoneme-input engine as WebAssembly.

The whole C++ pipeline of :mod:`darian_jp.native` (``darian/speech.h`` with
``DARIAN_JAPANESE``, ``darian/japanese.h``) is compiled with
``clang --target=wasm32 -ffreestanding`` and no C library. The few libc
functions it needs come from ``darian_jp/web/libc`` (string functions inline,
``exp``/``log``/``sin``/... imported from JavaScript ``Math``). No emscripten,
zig or WASI sysroot is needed: the same toolchain as ``darian.web``.

Input is a prosody symbol string, as for the native engine. Text to symbols
(Mecari / Open JTalk) is not in the browser: :func:`build_page` converts the
fixed evaluation sentences with the voice's own frontend at build time.

    python -m darian_jp.web voice.bin [voice.bin ...] out.html [--embed]
"""

import base64
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ..native import DEFAULT_SEED, header, sidecar

HERE = Path(__file__).parent
DARIAN = HERE.parents[1] / "darian"
ROOT = HERE.parents[1]
EVAL_SENTENCES = ROOT / "configs" / "ja" / "eval_sentences.jsonl"
FLAGS = [
    "-std=c++17",
    "--target=wasm32",
    "-O3",
    "-ffast-math",
    "-fno-exceptions",
    "-fno-rtti",
    "-ffreestanding",
    "-nostdlib",
    "-msimd128",
    "-mbulk-memory",
    "-mnontrapping-fptoint",
    "-Wl,--no-entry",
    "-Wl,--strip-all",
    "-Wl,-z,stack-size=1048576",
    "-Wl,--export-if-defined=__wasm_call_ctors",
]
EXPORTS = [
    "start", "seed", "default_fset", "rate", "max_frames", "input", "limit", "notice", "message",
    "unknown", "plan", "count", "tokens", "stress", "durations", "features", "frames", "render", "audio",
]  # fmt: skip


def compiler():
    """A clang++ with the wasm32 target: $WASM_CXX, Homebrew LLVM, or clang++ on PATH."""
    if os.environ.get("WASM_CXX"):
        return shlex.split(os.environ["WASM_CXX"])
    for c in ("/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++", "clang++"):
        if shutil.which(c) and _targets_wasm(c):
            return [c]
    return None


def _targets_wasm(cxx):
    with TemporaryDirectory() as folder:
        src = Path(folder) / "probe.cc"
        src.write_text('extern "C" int f(){return 1;}\n')
        r = subprocess.run(
            [
                cxx,
                "--target=wasm32",
                "-nostdlib",
                "-Wl,--no-entry",
                "-Wl,--export=f",
                src,
                "-o",
                Path(folder) / "p",
            ],
            capture_output=True,
            check=False,
        )
        return r.returncode == 0


def compile_engine(data, out=None, fset="full", seed=DEFAULT_SEED, credit=""):
    """Compile a packed Japanese voice and the engine to WebAssembly; return the bytes."""
    cxx = compiler()
    if not cxx:
        raise RuntimeError("No clang++ with the wasm32 target (set WASM_CXX)")
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "voice.h").write_text(
            "\n".join(header(data, fset, seed, credit)) + "\n", encoding="ascii"
        )
        target = folder / "engine.wasm"
        exports = [f"-Wl,--export=darian_{name}" for name in EXPORTS]
        subprocess.run(
            [*cxx, *FLAGS, *exports, "-I", str(HERE / "libc"), "-I", str(DARIAN), "-I", str(folder),
             str(HERE / "engine.cc"), "-o", str(target)],
            check=True,
        )  # fmt: skip
        wasm = target.read_bytes()
    if out:
        Path(out).write_bytes(wasm)
    return wasm


def eval_symbols(model, path=EVAL_SENTENCES):
    """The fixed evaluation sentences as prosody symbols, from the voice's own frontend."""
    from ..inference.voice import JapaneseVoice

    voice = JapaneseVoice.open(model)
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        symbols, _ = voice.symbols(text=item["text"])
        rows.append({"id": item["id"], "text": item["text"], "symbols": symbols})
    return rows


def voice_entry(model, wasm_name=None, embed=True, sentences=True):
    """Compile one voice and describe it for the page."""
    model = Path(model)
    meta = sidecar(model)
    fset = meta.get("fset", "full")
    wasm = compile_engine(model.read_bytes(), fset=fset)
    entry = {
        "name": model.stem,
        "fset": fset,
        "g2p": meta.get("g2p", "openjtalk"),
        "devoice": meta.get("devoice", True),
        "model_bytes": model.stat().st_size,
        "wasm_bytes": len(wasm),
        "sentences": eval_symbols(model) if sentences else [],
    }
    if embed:
        entry["wasm"] = base64.b64encode(wasm).decode()
    else:
        entry["url"] = wasm_name
    return entry, wasm


RESTRICTED_NOTICE = (
    '<div class="warn">JSUT で学習した声は非商用の研究用途に限る。'
    "このページと埋め込まれた声を公開・再配布しない。</div>"
)


MECARI_FILES = (
    "mecari_wasm_wrapper.js",
    "mecari_wasm_wrapper.wasm",
    "mecari_prons_pitch.bin.xz",
    "LICENSE",
)


def inline_module(path):
    """An ES module's text without ``export`` keywords, for one inline <script type=module>."""
    return re.sub(r"^export ", "", Path(path).read_text(encoding="utf-8"), flags=re.MULTILINE)


def build_page(
    models, out, embed=False, title="Darian Japanese (WebAssembly)", notice=None, mecari=None
):
    """Write the demo page. Without ``embed`` each voice is a ``.wasm`` beside the page.

    ``notice`` is an HTML fragment shown under the heading (license and data source);
    the default warns that JSUT-trained voices must not be published.
    ``mecari`` is a folder from scripts/local/fetch_mecari_web.sh: its files are copied to
    ``<out dir>/mecari/`` and the page gets a Japanese text input (Google Mecari in the browser).
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    voices, files = [], []
    for model in models:
        name = f"{out.stem}.{Path(model).stem}.wasm"
        entry, wasm = voice_entry(model, name, embed)
        voices.append(entry)
        if not embed:
            (out.parent / name).write_bytes(wasm)
            files.append(out.parent / name)
    engine = (HERE / "engine.mjs").read_text(encoding="utf-8").replace("export ", "")
    page = (HERE / "page.html").read_text(encoding="utf-8")
    bundle = json.dumps(voices, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("{{TITLE}}", title).replace("{{NOTICE}}", notice or RESTRICTED_NOTICE)
    g2p = inline_module(HERE / "g2p.mjs") + "\n" + inline_module(HERE / "mecari.mjs") if mecari else ""
    page = page.replace("{{G2P}}", g2p).replace(
        "{{MECARI}}", json.dumps({"base": "mecari/"} if mecari else None)
    )
    page = page.replace("{{ENGINE}}", engine).replace("{{VOICES}}", bundle)
    out.write_text(page, encoding="utf-8")
    if mecari:
        folder = out.parent / "mecari"
        folder.mkdir(exist_ok=True)
        for name in MECARI_FILES:
            shutil.copyfile(Path(mecari) / name, folder / name)
            files.append(folder / name)
    return [out, *files]
