"""python -m darian_jp.web voice.bin [voice.bin ...] [out.html] [--embed] [--wasm-only]
    [--title T] [--notice notice.html] [--public] [--mecari DIR]

``--public`` is for a page meant to be published: it requires ``--notice`` and refuses
voices whose training data is JSUT (non-commercial research only).
"""

import argparse
from pathlib import Path

from ..native import sidecar
from . import build_page, compile_engine

DEFAULT = Path("artifacts/web/darian-ja.html")


def publishable(meta):
    """False for a voice whose data folder or labels point at JSUT."""
    return "jsut" not in (str(meta.get("data", "")) + str(meta.get("labels", ""))).lower()


def main():
    p = argparse.ArgumentParser(
        prog="python -m darian_jp.web", description="Build the Japanese WebAssembly demo page."
    )
    p.add_argument(
        "paths", type=Path, nargs="+", help="Packed Japanese voices (.bin with .json), then the output."
    )
    p.add_argument("--embed", action="store_true", help="One self-contained HTML (wasm in base64).")
    p.add_argument(
        "--wasm-only", action="store_true", help="Write only <out>.wasm for the single voice."
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing output.")
    p.add_argument("--title", default="Darian Japanese (WebAssembly)")
    p.add_argument("--notice", type=Path, help="HTML fragment with the license and data source.")
    p.add_argument(
        "--mecari",
        type=Path,
        help="Folder from scripts/local/fetch_mecari_web.sh: adds Japanese text input.",
    )
    p.add_argument(
        "--public", action="store_true", help="Refuse JSUT-trained voices; require --notice."
    )
    a = p.parse_args()
    paths = a.paths
    out = paths.pop() if len(paths) > 1 and paths[-1].suffix in (".html", ".wasm") else None
    if a.wasm_only:
        if len(paths) != 1:
            p.error("--wasm-only takes one voice")
        out = out or DEFAULT.with_name(paths[0].stem + ".wasm")
    out = out or DEFAULT
    if out.exists() and not a.force:
        p.error(f"{out} exists (use --force)")
    for v in paths:
        if v.suffix != ".bin" or not v.is_file():
            p.error(f"Not a packed voice: {v}")
        if a.public and not publishable(sidecar(v)):
            p.error(f"{v} was trained on JSUT (non-commercial research only); not for a public page")
    if a.public and not a.notice:
        p.error("--public needs --notice")
    if a.wasm_only:
        out.parent.mkdir(parents=True, exist_ok=True)
        compile_engine(paths[0].read_bytes(), out, fset=sidecar(paths[0]).get("fset", "full"))
        written = [out]
    else:
        notice = a.notice.read_text(encoding="utf-8") if a.notice else None
        written = build_page(paths, out, embed=a.embed, title=a.title, notice=notice, mecari=a.mecari)
    for f in written:
        print(f"{f}\t{f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
