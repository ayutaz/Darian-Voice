"""Experiment F: band-wise comparison of original, reconstruction and predicted audio.

For every clip, :func:`darian_jp.evaluation.analysis.report` is run over the
available conditions (``original`` is the reference), then band-energy
differences and the reference-free noise indicators are averaged per
condition across clips.

Typical conditions:

* ``reconstruction``: vocoder on ground-truth features (Experiment A output),
  sample-aligned with the original -> frame alignment.
* ``predicted``: full TTS (reader + vocoder) of the same text -> lengths differ,
  so full-reference metrics use DTW; band energies are long-term averages and
  need no alignment.

Inputs, either
``--set original=DIR --set reconstruction=DIR --set predicted=DIR`` (files are
matched by stem; the first set is the reference) or ``--manifest m.json`` with
``{"clip": {"original": path, "reconstruction": path, ...}, ...}``.

CLI::

    python -m darian_jp.experiments.band_analysis --set original=in/ \
        --set reconstruction=A/clear --set predicted=tts/ --out DIR
"""

from __future__ import annotations

import json
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from darian_jp.evaluation import analysis
from darian_jp.evaluation import metrics as M

AUDIO = (".wav", ".flac", ".ogg")
SUMMARY = (
    *(f"band_diff_db.{lo}-{hi}.db" for lo, hi in M.BANDS_HZ),
    *(f"band_diff_db.{lo}-{hi}.rel_db" for lo, hi in M.BANDS_HZ),
    "lsd_db",
    "mcd_mel_db",
    "flatness_diff",
    "hf_ratio_diff_db",
    "tilt_diff_db_per_oct",
    "periodicity_diff.hnr_db",
    "loudness_diff_lu",
)


def collect(sets: dict[str, Path]) -> dict[str, dict[str, Path]]:
    """Match files across condition folders by stem. Clips missing the first set are skipped."""
    names = list(sets)
    index = {}
    for name, folder in sets.items():
        folder = Path(folder)
        files = (
            [folder] if folder.is_file() else sorted(p for p in folder.iterdir() if p.suffix in AUDIO)
        )
        for p in files:
            index.setdefault(p.stem, {})[name] = p
    return {clip: d for clip, d in sorted(index.items()) if names[0] in d and len(d) > 1}


def analyse(
    manifest: dict[str, dict[str, Path]], out, world: bool = True, figures: bool = True
) -> dict:
    out = Path(out)
    per_clip = {}
    for clip, paths in manifest.items():
        signals = {name: M.load_wave(p) for name, p in paths.items()}
        per_clip[clip] = analysis.report(signals, out / clip, world=world, figures=figures)
    summary = summarise(per_clip)
    (out / "summary.json").write_text(json.dumps(analysis._clean(summary), indent=2))
    (out / "summary.md").write_text(summary_table(summary) + "\n")
    return summary


def summarise(per_clip: dict) -> dict:
    """Mean/std over clips of SUMMARY metrics, per condition (vs the reference)."""
    by_cond = {}
    for rep in per_clip.values():
        for cond, metrics in rep["compare"].items():
            by_cond.setdefault(cond, []).append(M.flatten(metrics))
    out = {"n_clips": len(per_clip), "conditions": {}}
    for cond, rows in by_cond.items():
        stats = {}
        for k in SUMMARY:
            vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
            stats[k] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
                "n": len(vals),
            }
        out["conditions"][cond] = stats
    return out


def summary_table(summary: dict) -> str:
    lines = [
        (
            f"Clips: {summary['n_clips']}. Differences are condition - reference (dB); "
            "`rel_db` is level-normalised (band share of total power)."
        ),
        "Darian features cover 25 Hz - 11.6 kHz only.",
        "",
        "| metric | " + " | ".join(summary["conditions"]) + " |",
        "|" + "---|" * (len(summary["conditions"]) + 1),
    ]
    for k in SUMMARY:
        cells = []
        for stats in summary["conditions"].values():
            s = stats[k]
            cells.append(
                "" if not math.isfinite(s["mean"]) else f"{s['mean']:+.2f} (sd {s['std']:.2f})"
            )
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--set", action="append", default=[], help="name=DIR_or_file; the first is the reference"
    )
    p.add_argument(
        "--manifest", type=Path, help='JSON {"clip": {"cond": path}} (first key is the reference)'
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-world", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    if a.manifest:
        manifest = {
            c: {k: Path(v) for k, v in d.items()} for c, d in json.loads(a.manifest.read_text()).items()
        }
    else:
        if len(a.set) < 2:
            p.error("Give at least two --set name=DIR")
        manifest = collect({s.split("=", 1)[0]: Path(s.split("=", 1)[1]) for s in a.set})
    if not manifest:
        p.error("No matching clips")
    analyse(manifest, a.out, not a.no_world, not a.no_figures)
    print((a.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
