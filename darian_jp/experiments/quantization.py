"""Experiment B: weight-quantization degradation of reader and vocoder.

Starting from FP32 state dicts (training checkpoints), every variant rounds the
weights the way ``darian.pack`` stores them, then synthesizes the same inputs
and compares against the FP32 output:

* precisions: ``fp32`` (reference), ``fp16`` (all tensors), and ``8``/``6``/``5``/``4``
  bits: 2-D tensors (Linear weights and embeddings) go through
  ``darian.pack.grid`` (64-value blocks, fp16 scale, round-to-nearest), every
  other floating tensor is rounded to fp16 -- exactly what ``pack.encode``
  writes when no calibration statistics are given. ``pack.bundle(...,
  calibrate=...)`` and ``tune`` can improve on this, so these variants are the
  *uncalibrated* lower bound for a given bit width.
* scopes: ``reader`` only, ``vocoder`` only, or ``both``.

Two weight origins are kept strictly apart:

* **FP32 checkpoint** (pre-quantization): ``--reader-ckpt`` / ``--vocoder-ckpt``.
  Only these can serve as the reference for quantization variants.
* **Distributed packed voice** (``--packed`` name or ``.bin``): already
  block-quantized and dequantized by ``darian.pack.unpack``. It can only be the
  *dequantized baseline*: it is synthesized and described, and compared with
  the FP32 output when matching checkpoints are also given (variant
  ``packed_dequantized``). It is never re-quantized, and never called FP32.

Inputs: token items (``--items`` JSON list of records with ``tokens``,
``stress`` and optional ``style``/``lang``; or ``--text`` English sentences via
the bundled lexicon) for reader+vocoder synthesis, and/or ``--audio`` files
whose ground-truth features drive the vocoder alone.

CLI::

    python -m darian_jp.experiments.quantization --reader-ckpt run/r/ema-9000.pt \
        --vocoder-ckpt run/v/ema-18000.pt --items items.json --audio a.wav --out DIR
"""

from __future__ import annotations

import json
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from darian.features import extract
from darian.pack import grid
from darian_jp.evaluation import analysis
from darian_jp.evaluation import metrics as M

from .vocoder_reconstruction import load_audio, packed_header, vocode

PRECISIONS = ("fp32", "fp16", 8, 6, 5, 4)
SCOPES = ("reader", "vocoder", "both")


# ---------------------------------------------------------------------------
# weight rounding


def quantize_tensor(t: torch.Tensor, precision) -> torch.Tensor:
    """Round one tensor like ``darian.pack`` would store it (returns float32 copy)."""
    if not torch.is_floating_point(t) or precision == "fp32":
        return t.detach().clone()
    x = t.detach().cpu().float()
    if precision == "fp16" or x.ndim != 2:
        if x.abs().max() > 65504:
            raise ValueError("Weight outside FP16 range")
        return x.half().float()
    bits = int(precision)
    if bits not in range(3, 9):
        raise ValueError(bits)
    a = x.numpy().astype(np.float32)
    half, q = grid(a.copy(), bits)
    deq = (q.astype(np.float32) * half.astype(np.float32)).ravel()[: a.size]
    return torch.from_numpy(deq.reshape(a.shape).copy())


def quantize_state(state: dict, precision) -> dict:
    return {k: quantize_tensor(v, precision) for k, v in state.items()}


def precision_label(p) -> str:
    return p if isinstance(p, str) else f"{p}bit"


# ---------------------------------------------------------------------------
# models and inputs


def load_reader(path):
    from darian.reader import make_reader
    from darian.say import load

    reader = load(path, make_reader)
    pf = Path(path).parent / "profiles.json"
    profiles = json.loads(pf.read_text()) if pf.exists() else {}
    return reader, profiles


def load_vocoder_ckpt(path):
    from darian.say import load
    from darian.vocoder import make_vocoder

    return load(path, lambda model, **_: make_vocoder(model))


def english_items(texts) -> list[dict]:
    from darian import VOICES
    from darian.say import frontend

    phones = frontend(VOICES["clear"][1])
    items = []
    for i, text in enumerate(texts):
        t, s = phones(text)
        items.append({"id": f"text{i}", "text": text, "tokens": t, "stress": s, "style": "neutral"})
    return items


@torch.inference_mode()
def read_items(reader, profiles, items, seed=73):
    """Reader inference per item (like ``Voice.plan`` with default options)."""
    from darian.languages import features
    from darian.rhythm import STYLES

    out = []
    for i, d in enumerate(items):
        style = d.get("style", "neutral")
        turns = profiles.get(style, [0.0] * 5) if profiles else [0.0] * 5
        x, lens, _ = reader.inference(
            torch.tensor([d["tokens"]]),
            torch.tensor([d["stress"]]),
            features(d)[None],
            torch.tensor([STYLES.index(style)]),
            torch.tensor([turns], dtype=torch.float32),
            seed=seed + 17 * i,
        )
        out.append((x[0], lens[0]))
    return out


def synthesize(reader, profiles, vocoder, items, feats, seed=73, suppress=True):
    """Return ``{id: {"wave", "features"?, "lens"?}}`` for token items and GT-feature inputs."""
    out = {}
    if reader is not None and items:
        for d, (x, lens) in zip(items, read_items(reader, profiles, items, seed)):
            wave = vocode(vocoder, x, seed, suppress)
            out[str(d.get("id", len(out)))] = {
                "wave": wave.numpy().astype(np.float64),
                "features": x,
                "lens": lens,
            }
    for name, f in (feats or {}).items():
        out[name] = {"wave": vocode(vocoder, f, seed, suppress).numpy().astype(np.float64)}
    return out


def feature_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Reader-output feature differences (only when frame counts match)."""
    if a.shape != b.shape:
        return {"same_length": False}
    a, b = a[:, :85].double(), b[:, :85].double()
    both = (a[:, 81] > 0.5) & (b[:, 81] > 0.5)
    cents = 1200 / math.log(2) * (b[both, 80] - a[both, 80])
    return {
        "same_length": True,
        "mel_l1_nats": float((b[:, :80] - a[:, :80]).abs().mean()),
        "logf0_rmse_cents": float(cents.square().mean().sqrt()) if both.any() else float("nan"),
        "voicing_agreement": float(((a[:, 81] > 0.5) == (b[:, 81] > 0.5)).double().mean()),
        "energy_l1_nats": float((b[:, 84] - a[:, 84]).abs().mean()),
    }


def score(ref: dict, out: dict, world: bool = True) -> dict:
    res = {}
    for key, r in ref.items():
        o = out[key]
        m = {"audio": M.compare(r["wave"], o["wave"], world=world)}
        if "features" in r:
            m["features"] = feature_diff(r["features"], o["features"])
            if r["lens"].shape == o["lens"].shape:
                m["duration"] = M.duration_mae(r["lens"].numpy(), o["lens"].numpy())
        res[key] = m
    return res


def mean_metrics(per_input: dict, keys=None) -> dict:
    flat = [M.flatten(v) for v in per_input.values()]
    keys = keys or sorted(
        {
            k
            for f in flat
            for k, v in f.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    )
    out = {}
    for k in keys:
        vals = [f[k] for f in flat if isinstance(f.get(k), (int, float)) and math.isfinite(f[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


# ---------------------------------------------------------------------------
# driver


def run(
    reader=None,
    vocoder=None,
    profiles=None,
    items=(),
    feats=None,
    precisions=PRECISIONS,
    scopes=SCOPES,
    packed=None,
    seed=73,
    world=True,
    out=None,
) -> dict:
    """Run the experiment on in-memory FP32 models (``reader`` may be None for vocoder-only).

    ``packed`` is an optional ``(reader, vocoder, profiles, info)`` tuple from
    :func:`load_packed`; it is only synthesized as the dequantized baseline.
    """
    profiles = profiles or {}
    items = list(items)
    result = {"reference": None, "variants": {}, "packed_baseline": None}
    if vocoder is not None:
        # clone: state_dict() aliases the live parameters, which load_state_dict overwrites
        r_sd = _snapshot(reader) if reader is not None else None
        v_sd = _snapshot(vocoder)
        ref = synthesize(reader, profiles, vocoder, items, feats, seed)
        result["reference"] = {"weights": "fp32 checkpoint (pre-quantization)", "inputs": list(ref)}
        for scope in scopes:
            if scope != "vocoder" and reader is None:
                continue
            for p in precisions:
                if p == "fp32":
                    continue
                if reader is not None:
                    reader.load_state_dict(
                        quantize_state(r_sd, p) if scope in ("reader", "both") else r_sd
                    )
                vocoder.load_state_dict(
                    quantize_state(v_sd, p) if scope in ("vocoder", "both") else v_sd
                )
                got = synthesize(
                    reader, profiles, vocoder, items if reader is not None else (), feats, seed
                )
                per = score(ref, got, world)
                name = f"{scope}_{precision_label(p)}"
                result["variants"][name] = {
                    "scope": scope,
                    "precision": precision_label(p),
                    "per_input": per,
                    "mean": mean_metrics(per),
                }
                if out:
                    for key, o in got.items():
                        _write(Path(out) / "wavs" / name / f"{key}.wav", o["wave"])
        if reader is not None:
            reader.load_state_dict(r_sd)
        vocoder.load_state_dict(v_sd)
        if out:
            for key, o in ref.items():
                _write(Path(out) / "wavs" / "fp32" / f"{key}.wav", o["wave"])
    if packed is not None:
        p_reader, p_vocoder, p_profiles, info = packed
        got = synthesize(p_reader, p_profiles, p_vocoder, items, feats, seed)
        base = {
            "info": info,
            "describe": {k: M.describe(o["wave"], world=world) for k, o in got.items()},
        }
        if (
            vocoder is not None
            and _same_shapes(p_vocoder, vocoder)
            and (reader is None or _same_shapes(p_reader, reader))
        ):
            ref = synthesize(
                reader, profiles, vocoder, items if reader is not None else (), feats, seed
            )
            per = score(ref, {k: got[k] for k in ref}, world)
            result["variants"]["packed_dequantized"] = {
                "scope": "both" if reader is not None else "vocoder",
                "precision": f"packed {info['bits']}bit (distributed, dequantized)",
                "per_input": per,
                "mean": mean_metrics(per),
            }
        result["packed_baseline"] = base
        if out:
            for key, o in got.items():
                _write(Path(out) / "wavs" / "packed_dequantized" / f"{key}.wav", o["wave"])
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(analysis._clean(_strip(result)), indent=2))
        (out / "summary.md").write_text(summary_table(result) + "\n")
    return result


def _snapshot(net) -> dict:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def _strip(result):
    return json.loads(json.dumps(result, default=lambda o: None))


def _same_shapes(a, b) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(sa[k].shape == sb[k].shape for k in sa)


def _write(path: Path, wave) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(wave, dtype=np.float32), M.RATE, subtype="FLOAT")


SUMMARY_KEYS = (
    "audio.lsd_db",
    "audio.mr_stft.total",
    "audio.mcd_mel_db",
    "audio.f0.f0_rmse_cents_fine",
    "audio.f0.gpe",
    "audio.f0.vuv_error",
    "features.mel_l1_nats",
    "duration.mae_frames",
)


def summary_table(result: dict, keys=SUMMARY_KEYS) -> str:
    lines = [
        "Reference: FP32 checkpoint output (pre-quantization). Packed voices are dequantized baselines, not FP32.",
        "",
        "| variant | scope | precision | " + " | ".join(keys) + " |",
        "|" + "---|" * (len(keys) + 3),
    ]
    for name, v in result["variants"].items():
        vals = []
        for k in keys:
            x = v["mean"].get(k)
            vals.append("" if x is None or not math.isfinite(x) else f"{x:.3g}")
        lines.append(f"| {name} | {v['scope']} | {v['precision']} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_packed(source):
    """Load a distributed packed voice (name or .bin) as the dequantized baseline."""
    from darian import VOICES
    from darian.pack import unpack

    path = Path(VOICES[source][0] if source in VOICES else source)
    data = path.read_bytes()
    head = packed_header(data)
    reader, vocoder, profiles = unpack(data)
    info = {
        "path": str(path),
        "bits": head["bits"],
        "weights": f"distributed packed voice, {head['bits']}-bit block-quantized and dequantized; NOT FP32",
    }
    return reader.eval(), vocoder.eval(), profiles, info


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--reader-ckpt", help="FP32 reader checkpoint (ema-N.pt; args.json/profiles.json alongside)"
    )
    p.add_argument("--vocoder-ckpt", help="FP32 vocoder checkpoint (ema-N.pt; args.json alongside)")
    p.add_argument("--packed", help="packed voice name or .bin: dequantized baseline only")
    p.add_argument("--items", type=Path, help="JSON list of token records")
    p.add_argument("--text", nargs="*", default=[], help="English sentences (bundled lexicon)")
    p.add_argument(
        "--audio", nargs="*", default=[], help="recordings whose GT features drive the vocoder"
    )
    p.add_argument("--precisions", nargs="+", default=[str(x) for x in PRECISIONS])
    p.add_argument("--scopes", nargs="+", default=list(SCOPES), choices=SCOPES)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--no-world", action="store_true", help="skip WORLD/F0 metrics (faster)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not (a.vocoder_ckpt or a.packed):
        p.error("Give --vocoder-ckpt (FP32) and/or --packed")
    if a.reader_ckpt and not a.vocoder_ckpt:
        p.error("--reader-ckpt needs --vocoder-ckpt")
    reader, profiles = load_reader(a.reader_ckpt) if a.reader_ckpt else (None, {})
    vocoder = load_vocoder_ckpt(a.vocoder_ckpt) if a.vocoder_ckpt else None
    items = json.loads(a.items.read_text()) if a.items else []
    items += english_items(a.text) if a.text else []
    feats = {Path(f).stem: extract(load_audio(f)) for f in a.audio}
    precisions = [x if x.startswith("fp") else int(x) for x in a.precisions]
    packed = load_packed(a.packed) if a.packed else None
    if packed is not None and reader is None and vocoder is None:
        print("Packed voice only: producing the dequantized baseline (no FP32 reference, no variants).")
    run(
        reader,
        vocoder,
        profiles,
        items,
        feats,
        precisions,
        a.scopes,
        packed,
        a.seed,
        not a.no_world,
        a.out,
    )
    print((a.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
