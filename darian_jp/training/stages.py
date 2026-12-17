"""Builtin pipeline stages. Each takes ``(pipe, name, **params)``."""

import json
from pathlib import Path

import numpy as np
import torch

DEFAULT_SHARES = {"duration": 0.65, "prosody": 0.55, "before": 0.19, "pcond": 0.15}


def _save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _copy_meta(src_dir, dest_dir):
    for name in ("args.json", "profiles.json"):
        src = Path(src_dir) / name
        if src.is_file():
            (Path(dest_dir) / name).write_text(src.read_text())


def mix(pipe, name, previous, final, out, shares=None, default=0.05):
    """Blend two reader checkpoints layer by layer (TRAINING.md, Clear step 2).

    ``shares`` gives the contribution of ``previous`` for each top-level module.
    """
    shares = shares or DEFAULT_SHARES
    a = torch.load(previous, weights_only=True, map_location="cpu")
    b = torch.load(final, weights_only=True, map_location="cpu")
    for key, weight in b.items():
        if weight.is_floating_point():
            weight.lerp_(a[key], shares.get(key.split(".")[0], default))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _save(b, out)
    _copy_meta(Path(final).parent, out.parent)


def frontend_info(pipe):
    stats = pipe.data / "stats.json"
    info = json.loads(stats.read_text()) if stats.is_file() else {}
    dataset = pipe.cfg.get("dataset", {})
    backend = info.get("g2p") or dataset.get("g2p", "openjtalk")
    # jsut-label symbols carry no devoicing, so a labelled run is never devoiced.
    devoice = info.get("devoice", not dataset.get("labels"))
    return {"lang": "ja", "fset": info.get("fset", "full"), "g2p": backend, "devoice": devoice,
            "data": str(pipe.data)}


def export(pipe, name, reader, vocoder, out, bits=5, calibrate=False, takes=None, breath=None):
    """Pack a reader and vocoder into a voice file with a JSON sidecar."""
    from hashlib import sha256

    from darian.pack import bundle, unpack

    blob = bundle(reader, vocoder, int(bits), None, pipe.data if calibrate else None, takes, False, breath)
    unpack(blob)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(out)
    meta = dict(frontend_info(pipe), bits=int(bits), bytes=len(blob), sha256=sha256(blob).hexdigest())
    meta.update(reader=str(reader), vocoder=str(vocoder))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def synthesize(pipe, name, out, reader=None, vocoder=None, model=None, sentences=None, seed=73, limit=0):
    """Synthesize the fixed evaluation sentences."""
    from ..data.prepare import load_sentences
    from ..inference.voice import JapaneseVoice, write_wav

    info = frontend_info(pipe)
    fset, backend = info["fset"], info["g2p"]
    if model:
        voice = JapaneseVoice.open(model, fset=fset, g2p=backend)
    else:
        voice = JapaneseVoice.from_checkpoints(reader, vocoder, fset, g2p=backend)
    voice.devoice = info["devoice"]
    rows = load_sentences(sentences or pipe.cfg.get("eval_sentences", "configs/ja/eval_sentences.jsonl"))
    if limit:
        rows = rows[: int(limit)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for r in rows:
        wave, info = voice.synthesize(r["text"], seed=seed)
        write_wav(out / f"{r['id']}.wav", wave)
        peak = float(wave.abs().max())
        report.append(
            {"id": r["id"], "text": r["text"], "symbols": info["symbols"], "seconds": info["seconds"],
             "peak": peak, "timing": info["timing"]}
        )
    (out / "samples.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in report) + "\n")


def reconstruct(pipe, name, vocoder, out, split="test", count=20, seed=73):
    """Experiment A: ground-truth features of held-out audio through the vocoder."""
    import soundfile as sf

    from darian.dataset import signal
    from darian.features import HOP, RATE, mel
    from darian.say import load
    from darian.vocoder import make_vocoder

    net = load(vocoder, lambda model, **_: make_vocoder(model))
    texts = json.loads((pipe.data / "texts.json").read_text())
    rows = [r for r in texts if r["split"] == split][: int(count)]
    out = Path(out)
    (out / "original").mkdir(parents=True, exist_ok=True)
    (out / "vocoder").mkdir(parents=True, exist_ok=True)
    report = []
    with torch.inference_mode():
        for r in rows:
            y = signal(pipe.data / "audio" / f"{r['i']}.flac")
            z = torch.from_numpy(np.load(pipe.data / "cond" / f"{r['i']}.npy")).float()
            rng = torch.Generator().manual_seed(seed)
            noise = torch.randn(1, len(z) * HOP, generator=rng)
            phase = torch.rand(1, generator=rng)
            w = net(z[None], noise, phase, suppress=False)[0]
            n = min(len(w), len(y))
            sf.write(out / "original" / f"{r['i']}.wav", y[:n].numpy(), RATE, subtype="PCM_16")
            sf.write(out / "vocoder" / f"{r['i']}.wav", w[:n].clamp(-1, 1).numpy(), RATE, subtype="PCM_16")
            a, b = mel(y[:n]), mel(w[:n])
            report.append({"i": r["i"], "mel_l1": float((a - b).abs().mean()), "seconds": n / RATE})
    summary = {"split": split, "count": len(report), "mel_l1": float(np.mean([x["mel_l1"] for x in report]))}
    (out / "reconstruct.json").write_text(json.dumps({"summary": summary, "items": report}, indent=1))


def prepare(pipe, name, limit=None):
    """Prepare the dataset when ``stats.json`` is missing (cached otherwise)."""
    from ..data.prepare import prepare as run

    if (pipe.data / "stats.json").is_file() and (pipe.data / "texts.json").is_file():
        pipe.log(f"[{name}] using prepared data in {pipe.data}")
    else:
        run(pipe.cfg, limit or pipe.cfg.get("dataset", {}).get("limit"), log=pipe.log)
    # The pipeline writes frontend.json before preparing; refresh it from stats.json.
    (pipe.run / "frontend.json").write_text(json.dumps(frontend_info(pipe), indent=1))


def require(pipe, name, files):
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise FileNotFoundError("Missing teacher files: " + ", ".join(missing))


def balance(pipe, name, voice, reader, out, strength=0.89):
    """Correct the spectrum mean and covariance of the last reader layer."""
    from darian.balance import balance as run

    torch.set_num_threads(int(pipe.threads))
    state = torch.load(reader, weights_only=True, map_location="cpu")
    result = run(Path(voice).read_bytes(), pipe.data, state, float(strength))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    _save(result, out)
    _copy_meta(Path(reader).parent, Path(out).parent)
