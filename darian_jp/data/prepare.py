"""Prepare a Japanese corpus for Darian training.

Steps (each cached; rerunning only redoes what changed):

1. read the corpus transcript (:mod:`corpus`)
2. G2P every sentence to prosody symbols and tokens
3. assign train/dev/test splits with a fixed seed, keeping identical texts
   in one split, and report overlap with the fixed evaluation sentences
4. convert audio to 24 kHz mono FLAC (the source audio is never modified),
   optionally trimming long leading and trailing silence
5. extract acoustic features in parallel (``cond/<id>.npy``, float16)
6. drop anomalous clips (non-finite features, clipping, implausible speaking
   rate) and write ``manifest.jsonl``, ``texts.json`` and ``stats.json``

The output folder has the layout that ``darian.train_aligner`` and
``darian.align`` expect.
"""

import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..frontend.features import record
from ..frontend.g2p import g2p
from ..frontend.phonemes import FIRST_PHONE, NAMES
from . import corpus

RATE = 24000
HOP = 256
VERSION = 1


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def convert(src, dest, trim_db=None, margin=0.15):
    """Write ``src`` as 24 kHz mono 16-bit FLAC. Returns duration and peak."""
    import soundfile as sf
    from scipy.signal import resample_poly

    wave, rate = sf.read(src, dtype="float32", always_2d=True)
    wave = wave.mean(1)
    if rate != RATE:
        g = np.gcd(int(rate), RATE)
        wave = resample_poly(wave, RATE // g, int(rate) // g).astype(np.float32)
    if trim_db is not None and len(wave) > RATE // 2:
        frame = 240
        n = len(wave) // frame
        level = 10 * np.log10((wave[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
        loud = np.flatnonzero(level > level.max() - trim_db)
        if len(loud):
            pad = int(margin * RATE)
            a = max(0, loud[0] * frame - pad)
            b = min(len(wave), (loud[-1] + 1) * frame + pad)
            wave = wave[a:b]
    peak = float(np.abs(wave).max()) if len(wave) else 0.0
    tmp = Path(dest).with_suffix(".tmp.flac")
    sf.write(tmp, np.clip(wave, -1, 1), RATE, subtype="PCM_16")
    tmp.replace(dest)
    return len(wave) / RATE, peak


def _features(args):
    flac, dest = args
    import torch

    torch.set_num_threads(1)
    from darian.dataset import signal
    from darian.features import extract

    wave = signal(flac)
    z = extract(wave).numpy().astype(np.float16)
    ok = bool(np.isfinite(z).all())
    tmp = Path(dest).with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, z)
    tmp.replace(dest)
    voiced = float((z[:, 81] > 0.5).mean())
    return len(z), ok, voiced


def _audio(args):
    src, dest, trim = args
    return convert(src, dest, trim)


def split(records, seed, dev, test):
    """Assign splits. Records sharing a normalized text share a split."""
    from darian.languages import text_key

    groups = {}
    for r in records:
        groups.setdefault(text_key(r), []).append(r)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    names = {}
    for n, k in enumerate(keys):
        names[k] = "dev" if n < dev else "test" if n < dev + test else "train"
    for k, rows in groups.items():
        for r in rows:
            r["split"] = names[k]
    return records


def overlap(records, sentences):
    from darian.languages import text_key

    known = {text_key(r): r["i"] for r in records}
    hits = []
    for s in sentences:
        key = text_key({"lang": "ja", "text": s["text"]})
        if key in known:
            hits.append({"eval": s["id"], "corpus": known[key], "text": s["text"]})
    return hits


def load_sentences(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def prepare(cfg, limit=None, jobs=None, log=print):
    data = cfg["dataset"]
    out = Path(cfg["data"])
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "cond").mkdir(exist_ok=True)
    fset = data.get("fset", "full")
    backend = data.get("g2p", "openjtalk")
    gold = {}
    if data.get("labels"):
        from .labels import load as load_labels

        gold = load_labels(data["labels"])
    trim = data.get("trim_db", 40)
    jobs = jobs or int(data.get("jobs") or 0) or max(1, available_cpus() - 1)
    start = time.monotonic()

    rows = corpus.read(data["corpus"])
    if limit:
        rows = rows[:limit]
    log(f"corpus: {len(rows)} sentences")

    cache_path = out / "g2p.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    tag = _digest({"version": VERSION, "frontend": _frontend_version(backend), "g2p": backend,
                   "labels": len(gold)})
    if cache.get("_tag") != tag:
        cache = {"_tag": tag}
    failures = []
    records = []
    labelled = 0
    for r in rows:
        key = r["text"]
        if r["i"] in gold:
            cache[key] = {"symbols": gold[r["i"]], "removed": []}
            labelled += 1
        elif key not in cache:
            try:
                symbols, info = g2p(r["text"], backend=backend)
                cache[key] = {"symbols": symbols, "removed": info["removed"]}
            except Exception as error:  # noqa: BLE001 - report and skip the sentence
                failures.append({"i": r["i"], "error": str(error)})
                continue
        item = record(cache[key]["symbols"], fset, i=r["i"], text=r["text"])
        if r.get("style"):
            item["style"] = r["style"]
        item["source"] = r["wav"]
        records.append(item)
    _atomic(cache_path, json.dumps(cache, ensure_ascii=False))

    split(records, int(data.get("seed", 1234)), int(data.get("dev", 100)), int(data.get("test", 100)))
    sentences = load_sentences(cfg.get("eval_sentences", "configs/ja/eval_sentences.jsonl"))
    hits = overlap(records, sentences)
    if hits:
        log(f"warning: {len(hits)} evaluation sentences also occur in the corpus")

    todo = []
    for r in records:
        dest = out / "audio" / f"{r['i']}.flac"
        if not dest.is_file() or dest.stat().st_mtime < Path(r["source"]).stat().st_mtime:
            todo.append((r["source"], str(dest), trim))
    log(f"audio: converting {len(todo)} files with {jobs} processes")
    _parallel(_audio, todo, jobs, log)

    todo = []
    for r in records:
        dest = out / "cond" / f"{r['i']}.npy"
        flac = out / "audio" / f"{r['i']}.flac"
        if not dest.is_file() or dest.stat().st_mtime < flac.stat().st_mtime:
            todo.append((str(flac), str(dest)))
    log(f"features: extracting {len(todo)} files with {jobs} processes")
    _parallel(_features, todo, jobs, log)

    rejected = []
    lengths = []
    for r in records:
        z = np.load(out / "cond" / f"{r['i']}.npy", mmap_mode="r")
        frames = len(z)
        phones = sum(t >= FIRST_PHONE for t in r["tokens"])
        reason = None
        if not np.isfinite(np.asarray(z, dtype=np.float32)).all():
            reason = "non-finite features"
        elif frames < 2 * phones + 8:
            reason = "too fast for the aligner"
        elif phones and frames / phones > 40:
            reason = "too slow or long silence"
        elif (np.asarray(z[:, 81], dtype=np.float32) > 0.5).mean() < 0.15:
            reason = "almost no voicing"
        r["frames"] = frames
        if reason:
            rejected.append({"i": r["i"], "reason": reason, "split": r["split"]})
            r["split"] = "rejected"
        lengths.append(frames)
        r.pop("source", None)

    manifest = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    _atomic(out / "manifest.jsonl", manifest)
    texts = [{k: v for k, v in r.items() if k != "frames"} for r in records]
    _atomic(out / "texts.json", json.dumps(texts, ensure_ascii=False))
    stats = statistics(records, lengths)
    stats.update(
        version=VERSION,
        fset=fset,
        g2p=backend,
        frontend=_frontend_version(backend),
        labels=labelled,
        devoice=not gold,
        trim_db=trim,
        failures=failures,
        rejected=rejected,
        eval_overlap=hits,
        seconds=round(time.monotonic() - start, 1),
    )
    _atomic(out / "stats.json", json.dumps(stats, ensure_ascii=False, indent=1))
    log(
        "done: {train} train, {dev} dev, {test} test, {rejected} rejected, {hours:.2f} h".format(
            **stats["counts"], hours=stats["hours"]
        )
    )
    return stats


def _frontend_version(backend="openjtalk"):
    try:
        import importlib.util
        from importlib.metadata import version

        if backend == "mecari":
            return f"pymecari {version('pymecari')} prons_pitch"
        onnx = importlib.util.find_spec("onnxruntime") is not None
        return f"{version('pyopenjtalk-plus')}+onnx={onnx}"
    except Exception:  # noqa: BLE001
        return "unknown"


def available_cpus():
    """CPUs this process may use: affinity and the cgroup CPU quota (containers
    such as vast.ai often show every host CPU but allow only a share)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                n = min(n, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, n)


def _single_thread():
    """Worker initializer: one torch thread per process, so N workers do not
    start N x CPUs threads (which hits the container's thread limit)."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _parallel(fn, todo, jobs, log):
    if not todo:
        return
    if jobs <= 1:
        for n, item in enumerate(todo):
            fn(item)
            if n % 250 == 0:
                log(f"  {n}/{len(todo)}")
        return
    import multiprocessing

    # Spawned workers start clean interpreters that inherit this environment, so
    # numpy's BLAS pool is created with one thread when they import it.
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_single_thread) as pool:
            for n, _ in enumerate(pool.map(fn, todo, chunksize=4)):
                if n % 250 == 0:
                    log(f"  {n}/{len(todo)}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def statistics(records, lengths):
    counts = Counter(r["split"] for r in records)
    phones = Counter()
    for r in records:
        if r["split"] != "rejected":
            phones.update(NAMES.get(t, str(t)) for t in r["tokens"])
    frames = np.array(lengths) if lengths else np.zeros(1)
    return {
        "counts": {k: counts.get(k, 0) for k in ("train", "dev", "test", "rejected")},
        "hours": float(frames.sum() * HOP / RATE / 3600),
        "frames": {
            "min": int(frames.min()),
            "median": float(np.median(frames)),
            "max": int(frames.max()),
        },
        "phones": dict(phones.most_common()),
    }
