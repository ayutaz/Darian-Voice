"""Command line: measure Japanese synthesis speed and size in Python.

    python -m darian_jp.benchmark --model runs/clear/export/clear-jp.bin [--repeats 3] [--threads 1]

Reports cold start (voice loading), first synthesis, warm p50/p95/p99 per
sentence, real-time factor, per-stage times (frontend, reader, vocoder, WAV
encoding), peak RSS, parameter counts and the separate sizes of the voice
file and the Japanese dictionary. Results depend on the machine; the report
records it.
"""

import io
import json
import platform
import resource
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch


def dictionary_bytes():
    try:
        import pyopenjtalk

        root = Path(pyopenjtalk.__file__).parent
        dic = [p for p in root.rglob("*.dic")]
        return sum(p.stat().st_size for p in dic), str(dic[0].parent) if dic else None
    except Exception:  # noqa: BLE001
        return None, None


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


def run(model, vocoder=None, sentences="configs/ja/eval_sentences.jsonl", repeats=3, threads=1, phonemes=False):
    import soundfile as sf

    from .data.prepare import load_sentences
    from .inference.voice import JapaneseVoice

    torch.set_num_threads(threads)
    t = time.perf_counter()
    voice = JapaneseVoice.open(model, vocoder)
    cold_ms = (time.perf_counter() - t) * 1000
    rows = load_sentences(sentences)
    # Phoneme input uses the voice's own frontend (sidecar g2p backend and devoicing).
    inputs = [(r["id"], voice.symbols(text=r["text"])[0] if phonemes else r["text"]) for r in rows]
    first = None
    results = []
    for rep in range(repeats + 1):
        for key, x in inputs:
            kwargs = {"phonemes": x} if phonemes else {"text": x}
            wave, info = voice.synthesize(**kwargs)
            buf = io.BytesIO()
            t = time.perf_counter()
            sf.write(buf, wave.numpy(), 24000, format="WAV", subtype="PCM_16")
            info["timing"]["wav_ms"] = (time.perf_counter() - t) * 1000
            if first is None:
                first = info["timing"]["total_ms"]
            if rep:
                results.append({"id": key, "seconds": info["seconds"], **info["timing"]})
    total = np.array([r["total_ms"] for r in results])
    audio = sum(r["seconds"] for r in results)
    params = {
        "reader": sum(p.numel() for p in voice.reader.parameters()),
        "vocoder": sum(p.numel() for p in voice.vocoder.parameters()),
    }
    dic, dic_path = dictionary_bytes()
    size = Path(model).stat().st_size if not vocoder else None
    return {
        "model": str(model),
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
                    "torch": torch.__version__, "threads": threads},
        "input": "phonemes" if phonemes else "text",
        "cold_start_ms": cold_ms,
        "first_ms": first,
        "warm_ms": {q: float(np.percentile(total, q)) for q in (50, 95, 99)},
        "stage_ms_mean": {k: float(np.mean([r[k] for r in results])) for k in ("frontend_ms", "reader_ms", "vocoder_ms", "wav_ms")},
        "audio_seconds": audio,
        "rtf": float(total.sum() / 1000 / audio),
        "realtime_x": float(audio / (total.sum() / 1000)),
        "peak_rss_mb": peak_rss_mb(),
        "params": params,
        "sizes": {"voice_bytes": size, "dictionary_bytes": dic, "dictionary_path": dic_path,
                  "note": "Python inference; the native engine is smaller and is measured separately."},
        "sentences": len(rows),
        "repeats": repeats,
    }


def main():
    p = ArgumentParser(prog="python -m darian_jp.benchmark")
    p.add_argument("--model", required=True)
    p.add_argument("--vocoder")
    p.add_argument("--sentences", default="configs/ja/eval_sentences.jsonl")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--phonemes", action="store_true", help="Time synthesis from phonemes (no G2P)")
    p.add_argument("--out")
    a = p.parse_args()
    info = run(a.model, a.vocoder, a.sentences, a.repeats, a.threads, a.phonemes)
    text = json.dumps(info, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
