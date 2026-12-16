"""Command line: evaluate a trained Japanese configuration.

    python -m darian_jp.evaluate --config configs/ja/clear.yaml [--asr] [--out DIR]

1. Runs the sample stages of the configuration when they are missing
   (Experiment A reconstruction, FP32 and 5-bit evaluation sentences).
2. Scores the vocoder reconstruction of held-out audio against the original
   (LSD, MR-STFT, MCD, F0, V/UV, band energy) with
   :mod:`darian_jp.evaluation.metrics`.
3. With ``--asr``, transcribes the evaluation sentences with a Japanese
   Whisper model and reports CER on text and on kana readings (needs a GPU
   machine and the ``transformers`` package; the model downloads once).
4. Writes ``metrics.json``, ``report.md`` and comparison pages under
   ``$DARIAN_ARTIFACTS/<name>`` (default ``artifacts/<name>``).

Predicted MOS is not computed here; human ratings come from the blind test of
the comparison page.
"""

import json
import os
import shutil
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .config import load
from .data.prepare import load_sentences
from .training.pipeline import Pipeline

SAMPLE_STAGES = ("reconstruct", "samples_fp32", "samples_5bit", "pico_samples")


def reconstruction_metrics(folder):
    from .evaluation import metrics

    rows = {}
    for orig in sorted((folder / "original").glob("*.wav")):
        deg = folder / "vocoder" / orig.name
        if not deg.is_file():
            continue
        ref, out = metrics.load_wave(orig), metrics.load_wave(deg)
        rows[orig.stem] = metrics.flatten(metrics.compare(ref, out, align="frames", world=False))
    keys = sorted({k for r in rows.values() for k, v in r.items() if isinstance(v, (int, float))})
    mean = {k: float(np.nanmean([r[k] for r in rows.values() if isinstance(r.get(k), (int, float))])) for k in keys}
    return {"items": rows, "mean": mean, "count": len(rows)}


def asr_scores(folders, model_id, device=None):
    from .evaluation import asr

    transcriber = asr.WhisperTranscriber(model_id=model_id, device=device)
    out = {}
    for name, folder in folders.items():
        rows = [json.loads(x) for x in (folder / "samples.jsonl").read_text().splitlines() if x.strip()]
        items = []
        for r in rows:
            wave = asr.load_audio(folder / f"{r['id']}.wav") if hasattr(asr, "load_audio") else None
            if wave is None:
                import soundfile as sf

                y, rate = sf.read(folder / f"{r['id']}.wav", dtype="float32")
                wave = (y, rate)
            items.append((r["id"], wave[0], wave[1], r["text"]))
        results = asr.evaluate(items, transcriber)
        out[name] = {"summary": asr.corpus_cer(results), "utterances": [vars(x) for x in results]}
    return out


def main():
    p = ArgumentParser(prog="python -m darian_jp.evaluate")
    p.add_argument("--config", required=True)
    p.add_argument("--out")
    p.add_argument("--asr", action="store_true")
    p.add_argument("--asr-model", default="kotoba-tech/kotoba-whisper-v2.0")
    p.add_argument("--device")
    p.add_argument("--embed", action="store_true", help="Embed audio in the comparison pages")
    p.add_argument("--no-run", action="store_true", help="Do not run missing sample stages")
    a = p.parse_args()
    cfg = load(a.config)
    pipe = Pipeline(cfg)
    out = Path(a.out or Path(os.environ.get("DARIAN_ARTIFACTS", "artifacts")) / cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    stages = [s for s in SAMPLE_STAGES if s in pipe.stages]
    if not a.no_run:
        pipe.execute(stages, jobs=1)
    result = {"config": cfg.get("_path"), "run": str(pipe.run)}

    rec = pipe.out("reconstruct")
    if (rec / "original").is_dir():
        result["reconstruction"] = reconstruction_metrics(rec)
        (out / "reconstruction.json").write_text(json.dumps(result["reconstruction"], indent=1))

    samples = {s: pipe.out(s) for s in stages if s != "reconstruct" and (pipe.out(s) / "samples.jsonl").is_file()}
    if a.asr and samples:
        result["asr"] = asr_scores(samples, a.asr_model, a.device)

    from .evaluation.compare import build_page, spec_from_directory

    pages = out / "pages"
    if samples:
        root = out / "samples"
        texts = {r["id"]: r["text"] for r in load_sentences(cfg.get("eval_sentences", "configs/ja/eval_sentences.jsonl"))}
        for name, folder in samples.items():
            dest = root / name
            dest.mkdir(parents=True, exist_ok=True)
            for wav in folder.glob("*.wav"):
                shutil.copy2(wav, dest / wav.name)
        spec = spec_from_directory(root, title=f"{cfg['name']} evaluation sentences", texts=texts)
        result["samples_page"] = str(build_page(spec, pages / "samples", embed=a.embed))
    if (rec / "original").is_dir():
        spec = spec_from_directory(rec, title=f"{cfg['name']} vocoder reconstruction (Experiment A)")
        result["reconstruction_page"] = str(build_page(spec, pages / "reconstruction", embed=a.embed))

    models = out / "models"
    for stage, s in pipe.stages.items():
        if s.get("function") == "export" and "temp" not in stage:
            for f in list(pipe.out(stage).glob("*.bin")) + list(pipe.out(stage).glob("*.json")):
                if f.name != "done.json":
                    models.mkdir(exist_ok=True)
                    shutil.copy2(f, models / f.name)
    (out / "metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    lines = [f"# {cfg['name']} 評価", "", f"- run: `{pipe.run}`", ""]
    if "reconstruction" in result:
        m = result["reconstruction"]["mean"]
        lines += ["## Experiment A: 正解特徴量 → Vocoder", "", f"件数: {result['reconstruction']['count']}", ""]
        lines += [f"- {k}: {v:.4f}" for k, v in m.items() if any(t in k for t in ("lsd", "mcd", "mr_stft", "f0", "vuv"))]
    if "asr" in result:
        lines += ["", "## CER（ASR による推定。アクセントの誤りは測れない）", ""]
        for name, r in result["asr"].items():
            lines.append(f"- {name}: {json.dumps(r['summary'], ensure_ascii=False)}")
    lines += ["", "比較ページ: " + ", ".join(str(result.get(k, "")) for k in ("samples_page", "reconstruction_page"))]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "report.md")


if __name__ == "__main__":
    main()
