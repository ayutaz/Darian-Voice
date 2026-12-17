"""Make a synthetic single-speaker corpus with Irodori-TTS v5 (MIT, Aratako).

Runs in the Irodori-TTS virtual environment on the instance, not in the Darian one:

    /workspace/irodori/Irodori-TTS/.venv/bin/python scripts/vast/irodori/generate.py pilot --out DIR
    /workspace/irodori/Irodori-TTS/.venv/bin/python scripts/vast/irodori/generate.py corpus \
        --voice DIR/voice_b/reference.wav --texts texts.txt --out CORPUS

``pilot`` designs a few fictional voices from Voice captions (no reference audio, so no
real person is cloned), writes a reference recording for each and reads test sentences
by cloning that reference, so the voice stays the same from sentence to sentence.
``corpus`` reads every line of ``--texts`` (``id|text``) with one chosen reference and
writes ``wav/<id>.wav`` and ``transcript.txt`` (``id|text``) for darian_jp.prepare
(corpus kind ``list``). Finished files are skipped, so the command can be restarted.

Irodori-TTS model card ethical restrictions apply to the outputs: no cloning or
impersonation of real people, no misleading synthetic speech.
"""

import argparse
import json
import time
from pathlib import Path

VOICES = {
    "voice_a": "落ち着いた明るさのある20代の女性の声。はっきりとした発音で、聞き取りやすいナレーター風の話し方。",
    "voice_b": "柔らかく優しい声の若い女性。自然で穏やかな話し方。",
    "voice_c": "落ち着いた低めの声の30代の男性。穏やかで聞き取りやすい話し方。",
}
STYLE = "普通の速さで、落ち着いて丁寧に読み上げる。"
REFERENCE_TEXT = (
    "こんにちは。今日は、私の声を聞いていただきありがとうございます。"
    "春になると、川沿いの桜が少しずつ咲き始め、町はやわらかな色に包まれます。"
    "朝の散歩のあとに温かいお茶を飲むのが、私のささやかな楽しみです。"
)
TEST = [
    "こんにちは、今日はいい天気ですね。",
    "明日の会議は午後三時からです。",
    "えっ、もうそんな時間なの？",
    "駅までの道を教えていただけますか。",
    "CPUとGPUの性能を比較します。",
]


def runtime(precision):
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, download_hf_checkpoint

    checkpoint = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small")
    key = RuntimeKey(checkpoint=checkpoint, model_device="cuda", codec_device="cuda", model_precision=precision)
    return InferenceRuntime.from_key(key)


def save(path, result):
    from irodori_tts.inference_runtime import save_wav

    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(str(path), result.audio, result.sample_rate)
    return result.audio.shape[-1] / result.sample_rate


def pilot(a):
    from irodori_tts.inference_runtime import SamplingRequest

    rt = runtime(a.precision)
    out = Path(a.out)
    report = {}
    for name, caption in VOICES.items():
        t = time.perf_counter()
        ref = rt.synthesize(SamplingRequest(text=REFERENCE_TEXT, voice_caption=caption, style_caption=STYLE, seed=a.seed))
        ref_seconds = save(out / name / "reference.wav", ref)
        requests = [
            SamplingRequest(text=text, ref_wav=str(out / name / "reference.wav"), style_caption=STYLE, seed=a.seed + i)
            for i, text in enumerate(TEST)
        ]
        t1 = time.perf_counter()
        results = rt.synthesize_batch(requests)
        batch_s = time.perf_counter() - t1
        seconds = [save(out / name / f"test_{i:02d}.wav", r) for i, r in enumerate(results)]
        report[name] = {"caption": caption, "reference_s": ref_seconds, "test_s": seconds,
                        "batch_wall_s": batch_s, "rtf": batch_s / sum(seconds),
                        "total_wall_s": time.perf_counter() - t}
        print(name, json.dumps(report[name], ensure_ascii=False), flush=True)
    (out / "pilot.json").write_text(json.dumps({"style": STYLE, "reference_text": REFERENCE_TEXT, "test": TEST,
                                                "voices": report}, ensure_ascii=False, indent=1))


def corpus(a):
    from irodori_tts.inference_runtime import SamplingRequest

    rows = []
    for line in Path(a.texts).read_text(encoding="utf-8").splitlines():
        if "|" in line:
            key, text = line.split("|", 1)
            rows.append((key.strip(), text.strip()))
    out = Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    todo = [(k, t) for k, t in rows if not (out / "wav" / f"{k}.wav").is_file()]
    print(f"{len(rows)} sentences, {len(todo)} to synthesize", flush=True)
    rt = runtime(a.precision)
    done_s, start = 0.0, time.perf_counter()
    for n in range(0, len(todo), a.batch):
        chunk = todo[n : n + a.batch]
        requests = [SamplingRequest(text=t, ref_wav=a.voice, style_caption=STYLE, seed=a.seed + int(k.split("_")[-1]))
                    for k, t in chunk]
        for (k, _), r in zip(chunk, rt.synthesize_batch(requests), strict=True):
            done_s += save(out / "wav" / f"{k}.wav", r)
        wall = time.perf_counter() - start
        print(f"{n + len(chunk)}/{len(todo)} audio {done_s / 3600:.2f} h wall {wall / 60:.1f} min "
              f"rtf {wall / max(done_s, 1e-9):.3f}", flush=True)
    finished = [(k, t) for k, t in rows if (out / "wav" / f"{k}.wav").is_file()]
    (out / "transcript.txt").write_text("".join(f"{k}|{t}\n" for k, t in finished), encoding="utf-8")
    (out / "source.json").write_text(json.dumps({
        "generator": "Aratako/Irodori-TTS-v5-Small (MIT)", "reference": a.voice, "style_caption": STYLE,
        "texts": a.texts, "seed": a.seed, "precision": a.precision, "count": len(finished)}, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "corpus"])
    p.add_argument("--out", required=True)
    p.add_argument("--voice", help="reference wav chosen from the pilot (corpus mode)")
    p.add_argument("--texts", help="id|text lines (corpus mode)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--precision", default="bf16", choices=["fp32", "bf16"])
    a = p.parse_args()
    (pilot if a.mode == "pilot" else corpus)(a)


if __name__ == "__main__":
    main()
