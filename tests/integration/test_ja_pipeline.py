"""End-to-end CPU smoke test of the Japanese pipeline on generated audio.

The audio is a synthetic harmonic signal whose length follows the phoneme
count. It exercises every stage (preparation, aligner, alignment, readers,
vocoders, distillation, mixing, balancing, export, synthesis); the resulting
voices are not speech and are not a quality result.
"""

import json
import math

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("pyworld")

SENTENCES = [
    "水を一杯ください。", "駅までの道を教えてください。", "この本はとても面白かったです。",
    "明日は朝から会議があります。", "猫が日なたで眠っている。", "この料理は少し辛いですね。",
    "宿題はもう終わりましたか？", "夜空に星がたくさん見えます。", "雨の日は家で映画を見ます。",
    "切手を三枚買ってきてください。", "今夜は早く寝ることにします。", "机の上を片付けてください。",
    "みんなで記念写真を撮りました。", "新しい靴を買いに行きました。", "お茶とお菓子を用意しました。",
    "森の中で鳥の声が聞こえた。", "週末は家族と山に登りました。", "バスの時刻表を確認しました。",
]


def tone(n_phones, seed):
    rng = np.random.default_rng(seed)
    rate = 24000
    n = int((n_phones * 9 + 40) * 256)
    t = np.arange(n) / rate
    f0 = 220 * np.exp(0.15 * np.sin(2 * math.pi * 0.7 * t + seed))
    phase = 2 * math.pi * np.cumsum(f0) / rate
    y = sum(np.sin(k * phase) / k for k in range(1, 12)) * 0.2
    gate = (np.sin(2 * math.pi * 5.5 * t) > -0.6).astype(float)
    y = y * gate + 0.01 * rng.standard_normal(n)
    y[: rate // 8] *= 0.02
    y[-rate // 8 :] *= 0.02
    return y.astype(np.float32)


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    from darian_jp.config import load
    from darian_jp.frontend.g2p import g2p
    from darian_jp.frontend.prosody import encode
    from darian_jp.inference.voice import JapaneseVoice
    from darian_jp.training.pipeline import Pipeline

    corpus = tmp_path / "corpus"
    (corpus / "wav").mkdir(parents=True)
    lines = []
    for k, text in enumerate(SENTENCES):
        key = f"t{k:03d}"
        phones = sum(t >= 17 for t in encode(g2p(text)[0])[0])
        sf.write(corpus / "wav" / f"{key}.wav", tone(phones, k), 24000)
        lines.append(f"{key}|{text}")
    (corpus / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    cfg_text = (root / "configs/ja/smoke.yaml").read_text()
    (tmp_path / "configs/ja").mkdir(parents=True)
    (tmp_path / "configs/ja/smoke.yaml").write_text(cfg_text)
    (tmp_path / "configs/ja/jsut.yaml").write_text((root / "configs/ja/jsut.yaml").read_text())
    (tmp_path / "configs/ja/eval_sentences.jsonl").write_text(
        (root / "configs/ja/eval_sentences.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "configs/ja/test.yaml").write_text(
        "extends: smoke.yaml\nname: test\ndata: data\nruns: runs\ndevice: cpu\nthreads: 1\n"
        "dataset:\n  corpus: {kind: list, transcript: corpus/transcript.txt, audio: corpus/wav}\n"
        "  dev: 3\n  test: 2\n  jobs: 1\n  limit: 0\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(root))
    pipe = Pipeline(load("configs/ja/test.yaml"), log=lambda *_: None)
    pipe.execute(["all"], jobs=2)
    assert all(row["done"] for row in pipe.listing())
    for name in ("export/clear-jp.bin", "nano_export/nano-jp.bin", "pico_export/pico-jp.bin"):
        path = tmp_path / "runs/test" / name
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["lang"] == "ja" and meta["bytes"] == path.stat().st_size
    voice = JapaneseVoice.packed(tmp_path / "runs/test/pico_export/pico-jp.bin")
    wave, info = voice.synthesize(phonemes="^ k o [ N n i ch i w a $")
    assert wave.isfinite().all() and info["seconds"] > 0.2
    # Rerunning skips every finished stage.
    assert pipe.execute(["all"], jobs=1) is not None
    samples = (tmp_path / "runs/test/samples_fp32/samples.jsonl").read_text().splitlines()
    assert len(samples) == 3
