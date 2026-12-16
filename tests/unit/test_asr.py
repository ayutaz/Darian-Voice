"""Tests for the Japanese ASR / CER evaluation helpers.

No ASR model is loaded here: transcription is replaced by a test double that
returns preset strings.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from darian_jp.evaluation import asr
from darian_jp.evaluation.asr import (
    CERResult,
    cer,
    corpus_cer,
    edit_distance,
    evaluate,
    evaluate_files,
    normalize_text,
    prepare_audio,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class EchoTranscriberTestDouble:
    """Test double that returns preset strings in order, ignoring the audio.

    This is NOT an evaluation and NOT an ASR model: it only lets the tests
    exercise the scoring and bookkeeping code without loading Whisper. It
    records the sample rates it was called with.
    """

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.rates: list[int] = []

    def __call__(self, wave: np.ndarray, rate: int) -> str:
        self.rates.append(rate)
        return self._outputs.pop(0)


# -- normalisation ---------------------------------------------------------


def test_normalize_text_nfkc_full_width_digits_and_latin():
    assert normalize_text("１２３ＡＢＣ") == "123abc"
    assert normalize_text("ｶﾀｶﾅ") == "カタカナ"


def test_normalize_text_removes_punctuation_symbols_and_whitespace():
    assert normalize_text("「今日は、 良い天気です。」") == "今日は良い天気です"
    assert normalize_text("え？！ほんと…・〜♪ ★") == "えほんと"
    assert normalize_text("Hello, world!\n") == "helloworld"


def test_normalize_text_keeps_long_vowel_mark():
    assert normalize_text("コーヒー。") == "コーヒー"
    # Half-width long vowel mark becomes the full-width one under NFKC.
    assert normalize_text("ｺｰﾋｰ") == "コーヒー"


# -- metrics ---------------------------------------------------------------


def test_cer_identical_is_zero():
    assert cer("こんにちは", "こんにちは") == 0.0


def test_cer_one_substitution():
    assert edit_distance("こんにちは", "こんにちわ") == 1
    assert cer("こんにちは", "こんにちわ") == pytest.approx(1 / 5)


def test_cer_can_exceed_one_and_handles_empty_reference():
    assert cer("あ", "あいうえ") == pytest.approx(3.0)
    assert cer("", "") == 0.0
    assert cer("", "あい") == 2.0


def test_pure_python_fallback_matches(monkeypatch):
    pairs = [("", ""), ("kitten", "sitting"), ("今日は", "きょうは"), ("abc", "")]
    expected = [edit_distance(a, b) for a, b in pairs]
    monkeypatch.setattr(asr, "_Levenshtein", None)
    assert [edit_distance(a, b) for a, b in pairs] == expected == [0, 3, 3, 3]


def test_kana_cer_normalizes_orthographic_variation():
    pytest.importorskip("pyopenjtalk")
    assert asr.to_kana("今日は、") == "キョーワ"
    result = asr.score("u1", "今日は", "きょうは")
    assert result.cer_text > 0
    assert result.ref_kana == result.hyp_kana == "キョーワ"
    assert result.cer_kana == 0.0


# -- evaluate / corpus aggregation -----------------------------------------


def test_evaluate_and_corpus_cer_with_test_double():
    wave = np.zeros(1600, dtype=np.float32)
    items = [
        ("a", wave, 16000, "あいうえお"),  # 1 substitution / 5
        ("b", wave, 16000, "かき"),  # identical
        ("c", wave, 16000, "さ"),  # 1 insertion / 1
    ]
    double = EchoTranscriberTestDouble(["あいうえこ", "かき。", "さし"])
    results = evaluate(items, double, kana=False)

    assert [r.id for r in results] == ["a", "b", "c"]
    assert all(isinstance(r, CERResult) for r in results)
    assert [r.cer_text for r in results] == pytest.approx([0.2, 0.0, 1.0])
    assert all(r.cer_kana is None for r in results)

    summary = corpus_cer(results)
    assert summary["n"] == 3
    assert summary["cer_text_micro"] == pytest.approx(2 / 8)
    assert summary["cer_text_macro"] == pytest.approx((0.2 + 0.0 + 1.0) / 3)
    assert summary["cer_kana_micro"] is None


def test_corpus_cer_empty():
    assert corpus_cer([])["cer_text_micro"] is None


def test_prepare_audio_resamples_and_downmixes():
    stereo = np.ones((22050, 2), dtype=np.float32)
    out = prepare_audio(stereo, 22050)
    assert out.ndim == 1 and out.dtype == np.float32
    assert len(out) == 16000


def test_evaluate_files_writes_json(tmp_path):
    sf = pytest.importorskip("soundfile")
    rate = 22050
    t = np.arange(rate // 4) / rate
    sf.write(tmp_path / "u1.wav", (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        json.dumps({"id": "u1", "audio": "u1.wav", "text": "今日は"}, ensure_ascii=False) + "\n\n",
        encoding="utf-8",
    )
    out = tmp_path / "out" / "results.json"
    double = EchoTranscriberTestDouble(["今日は。"])

    results = evaluate_files(manifest, double, out, kana=False)

    assert double.rates == [rate]
    assert len(results) == 1 and results[0].cer_text == 0.0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["n"] == 1
    assert payload["summary"]["cer_text_micro"] == 0.0
    assert payload["utterances"][0]["hyp"] == "今日は。"


def test_whisper_transcriber_construction_is_lazy():
    t = asr.WhisperTranscriber(device="cpu")
    assert t.model_id == "kotoba-tech/kotoba-whisper-v2.0"
    assert asr.ALT_MODEL_ID == "openai/whisper-large-v3"
    assert t._pipe is None


def test_import_does_not_import_transformers():
    code = "import sys, darian_jp.evaluation.asr; assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)
