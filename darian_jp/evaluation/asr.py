"""ASR-based intelligibility evaluation (character error rate) for Japanese speech.

Synthesised utterances are transcribed with a Japanese ASR model (by default
``kotoba-tech/kotoba-whisper-v2.0``; ``openai/whisper-large-v3`` is the
alternative, see :data:`ALT_MODEL_ID`) and the transcript is compared with the
input text. Two character error rates are reported per utterance:

(a) ``cer_text``: CER on the raw text after :func:`normalize_text`, i.e. Unicode
    NFKC followed by removal of all punctuation, symbols and whitespace. This
    is sensitive to orthography: an ASR transcript that writes ``きょう`` for a
    reference ``今日`` is counted as two errors even though the audio was right.
(b) ``cer_kana``: CER on the katakana *reading* of both strings, obtained with
    ``pyopenjtalk.g2p(text, kana=True)`` (:func:`to_kana`). This removes most
    kanji/kana orthographic variation (``今日`` and ``きょう`` both become
    ``キョー``), so it is the closer measure of what was actually pronounced.

Known confounds, which must be kept in mind when reading the numbers:

* pyopenjtalk reading errors. The kana CER relies on pyopenjtalk reading both
  the reference and the hypothesis. A misread of the reference (wrong reading
  of a name, of a heteronym such as ``行った``, of a number) and a misread of the
  hypothesis both appear as errors, or can cancel each other out, without
  having anything to do with the audio.
* ASR model bias. The recogniser has a language model; it may "repair"
  mispronounced words into fluent text (under-counting errors), or fail on
  rare words, names and unusual styles that are pronounced correctly
  (over-counting). Scores are only comparable across systems evaluated with
  the same ASR model, settings and text set.
* Scope. CER measures intelligibility (can the words be recovered from the
  audio), not naturalness, prosody, pitch accent correctness or speaker
  similarity. A monotone or wrongly accented voice can reach a CER of zero.

CER is ``edit_distance(ref, hyp) / max(len(ref), 1)``. Because insertions are
counted, it is not bounded by 1: a hypothesis much longer than the reference
(for example a hallucinating ASR model) can give a CER above 1.

The ASR backend (:class:`WhisperTranscriber`) needs ``transformers`` and
``torch`` and is meant to run on the GPU machine. They are imported lazily, on
the first transcription, so importing this module (and using the text and
metric helpers) does not import them.

Command line::

    python -m darian_jp.evaluation.asr --manifest m.jsonl --out results.json \\
        [--model kotoba-tech/kotoba-whisper-v2.0] [--device cuda]

The manifest is JSON Lines with one ``{"id", "audio", "text"}`` object per line;
relative audio paths are resolved against the manifest's directory.
"""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

try:  # rapidfuzz is a small C extension; fall back to pure Python if absent.
    from rapidfuzz.distance import Levenshtein as _Levenshtein
except ImportError:  # pragma: no cover - exercised only without rapidfuzz
    _Levenshtein = None

DEFAULT_MODEL_ID = "kotoba-tech/kotoba-whisper-v2.0"
ALT_MODEL_ID = "openai/whisper-large-v3"
ASR_SAMPLE_RATE = 16_000

# Characters removed in addition to the Unicode P* / S* / whitespace categories.
# After NFKC almost all Japanese punctuation is already category P* or S*
# (、。「」『』・〜…), so this set is a safety net that documents intent. The
# long vowel mark ー (U+30FC) is category Lm and is part of the word
# (``コーヒー``); it is deliberately NOT in this set and is kept.
_EXTRA_REMOVE = frozenset("、。，．「」『』（）［］【】〈〉《》・…‥〜～！？’‘”“\u200b\ufeff")
_LONG_VOWEL = "\u30fc"  # ー (KATAKANA-HIRAGANA PROLONGED SOUND MARK)


# --------------------------------------------------------------------------
# ASR backends
# --------------------------------------------------------------------------


class Transcriber(Protocol):
    """Anything that turns a mono waveform into a transcript."""

    def __call__(self, wave: np.ndarray, rate: int) -> str: ...


def prepare_audio(wave: np.ndarray, rate: int, target_rate: int = ASR_SAMPLE_RATE) -> np.ndarray:
    """Return ``wave`` as mono float32 at ``target_rate``.

    Multi-channel input of shape ``(samples, channels)`` (the soundfile layout)
    is averaged to mono. Resampling uses ``scipy.signal.resample_poly`` with the
    rate ratio reduced by its greatest common divisor.
    """
    audio = np.asarray(wave, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError(f"expected a 1-D or (samples, channels) waveform, got shape {audio.shape}")
    if rate <= 0:
        raise ValueError(f"sample rate must be positive, got {rate}")
    if rate != target_rate:
        from scipy.signal import resample_poly

        g = math.gcd(int(rate), int(target_rate))
        audio = resample_poly(audio, target_rate // g, int(rate) // g).astype(np.float32)
    return audio


class WhisperTranscriber:
    """Whisper-family ASR through the Hugging Face ``transformers`` pipeline.

    Intended to run on the GPU machine: the default model
    (``kotoba-tech/kotoba-whisper-v2.0``, a distilled Japanese Whisper) is
    downloaded from the Hugging Face Hub on first use. ``transformers`` and
    ``torch`` are imported lazily when the first utterance is transcribed, so
    constructing this object is cheap and does not load anything.

    Args:
        model_id: Hub id or local path of the model. See :data:`ALT_MODEL_ID`.
        device: ``"cuda"``, ``"cuda:0"``, ``"cpu"``... ``None`` picks CUDA when
            available, else CPU.
        dtype: torch dtype or its name (``"float16"``). ``None`` uses float16
            on CUDA and float32 otherwise.
        language: Whisper language token passed in ``generate_kwargs``.
        batch_size: batch size used by :meth:`transcribe_many`.
        chunk_length_s: optional long-form chunking (seconds); ``None`` means
            each utterance is decoded in one 30 s window, which is right for
            TTS sentences.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        dtype: Any = None,
        language: str = "ja",
        batch_size: int = 8,
        chunk_length_s: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.language = language
        self.batch_size = batch_size
        self.chunk_length_s = chunk_length_s
        self._pipe: Any = None

    def _pipeline(self) -> Any:
        if self._pipe is None:
            import torch
            from transformers import pipeline

            device = self.device
            if device is None:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            dtype = self.dtype
            if dtype is None:
                dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
            elif isinstance(dtype, str):
                dtype = getattr(torch, dtype)
            kwargs: dict[str, Any] = {}
            if self.chunk_length_s is not None:
                kwargs["chunk_length_s"] = self.chunk_length_s
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_id,
                device=device,
                torch_dtype=dtype,
                **kwargs,
            )
        return self._pipe

    def _generate_kwargs(self) -> dict[str, str]:
        return {"language": self.language, "task": "transcribe"}

    def __call__(self, wave: np.ndarray, rate: int) -> str:
        return self.transcribe_many([(wave, rate)])[0]

    def transcribe_many(self, audios: Sequence[tuple[np.ndarray, int]]) -> list[str]:
        """Transcribe several ``(wave, rate)`` pairs in batches of ``batch_size``."""
        if not audios:
            return []
        pipe = self._pipeline()
        inputs = [{"raw": prepare_audio(w, r), "sampling_rate": ASR_SAMPLE_RATE} for w, r in audios]
        outputs = pipe(inputs, batch_size=self.batch_size, generate_kwargs=self._generate_kwargs())
        return [str(o["text"]).strip() for o in outputs]


# --------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------


def normalize_text(s: str) -> str:
    """Normalise text for character error rate.

    Steps and choices:

    1. Unicode NFKC: full-width ASCII becomes half-width (``１２３`` -> ``123``,
       ``ＡＢ`` -> ``AB``), half-width katakana becomes full-width
       (``ｶﾀｶﾅ`` -> ``カタカナ``, ``ｰ`` -> ``ー``), compatibility characters are
       decomposed. Hiragana and katakana are NOT folded into each other, and
       kanji are not converted; that is what :func:`to_kana` is for.
    2. Case folding, so Latin letters in either string compare case-blind.
    3. Removal of every character in Unicode categories P* (punctuation) and
       S* (symbols), all whitespace (Z* and ``str.isspace``), control and
       format characters (Cc, Cf), plus the explicit Japanese punctuation set
       ``_EXTRA_REMOVE`` (、。「」・… and friends). Punctuation is not
       pronounced, and ASR models insert it inconsistently.
    4. The long vowel mark ``ー`` is kept: it is category Lm (a letter), it is
       pronounced (it lengthens the vowel) and it is part of the spelling of
       words such as ``コーヒー``.

    Digits are kept as digits; ``3`` and ``三`` therefore differ in text CER
    (the kana CER reads both).
    """
    out = []
    for ch in unicodedata.normalize("NFKC", s).casefold():
        if ch == _LONG_VOWEL:
            out.append(ch)
            continue
        if ch.isspace() or ch in _EXTRA_REMOVE:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in "PSZ" or cat in ("Cc", "Cf"):
            continue
        out.append(ch)
    return "".join(out)


def to_kana(s: str) -> str:
    """Return the katakana reading of ``s`` according to pyopenjtalk.

    ``pyopenjtalk.g2p(text, kana=True)`` gives katakana with the long vowel
    written as ``ー`` (``今日は`` -> ``キョーワ``; note that the particle は is
    read ワ). Its output may contain punctuation such as ``、`` or ``’``; that is
    stripped with :func:`normalize_text`. pyopenjtalk is imported lazily.
    """
    text = normalize_text(s)
    if not text:
        return ""
    import pyopenjtalk

    return normalize_text(pyopenjtalk.g2p(text, kana=True))


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def _levenshtein_py(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings, counted in characters.

    Uses ``rapidfuzz.distance.Levenshtein.distance`` when rapidfuzz is installed
    and an equivalent pure-Python dynamic programme otherwise.
    """
    if _Levenshtein is not None:
        return int(_Levenshtein.distance(a, b))
    return _levenshtein_py(a, b)


def cer(ref: str, hyp: str) -> float:
    """Character error rate ``edit_distance(ref, hyp) / max(len(ref), 1)``.

    The strings are compared as given (normalise them first). Insertions count
    as errors, so CER is not bounded by 1: a hypothesis much longer than the
    reference gives a CER above 1. An empty reference with an empty hypothesis
    gives 0; with a non-empty hypothesis it gives ``len(hyp)``.
    """
    return edit_distance(ref, hyp) / max(len(ref), 1)


@dataclass
class CERResult:
    """Per-utterance CER result.

    ``ref`` and ``hyp`` are the raw strings; ``ref_norm`` / ``hyp_norm`` are
    their :func:`normalize_text` forms on which ``cer_text`` is computed;
    ``ref_kana`` / ``hyp_kana`` are the :func:`to_kana` readings on which
    ``cer_kana`` is computed. The ``*_errors`` / ``*_len`` fields keep the edit
    distance and reference length so that corpus-level CER can be
    micro-averaged. Kana fields are ``None`` when kana scoring is disabled.
    """

    id: str
    ref: str
    hyp: str
    cer_text: float
    cer_kana: float | None
    ref_kana: str | None
    hyp_kana: str | None
    ref_norm: str = ""
    hyp_norm: str = ""
    text_errors: int = 0
    text_len: int = 0
    kana_errors: int | None = None
    kana_len: int | None = None


def score(utt_id: str, ref: str, hyp: str, kana: bool = True) -> CERResult:
    """Compute text CER and (optionally) kana CER for one reference/hypothesis pair."""
    ref_norm, hyp_norm = normalize_text(ref), normalize_text(hyp)
    text_errors = edit_distance(ref_norm, hyp_norm)
    result = CERResult(
        id=str(utt_id),
        ref=ref,
        hyp=hyp,
        cer_text=text_errors / max(len(ref_norm), 1),
        cer_kana=None,
        ref_kana=None,
        hyp_kana=None,
        ref_norm=ref_norm,
        hyp_norm=hyp_norm,
        text_errors=text_errors,
        text_len=len(ref_norm),
    )
    if kana:
        ref_kana, hyp_kana = to_kana(ref), to_kana(hyp)
        kana_errors = edit_distance(ref_kana, hyp_kana)
        result.ref_kana = ref_kana
        result.hyp_kana = hyp_kana
        result.kana_errors = kana_errors
        result.kana_len = len(ref_kana)
        result.cer_kana = kana_errors / max(len(ref_kana), 1)
    return result


def corpus_cer(results: Sequence[CERResult]) -> dict[str, Any]:
    """Aggregate per-utterance results.

    ``*_micro`` is the corpus CER: total edit distance divided by total
    reference length (long utterances weigh more). ``*_macro`` is the plain
    mean of per-utterance CERs (every utterance weighs the same, so short ones
    with a single error can dominate). Kana values are ``None`` when no result
    has kana scores.
    """
    n = len(results)
    summary: dict[str, Any] = {
        "n": n,
        "cer_text_micro": None,
        "cer_text_macro": None,
        "cer_kana_micro": None,
        "cer_kana_macro": None,
    }
    if n == 0:
        return summary
    text_errors = sum(r.text_errors for r in results)
    text_len = sum(r.text_len for r in results)
    summary["cer_text_micro"] = text_errors / max(text_len, 1)
    summary["cer_text_macro"] = float(np.mean([r.cer_text for r in results]))
    kana = [r for r in results if r.cer_kana is not None]
    if kana:
        kana_errors = sum(r.kana_errors or 0 for r in kana)
        kana_len = sum(r.kana_len or 0 for r in kana)
        summary["cer_kana_micro"] = kana_errors / max(kana_len, 1)
        summary["cer_kana_macro"] = float(np.mean([r.cer_kana for r in kana]))
    return summary


# --------------------------------------------------------------------------
# Evaluation drivers
# --------------------------------------------------------------------------


def evaluate(
    items: Iterable[tuple[str, np.ndarray, int, str]],
    transcriber: Transcriber,
    kana: bool = True,
) -> list[CERResult]:
    """Transcribe and score ``(id, wave, rate, ref_text)`` items in order.

    If the transcriber has a ``transcribe_many`` method and a ``batch_size``
    attribute (as :class:`WhisperTranscriber` does), items are transcribed in
    batches of that size; otherwise it is called once per utterance.
    """
    many = getattr(transcriber, "transcribe_many", None)
    batch_size = int(getattr(transcriber, "batch_size", 1) or 1)
    results: list[CERResult] = []
    pending: list[tuple[str, np.ndarray, int, str]] = []

    def flush() -> None:
        if many is not None and len(pending) > 1:
            hyps = many([(wave, rate) for _, wave, rate, _ in pending])
        else:
            hyps = [transcriber(wave, rate) for _, wave, rate, _ in pending]
        for (utt_id, _, _, ref_text), hyp in zip(pending, hyps, strict=True):
            results.append(score(utt_id, ref_text, hyp, kana=kana))
        pending.clear()

    for item in items:
        pending.append(item)
        if many is None or len(pending) >= batch_size:
            flush()
    if pending:
        flush()
    return results


def read_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    """Read a JSONL manifest of ``{"id", "audio", "text"}`` objects.

    Blank lines are skipped. Relative ``audio`` paths are resolved against the
    manifest's directory.
    """
    path = Path(manifest_path)
    entries = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            missing = {"id", "audio", "text"} - entry.keys()
            if missing:
                raise ValueError(f"{path}:{lineno}: missing keys {sorted(missing)}")
            audio = Path(entry["audio"])
            if not audio.is_absolute():
                audio = path.parent / audio
            entries.append({"id": str(entry["id"]), "audio": str(audio), "text": entry["text"]})
    return entries


def evaluate_files(
    manifest_path: str | Path,
    transcriber: Transcriber,
    out_json: str | Path | None = None,
    kana: bool = True,
) -> list[CERResult]:
    """Evaluate the utterances listed in a JSONL manifest; optionally write JSON.

    The output JSON has ``summary`` (see :func:`corpus_cer`), ``model`` (the
    transcriber's ``model_id`` if it has one) and ``utterances`` (one object
    per :class:`CERResult`).
    """
    import soundfile as sf

    entries = read_manifest(manifest_path)

    def items() -> Iterable[tuple[str, np.ndarray, int, str]]:
        for entry in entries:
            wave, rate = sf.read(entry["audio"], dtype="float32", always_2d=False)
            yield entry["id"], wave, int(rate), entry["text"]

    results = evaluate(items(), transcriber, kana=kana)
    if out_json is not None:
        payload = {
            "manifest": str(manifest_path),
            "model": getattr(transcriber, "model_id", None),
            "summary": corpus_cer(results),
            "utterances": [asdict(r) for r in results],
        }
        out = Path(out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m darian_jp.evaluation.asr",
        description="Transcribe synthesised Japanese audio with Whisper and report CER.",
    )
    parser.add_argument("--manifest", required=True, help="JSONL with id, audio, text per line")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"ASR model (alt: {ALT_MODEL_ID})")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, cpu (default: auto)")
    parser.add_argument("--dtype", default=None, help="float16, bfloat16, float32 (default: auto)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-kana", action="store_true", help="skip the pyopenjtalk kana CER")
    args = parser.parse_args(argv)

    transcriber = WhisperTranscriber(
        model_id=args.model, device=args.device, dtype=args.dtype, batch_size=args.batch_size
    )
    results = evaluate_files(args.manifest, transcriber, args.out, kana=not args.no_kana)
    print(json.dumps(corpus_cer(results), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
