# CLAUDE.md — Darian-Voice-jp

Japanese fork of [Darian](https://github.com/AustinAWay/Darian-Voice), a 24 kHz
English TTS with 0.1–0.75 M parameters. Goal: 50 KB–1 MB Japanese voices
(Pico-JP, Nano-JP, Clear-JP) with reproducible training, Python/C++/WASM/ESP32
inference, and a study of why ultra-light voices sound "muddy" (濁り).

Start every session with `docs/handoff.md` (current state, next commands),
then `docs/roadmap.md`. Record experiments in `docs/experiments.md`.

## Roles of the two machines

| Mac (Apple Silicon) | vast.ai (NVIDIA GPU, rented by the user) |
| --- | --- |
| code, tests, docs, CPU smoke tests (a few steps), English/Japanese CPU inference, C++/WASM builds, comparison pages, remote control | dataset download (JSUT), feature extraction, all real training, GPU evaluation (ASR CER) |

On the Mac: no CUDA setup, no MPS work, no long or large CPU training, no
large dataset downloads. Never rent, start, stop or delete instances, never
upload models or data anywhere, and never change repository visibility without
the user's explicit approval. Do not push to upstream (AustinAWay).

## Layout

- `darian/` — original implementation (English). Changes are kept minimal and
  English output stays identical: new `darian/languages.py` dispatches
  per-record language and is called from `dataset.py`, `prepare.py`,
  `align.py`, `train_aligner.py`, `train_echo.py` and `pack.py`; the trainer
  gained `--device/--amp/--keep/--milestones/--tensorboard`, `monitor.py`
  (metrics.jsonl, progress.json, done.json) and `precision.py` (FP32 DSP under
  autocast), touching `train_*.py`, `vocoder.py`, `critic.py`, `joint.py`,
  `dynamics.py`; the Japanese native engine adds `japanese.h` and friends.
- `darian_jp/` — Japanese extension: `frontend/` (normalize, G2P via
  pyopenjtalk-plus or Google Mecari (pymecari, default), prosody symbols, ID table, 36-dim accent features),
  `data/` (corpus readers, preparation), `training/` (YAML pipeline, builtin
  stages), `inference/`, `evaluation/` (metrics, ASR CER, comparison page),
  `experiments/` (A: vocoder reconstruction, B: quantization, F: bands).
  CLIs: `python -m darian_jp.{g2p,prepare,train,status,cost,evaluate,export,infer,benchmark,compare}`.
- `configs/ja/` — `jsut.yaml` (data), `clear.yaml`, `nano.yaml`, `pico.yaml`,
  `smoke.yaml` (GPU smoke on a JSUT subset), `smoke_local.yaml` (Mac),
  `eval_sentences.jsonl` (fixed evaluation sentences; never change ids).
- `scripts/vast/` (instance side), `scripts/remote/` (Mac side, reads `.env`),
  `scripts/local/` (Mac helpers).
- `tests/` — original tests at top level, plus `unit/`, `integration/`,
  `regression/`, `fixtures/`.

## Invariants

- Token ID contract shared by all languages: 0–16 symbols, 17–42
  consonant-like, 43–75 vowel-like. Japanese fits it (see
  `darian_jp/frontend/phonemes.py`); do not add range checks that break it.
- Japanese records carry `lang: ja`, `symbols`, `fset`, `tokens`, `stress`.
  Descriptors are recomputed from `symbols`, so changing
  `darian_jp/frontend/prosody.py` changes training inputs: bump the feature
  version and retrain.
- Keep English output unchanged: `tests/regression/test_english_regression.py`.
- Measured vs estimated values must be labeled in docs. Smoke-test audio is
  never evidence of quality.

## Commands (Mac)

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[train,listen,ja,eval,dev]"
.venv/bin/python -m pytest -q tests                     # all tests (~2 min)
.venv/bin/ruff check darian_jp tests
.venv/bin/python -m darian_jp.g2p --text "こんにちは、今日はいい天気ですね。" --table
bash scripts/local/make_smoke_corpus.sh                  # macOS "Kyoko" test corpus
.venv/bin/python -m darian_jp.train --config configs/ja/smoke_local.yaml --stage all --jobs 3
.venv/bin/python -m darian_jp.status --config configs/ja/smoke_local.yaml
```

## Commands (vast.ai, through the Mac)

```sh
bash scripts/remote/check_connection.sh && bash scripts/remote/sync_code.sh
bash scripts/remote/setup.sh && bash scripts/remote/prepare.sh && bash scripts/remote/smoke_test.sh
bash scripts/remote/train.sh clear_label  # main line; tmux on the instance; survives SSH drops
bash scripts/remote/status.sh ; bash scripts/remote/logs.sh -f
bash scripts/remote/download_samples.sh ; bash scripts/remote/download_results.sh
```

Main line (user's decision, 2026-12-17): G2P = Google Mecari; train on
jsut-label symbols (`clear_label`, `nano_label`, `pico_label`). `clear`/`nano`/`pico`
(Open JTalk) remain as baselines. Training stops after Clear; listen before
running `nano_label` and `pico_label`.

## Conventions

Code, comments, identifiers in English; reports to the developer in Japanese.
Use `uv`. Commit in small local commits on `feature/japanese-support`.
Large files (`work/`, `runs/`, `artifacts/`, `datasets/`, `*.wav`, `*.pt`) are
gitignored. Licenses: code and original weights MIT; JSUT-trained weights are
non-commercial research only (see `docs/licenses.md`).
