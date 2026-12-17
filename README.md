# Darian-Voice-jp

Ultra-light Japanese text-to-speech built on
[Darian](https://github.com/AustinAWay/Darian-Voice) by Austin Way.
日本語の説明は [README_ja.md](README_ja.md)。

Darian converts English text to 24 kHz mono speech with 93,087 to 756,399
parameters (50–500 KB voice files). This fork keeps the English voices and the
English command line unchanged and adds a Japanese frontend, a reproducible
Japanese training pipeline for vast.ai GPUs, evaluation tools and a study of
the "muddy" sound of ultra-light voices.

**Status (2026-12-17):** Pico-JP, Nano-JP and Clear-JP have been trained on
JSUT with CUDA (vast.ai RTX 3090), evaluated (ASR CER, MCD, band analysis,
quantization) and listened to. The weights are **not published**: JSUT allows
non-commercial research use only ([docs/licenses.md](docs/licenses.md)).
Results: [docs/experiments.md](docs/experiments.md); next steps:
[docs/roadmap.md](docs/roadmap.md).

## What is different from the original

| Area | Original Darian | Darian-Voice-jp |
| --- | --- | --- |
| Languages | English | English (unchanged) + Japanese |
| Frontend | English normalizer, CMUdict lexicon, letter-to-sound model | Google Mecari (pymecari, default) or Open JTalk (pyopenjtalk-plus) → accent-marked phoneme string; direct phoneme input |
| Reader input | phone IDs, stress, 36 descriptors | same shapes; Japanese pitch accent (H/L) in the stress slot, mora and accent-phrase descriptors |
| Training | CPU, manual commands | YAML pipeline with resume, `--device cuda`, AMP, JSONL logs, vast.ai scripts |
| Evaluation | listening | CER (ASR), MCD, LSD, MR-STFT, F0, band energy, comparison pages |

## Models

| Model | Status | Voice file | Parameters |
| --- | --- | ---: | ---: |
| Pico (English) | released upstream | 49,922 B | 93,087 |
| Nano (English) | released upstream | 98,761 B | 161,543 |
| Clear (English) | released upstream | 503,368 B | 756,399 |
| Pico-JP | trained on JSUT, not published | 48,144 B | 60,601 |
| Nano-JP | trained on JSUT, not published | 96,983 B | — |
| Clear-JP | trained on JSUT, not published | 501,590 B | — |

English totals include a 31,580-parameter pronunciation model. Japanese voices
need none, but text input needs a G2P model: Mecari (15–26 MB, default) or the
Open JTalk dictionary (103 MB); phoneme input needs neither. Sizes of the reader, vocoder, dictionary and engine
are listed separately in [docs/architecture.md](docs/architecture.md).

## Install

Python 3.10+; [uv](https://docs.astral.sh/uv/) is recommended.

```sh
git clone <this repository> Darian-Voice-jp && cd Darian-Voice-jp
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[train,listen,ja,eval,dev]"
```

## Make a speech file

English (original voices, unchanged):

```sh
.venv/bin/python -m darian pico "The light is on." speech.wav
.venv/bin/python -m darian.native pico pico && ./pico -o sample.wav -- "The light is on."
```

Japanese frontend (works now):

```sh
.venv/bin/python -m darian_jp.g2p --text "こんにちは、今日はいい天気ですね。" --table
```

Japanese synthesis (needs a trained voice; a smoke-test voice only checks the plumbing):

```sh
.venv/bin/python -m darian_jp.infer --model clear-jp.bin --text "こんにちは。" --output out.wav
.venv/bin/python -m darian_jp.infer --model clear-jp.bin --phonemes "^ k o [ N n i ch i w a $" --output out.wav
```

## Train

Training runs on a rented vast.ai instance, controlled from a Mac:

```sh
cp .env.example .env   # fill in VAST_HOST, VAST_PORT, VAST_SSH_KEY, VAST_HOURLY_COST_USD
bash scripts/remote/check_connection.sh
bash scripts/remote/sync_code.sh
bash scripts/remote/setup.sh
bash scripts/remote/prepare.sh        # downloads JSUT on the instance (2.7 GB)
bash scripts/remote/smoke_test.sh
bash scripts/remote/train.sh clear_label   # main line: jsut-label symbols, Mecari G2P
bash scripts/remote/status.sh
bash scripts/remote/download_samples.sh
```

See [docs/training.md](docs/training.md), [docs/vast-ai.md](docs/vast-ai.md),
[docs/remote-development.md](docs/remote-development.md) and
[docs/training-cost.md](docs/training-cost.md). Original English training:
[TRAINING.md](TRAINING.md).

## Benchmarks (measured)

English voices on an Apple M4 Max, one thread
([details](docs/baseline/english/report.md)):

| Voice | Python realtime × | C++ realtime × | C++ peak RSS |
| --- | ---: | ---: | ---: |
| Pico | 393 | 588 | 1.92 MiB |
| Nano | 354 | 580 | 2.56 MiB |
| Clear | 312 | 331 | 3.45 MiB |

The upstream README reports 352× for Pico on one AMD EPYC 9V74 thread
([original README](docs/README.upstream.md)).

### Japanese voices

Trained Japanese voices (hand-labelled main line, 5-bit), same Apple M4 Max,
one thread, 21 fixed sentences, prosody-symbol input
([details and commands, in Japanese](docs/benchmarks-ja.md)):

| Voice | Python realtime × | C++ realtime × | C++ ms/sentence | C++ peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Pico-JP | 432–436 | 845–850 | 3.9 | 5.52 MiB |
| Nano-JP | 381–387 | 697–698 | 4.9 | 6.16 MiB |
| Clear-JP | 301–302 | 402 | 8.1 | 9.44 MiB |

Text input adds Mecari G2P, about 0.6 ms per sentence (about 0.56 s to load
on first use).

## Documentation

[architecture](docs/architecture.md) · [upstream analysis](docs/upstream-analysis.md) ·
[Japanese design](docs/japanese-design.md) · [training](docs/training.md) ·
[experiments](docs/experiments.md) · [roadmap](docs/roadmap.md) ·
[licenses](docs/licenses.md) · [handoff](docs/handoff.md)

## License

The [MIT license](LICENSE) applies to the code and the original model weights
(copyright Austin Way and contributors). The
[CMUdict license](darian/weights/CMUDICT-LICENSE) applies to the English
dictionary entries. Open JTalk and its dictionary use BSD-style licenses.
**Voices trained on JSUT may only be used for non-commercial research and are
not to be redistributed without permission** — see
[docs/licenses.md](docs/licenses.md).

## Acknowledgments

Darian by Austin Way ([AustinAWay/Darian-Voice](https://github.com/AustinAWay/Darian-Voice)).
JSUT corpus by Sonobe, Takamichi and Saruwatari. Open JTalk, pyopenjtalk and
pyopenjtalk-plus. The Japanese prosody symbols follow ESPnet and piper-plus.
