# Darian-Voice-jp

Austin Way 氏の [Darian](https://github.com/AustinAWay/Darian-Voice) をもとにした、超軽量の日本語音声合成です。
English: [README.md](README.md)

Darian は 93,087〜756,399 パラメータ（声のファイル 50〜500 KB）で英語を 24 kHz モノラル音声にします。
このフォークは英語の声と英語の CLI をそのまま残し、日本語フロントエンド、vast.ai の GPU で再現できる
日本語学習パイプライン、評価ツール、超軽量 TTS の「濁り」の原因調査を加えます。

**現状（2026-12-17）:** Pico-JP・Nano-JP・Clear-JP を JSUT で学習しました（CUDA、vast.ai RTX 3090）。
評価（ASR による CER、MCD、帯域分析、量子化）と聴取も済んでいます。重みは**公開しません**
（JSUT は非商用の研究用途に限る。[docs/licenses.md](docs/licenses.md)）。
結果は [docs/experiments.md](docs/experiments.md)、今後は [docs/roadmap.md](docs/roadmap.md)。

## オリジナルとの違い

| 項目 | オリジナル | Darian-Voice-jp |
| --- | --- | --- |
| 言語 | 英語 | 英語（変更なし）＋日本語 |
| フロントエンド | 英語正規化、CMUdict、綴り→発音モデル | Google Mecari（pymecari、既定）または Open JTalk（pyopenjtalk-plus）→ アクセント記号付き音素列。音素列の直接入力 |
| Reader の入力 | 音素 ID、強勢、36 次元特徴 | 形は同じ。強勢の枠に高低アクセント（H/L）、モーラ・アクセント句の特徴 |
| 学習 | CPU、手作業のコマンド | YAML パイプライン（再開あり）、`--device cuda`、AMP、JSONL ログ、vast.ai スクリプト |
| 評価 | 聴取 | CER（音声認識）、MCD、LSD、MR-STFT、F0、帯域エネルギー、比較ページ |

## モデル

| モデル | 状態 | 声のファイル | パラメータ |
| --- | --- | ---: | ---: |
| Pico（英語） | 公開済み（上流） | 49,922 B | 93,087 |
| Nano（英語） | 公開済み（上流） | 98,761 B | 161,543 |
| Clear（英語） | 公開済み（上流） | 503,368 B | 756,399 |
| Pico-JP | JSUT で学習済み・非公開 | 48,144 B | 60,601 |
| Nano-JP | JSUT で学習済み・非公開 | 96,983 B | — |
| Clear-JP | JSUT で学習済み・非公開 | 501,590 B | — |

英語の合計には発音モデル 31,580 パラメータが含まれます。日本語には不要ですが、テキスト入力には
G2P のモデルが要ります（Mecari 15〜26 MB が既定、または Open JTalk の辞書 103 MB）。音素列入力ならどちらも不要です。
Reader・Vocoder・辞書・エンジンの内訳は [docs/architecture.md](docs/architecture.md)。

## インストール

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[train,listen,ja,eval,dev]"
```

## 使い方

```sh
# 英語（オリジナル、変更なし）
.venv/bin/python -m darian pico "The light is on." speech.wav
# 日本語フロントエンド（動作確認済み）
.venv/bin/python -m darian_jp.g2p --text "こんにちは、今日はいい天気ですね。" --table
# 日本語合成（学習済みの声が必要）
.venv/bin/python -m darian_jp.infer --model clear-jp.bin --text "こんにちは。" --output out.wav
.venv/bin/python -m darian_jp.infer --model clear-jp.bin --phonemes "^ k o [ N n i ch i w a $" --output out.wav
```

## 学習

学習は vast.ai のインスタンスで行い、Mac から操作します。

```sh
cp .env.example .env   # VAST_HOST, VAST_PORT, VAST_SSH_KEY, VAST_HOURLY_COST_USD を記入
bash scripts/remote/check_connection.sh
bash scripts/remote/sync_code.sh
bash scripts/remote/setup.sh
bash scripts/remote/prepare.sh        # インスタンス上で JSUT（2.7 GB）を取得
bash scripts/remote/smoke_test.sh
bash scripts/remote/train.sh clear_label   # 本線: jsut-label で学習、G2P は Mecari
bash scripts/remote/status.sh
bash scripts/remote/download_samples.sh
```

詳細: [docs/training.md](docs/training.md)、[docs/vast-ai.md](docs/vast-ai.md)、
[docs/remote-development.md](docs/remote-development.md)、[docs/training-cost.md](docs/training-cost.md)。

## ベンチマーク（実測）

英語の声、Apple M4 Max、1 スレッド（[詳細](docs/baseline/english/report.md)）:

| 声 | Python 実時間倍率 | C++ 実時間倍率 | C++ peak RSS |
| --- | ---: | ---: | ---: |
| Pico | 393 | 588 | 1.92 MiB |
| Nano | 354 | 580 | 2.56 MiB |
| Clear | 312 | 331 | 3.45 MiB |

上流 README の 352 倍（Pico、AMD EPYC 9V74 の 1 スレッド）は別環境の値です。

### 日本語の声

学習済みの日本語の声（人手ラベル版、5 bit）、同じ Apple M4 Max、1 スレッド、固定 21 文、記号列入力
（[詳細と再現コマンド](docs/benchmarks-ja.md)）:

| 声 | Python 実時間倍率 | C++ 実時間倍率 | C++ ms/文 | C++ peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Pico-JP | 432–436 | 845–850 | 3.9 | 5.52 MiB |
| Nano-JP | 381–387 | 697–698 | 4.9 | 6.16 MiB |
| Clear-JP | 301–302 | 402 | 8.1 | 9.44 MiB |

テキスト入力では Mecari の G2P が 1 文あたり約 0.6 ms（初回の読み込み約 0.56 秒）加わります。

## 文書

[構成](docs/architecture.md) · [上流の解析](docs/upstream-analysis.md) · [日本語設計](docs/japanese-design.md) ·
[学習](docs/training.md) · [実験](docs/experiments.md) · [ロードマップ](docs/roadmap.md) ·
[ライセンス](docs/licenses.md) · [引き継ぎ](docs/handoff.md)

## ライセンス

コードとオリジナルの重みは [MIT](LICENSE)（著作権は Austin Way ほか）。英語辞書は
[CMUdict のライセンス](darian/weights/CMUDICT-LICENSE)。Open JTalk と辞書は BSD 系。
**JSUT で学習した声は非商用の研究利用に限られ、許諾なく再配布できません。** [docs/licenses.md](docs/licenses.md) を参照。

## 謝辞

Darian（Austin Way）、JSUT コーパス（園部・高道・猿渡）、Open JTalk、pyopenjtalk、pyopenjtalk-plus。
日本語の韻律記号は ESPnet と piper-plus の方式に従います。
