# 評価

## 道具

| 目的 | コマンド / モジュール | 実行場所 |
| --- | --- | --- |
| 設定一式の評価（サンプル生成・再構成・指標・比較ページ） | `python -m darian_jp.evaluate --config configs/ja/clear.yaml [--asr]` | vast.ai（`--asr` は GPU） |
| 実験 A: 正解特徴量 → Vocoder | `python -m darian_jp.experiments.vocoder_reconstruction --audio a.wav --voice clear --out DIR` | どこでも |
| 実験 B: 量子化（FP32/FP16/8/6/5/4 bit、Reader・Vocoder 別） | `python -m darian_jp.experiments.quantization` | どこでも |
| 実験 F: 帯域別分析 | `python -m darian_jp.experiments.band_analysis` | どこでも |
| CER | `python -m darian_jp.evaluation.asr`（kotoba-whisper v2.0 既定） | GPU |
| 比較ページ | `python -m darian_jp.compare --spec spec.json --output DIR [--embed]` / `--from-dir` | どこでも |
| 速度 | `python -m darian_jp.benchmark --model X.bin`（Python）、ネイティブは `docs/native-japanese.md` | Mac / CPU |

## 指標と条件（`darian_jp/evaluation/metrics.py`）

| 指標 | 参照音声 | 揃え方 |
| --- | --- | --- |
| MCD（Darian の log-mel から DCT、または WORLD 包絡 α=0.46） | 必要 | 同じ長さならフレーム対応、違えば mel の DTW（`align="auto"`） |
| LSD（全帯域、11.6 kHz 以下） | 必要 | 同上 |
| MR-STFT（512/1024/2048） | 必要 | 同上 |
| F0 RMSE（cent）・fine RMSE・GPE・相関・V/UV 誤り | 必要 | DIO（Darian と同じ設定）。オクターブ誤りで RMSE が支配されるので fine RMSE / GPE を主に見る |
| 帯域エネルギー差 0–500 / 500–2k / 2–4k / 4–8k / 8–12k Hz | 必要 | 音声区間の平均 |
| HNR 推定、スペクトル平坦度、高域比、傾き | 不要 | — |
| CER（テキスト / かな読み） | 文の正解テキスト | ASR の結果を NFKC・記号除去、かなは pyopenjtalk で読みに変換 |
| Duration MAE | 正解の音素長 | 同じ音素列 |

- **CER はアクセントの誤りを測れない。** ASR が誤読を補正することもある。
- **予測 MOS は人の MOS ではない。** UTMOS 系は主に英語で学習されており、日本語には相対比較にしか使えない。
  人手の評価は比較ページのブラインドテスト・A/B で集め、JSON/CSV で書き出す。
- 話者・データ・CPU が違うモデル（英語 Darian、sanoTTS-jp、piper-plus）との比較は参考値に留める。

## 評価文

`configs/ja/eval_sentences.jsonl`（21 文、日常会話・アクセント・促音長音撥音・摩擦音無声化・数字英語・疑問感嘆・長文）。
id は実験間で変えない。学習データとの重複は前処理で `stats.json` の `eval_overlap` に記録する。

## 比較ページ

静的 HTML（外部 CDN なし）。個別再生、連続再生、同じ文でのモデル切り替え（←→、1〜9）、WAV ダウンロード、
波形・スペクトログラム、容量・パラメータ・RTF・指標の表示、ブラインドテスト（1〜5 評価）、A/B、JSON/CSV 出力。
`file://` で開く場合、Chrome は fetch を止めるため波形を描けない。`--embed` で音声を埋め込むか、
`python -m http.server` で開く。
