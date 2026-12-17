# 実験記録

実験ごとに 1 節を追加する。**未実施の実験は「計画」と書く。** スモークテストの音声は品質の根拠にしない。
測定値と推定値を区別する。

テンプレート:

```
## EXP-XXX 題名
- 目的:
- Git commit:            - Dataset / split:
- Model config:          - GPU / CPU:
- Training steps:        - 学習時間 / 費用:
- 結果:
- 考察:
- 次の実験:
```

---

## EXP-000 英語版の再現ベースライン（完了・実測）

- 目的: オリジナル英語版 Pico / Nano / Clear が Mac で Python・C++ とも動くことの確認と基準値。
- Git commit: `80d4b0a`（計測スクリプト `benchmarks/english/run_baseline.py`）
- 環境: Apple M4 Max、macOS 26.2、Apple clang 17、Python 3.12.12、torch 2.15.0、1 スレッド
- 結果（詳細: [baseline/english/report.md](baseline/english/report.md)）:

| モデル | パラメータ（reader / vocoder / 発音） | Python 実時間倍率 | C++ 実時間倍率 | C++ peak RSS |
| --- | --- | ---: | ---: | ---: |
| Pico | 45,009 / 16,498 / 31,580 = 93,087 | 393× | 588× | 1.92 MiB |
| Nano | 90,441 / 39,522 / 31,580 = 161,543 | 354× | 580× | 2.56 MiB |
| Clear | 617,745 / 107,074 / 31,580 = 756,399 | 312× | 331× | 3.45 MiB |

- パラメータ合計は README と一致。NaN / Inf / クリップは無し。
- Python と C++ は波形一致しない（乱数の生成法、C++ が常に強調・文末抑揚・takes を使う、初期位相の違い）。
  log-mel を DTW で揃えた相関は 0.95。C++ は peak 正規化をしないので音量が約半分。

## EXP-001 英語 Vocoder の正解特徴量再構成（Experiment A、完了・実測、2 クリップ）

- 目的: 濁りが Vocoder・特徴量・Reader のどこで生じるかの切り分けの第一歩。
- 入力: LJSpeech LJ001-0001（9.7 s）、LJ001-0002（1.9 s）。パブリックドメイン。元は 22.05 kHz。
- Vocoder: 配布 5bit 重みを復元したもの（量子化前 FP32 ではない）。
- 詳細: [_exp_vocoder_english.md](_exp_vocoder_english.md)

| Vocoder | MCD-mel (dB) | LSD ≤11.6 kHz (dB) | 500 Hz–4 kHz 帯域差 | HNR 差 |
| --- | ---: | ---: | --- | --- |
| clear (base 64ch) | 1.14 / 1.19 | 8.7 | −0.6〜+0.6 dB | +0.3〜+1.8 dB |
| nano (micro 32ch) | 1.33 / 1.37 | 9.4 | −2〜−3 dB | −1.4〜−2.9 dB |
| pico (nano 16ch) | 1.39 / 1.41 | 9.6 | −3〜−4.5 dB | −1〜−2.3 dB |
| 参考: 特徴量のみ（mel + 正解位相） | 0.32 | | | |

- 考察（**仮説**。1 話者 2 クリップ、配布ボイスは男声で LJ は女声＝学習外話者、聴取確認なし）:
  - Clear の Vocoder は正解特徴量からなら HNR・低中域の悪化が見えない。Clear の TTS 出力に濁りがあるなら、
    主因は Reader 側（予測特徴量）の可能性が高い。
  - Nano / Pico の Vocoder は正解特徴量からでも中域が痩せ、HNR が下がる。Vocoder 容量（16/32ch）が濁りの一部を担う可能性。
  - 特徴量は 11.6 kHz より上を持たない。Vocoder は元が空の 11〜11.6 kHz に +20 dB 以上を出していた。
- 次の実験: 日本語 JSUT で同じ比較（`reconstruct` 段が自動で行う）。量子化前 FP32 と 5bit の比較（EXP-B）。
  Vocoder チャネル数 16/32/64/96/128 の比較（Experiment C、計画）。

## EXP-002 Mac CPU での学習速度（完了・実測）

- [training-cost.md](training-cost.md#mac-cpu参考2026-12-16-実測) を参照。Clear・Nano・Pico の合計は 1 コアで 2.5〜3 時間と推定。
  GPU が速いかは vast.ai のスモークテスト後の `darian_jp.speed` で確認する。

## EXP-003 日本語パイプラインのスモークテスト（完了・動作確認のみ）

- Mac CPU、`configs/ja/smoke_local.yaml`、macOS Kyoko の合成音声 60 文、全 24 段を数ステップずつ。所要 15.5 s。
- エクスポートしたファイル: Clear-JP 501,589 B、Nano-JP 96,982 B、Pico-JP 48,143 B（重みは未学習なので音質は無意味）。
- Pico-JP のパラメータ: reader 44,103 + vocoder 16,498 = 60,601（日本語は英語の発音モデル 31,580 が不要）。
- G2P 辞書（pyopenjtalk-plus の NAIST-JDIC）: 103,311,141 B。モデル本体の約 2,000 倍。

## EXP-004 GPU で Reader が発散する原因（完了・実測）

- 目的: vast.ai RTX 3090 で Clear-JP の r1 が step 5,000 前後から発散した（pitch 損失 0.22 → 449）原因の特定。
- 環境: torch 2.7.1+cu128、RTX 3090、JSUT BASIC5000、r1 の設定（seed 93271、until 7000）。
- 切り分け（同じ設定で r1 を 7,000 step）:

| 条件 | step 3,000 の pitch | step 5,000 | step 6,000 |
| --- | ---: | ---: | ---: |
| CUDA（TF32 なし） | 0.516 | 31.4 | 84.8 |
| CUDA（TF32 なし、SDPA を math に固定） | 0.240 | 15.0 | 51.7 |
| CPU 6 スレッド | 0.226 | 0.221 | 0.216 |
| **CUDA（修正後）** | 0.227 | 0.221 | 0.214 |

- 同じ重み・同じバッチ・teach=0 で CPU と CUDA を比べると、順伝播は 1.5e-6 で一致したが、勾配は最大 28% 食い違った。
  演算ごとの比較で `F.avg_pool1d(..., count_include_pad=False)` の逆伝播だけが 92% 食い違い、
  CUDA では float64 の `gradcheck` にも形によって不合格（CPU は全て合格）。
- 対策: `darian/pool.py`。CUDA かつ stride 1・`count_include_pad=False` のときだけ、窓ごとの和を有効数で割る同じ計算に置き換えた。
  CPU は `F.avg_pool1d` をそのまま呼ぶので英語の出力は変わらない（回帰テスト通過）。
  対象: `reader.smooth`、`critic.py`、`train_vocoder.py`、`train_detail.py`、`rhythm.py`。修正後の勾配差は 1.3e-6。
- 影響: 修正前の GPU 学習（Reader と Vocoder の v1〜v3）は破棄した（`/workspace/runs/_clear_avgpool_bug` に退避）。

## EXP-005 G2P の比較（jsut-label を正解、完了・実測）

- 目的: Open JTalk（pyopenjtalk-plus 0.4.1.post10）と Google Mecari（pymecari 0.1.0、`prons_pitch`）のどちらが正確か。
- 正解: jsut-label `e2e_symbol/phoneme.yaml`（人手で確認した音素とアクセント、CC-BY-SA 4.0）。無声化は比べない。
- 道具: `python -m darian_jp.experiments.g2p_compare --data ... --reference phoneme.yaml`

| G2P | 文の完全一致 | 音素の完全一致 | 音素誤り率 | 韻律記号誤り率 |
| --- | ---: | ---: | ---: | ---: |
| Open JTalk | 13.8% | 80.6% | 1.10% | 15.8% |
| Mecari | 59.4% | 90.7% | 0.47% | 4.1% |

- 注意: Mecari の学習データは非公開で、JSUT を含むなら過大評価になる。pymecari の難読文セットでは Mecari が最下位。
- 判断: 学習の入力は人手ラベル（`configs/ja/clear_label.yaml`）、推論の G2P は Mecari を試す。Open JTalk 版（`clear.yaml`）と比べる。
  jsut-label には無声化が無いので、ラベル版の声では推論時に無声化母音を有声に戻す（`devoice: false`）。

## EXP-006 Clear-JP の初回学習（完了・実測）

- Git commit: `bff414b` 前後（avg_pool 修正後）。vast.ai RTX 3090、2 本を並行、各約 60 分、インスタンス費用は合計約 $0.6（13:15〜16:00 UTC、$0.196/時）。
- データ: JSUT BASIC5000（train 4,799 / dev 100 / test 101）。設定: `configs/ja/clear.yaml` と `clear_label.yaml`。
- 評価: `darian_jp.evaluate --asr`（kotoba-whisper v2.0、評価文 21 文）。Experiment A は test 20 文。

| モデル | 学習入力 / 推論 G2P | かな CER FP32 | かな CER 5bit | テキスト CER 5bit | Exp A MCD-mel | ファイル |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clear | Open JTalk / Open JTalk | 0.0% | 0.4% | 3.1% | 0.86 dB | 501,590 B |
| clear_label | jsut-label / Mecari | 0.9% | 0.6% | 3.3% | 0.86 dB | 501,590 B |

- aligner の最終 loss: clear 0.095、clear_label 0.030（人手ラベルのほうが音声と揃いやすい）。
- 評価文の記号列は 21 文すべてで両者が異なる（アクセント句の区切り、核の位置、無声化）。
  例: 「いい天気」は Mecari が「い]い」（頭高、正しい）、「橋の」は Open JTalk が「は[し]の」（尾高、正しい）で Mecari は平板。
- **CER は 21 文と少なく、アクセントの誤りを測れない。音質とアクセントは聴取で判断する。**
  比較ページ: `artifacts/vast/compare_clear_label/index.html`（Mac のローカル。JSUT 由来のため公開しない）。
- 利用者の聴取（2026-12-17、比較ページの 1・2 文目、少数の主観。MOS ではない）: どちらも聞き取れ、問題なし。
  若干の濁りがある。2 本の優劣はつかなかった。→ 両方の教師から Nano/Pico を蒸留する（EXP-007）。
- 後で見つけた点: 評価の実行時に `DARIAN_LABEL_DATA`（`/workspace/datasets/jsut/work_label`）が存在せず、
  `runs/clear_label/frontend.json` が devoice=true に上書きされた（データは tmux に変数が渡る前の
  `work/jsut_label` にあった）。採点・聴取したサンプルは学習時に正しい設定（devoice=false）で合成済みなので影響しない。
  データを `work_label` に移し、stats.json が無いときは frontend.json を上書きしないよう直した。

## EXP-007 Nano-JP / Pico-JP の蒸留（完了・実測）

- 2026-12-17 01:25〜02:13 UTC、4 本を並行（RTX 3090 1 枚、約 50 分）: `nano`・`pico`（教師 clear、Open JTalk）、
  `nano_label`・`pico_label`（教師 clear_label、jsut-label で学習・推論は Mecari・無声化なし。**本線**）。
  教師は設定の `teacher:` で選ぶ（`{teacher}` = `runs/<teacher>`）。
- 利用者の決定（2026-12-17）: G2P は Mecari。本線は `*_label`。Open JTalk 版は比較用。
- 評価: `evaluate.sh <name> --asr`（kotoba-whisper v2.0、評価文 21 文、5bit 配布形式）。

| モデル | 教師 | かな CER | テキスト CER | 蒸留の最終 loss | ファイル |
| --- | --- | ---: | ---: | ---: | ---: |
| clear（参考、EXP-006） | — | 0.4% | 3.1% | — | 501,590 B |
| nano | clear | 1.1% | 4.2% | 0.734 | 96,983 B |
| pico | clear | 0.2% | 3.6% | 0.913 | 48,144 B |
| clear_label（参考、EXP-006） | — | 0.6% | 3.3% | — | 501,590 B |
| nano_label | clear_label | 1.5% | 3.9% | 0.734 | 96,983 B |
| pico_label | clear_label | 3.0% | 3.9% | 0.917 | 48,144 B |

- かな CER の誤りはほぼ 2 文に集中:
  - `numbers_04`「CPUとGPUの性能を比較します。」: Nano 2 本は「シーティーユー」（p→t）、pico_label は「cq ト gu」と崩れた。
    入力の記号列は Mecari と Open JTalk で同一（`sh i [ i p i i y u ] u ...`）なので、G2P ではなく音（破裂音 /p/ の明瞭さ）の問題。
  - `intonation_02`「えっ、もうそんな時間なの？」: 冒頭の「えっ」が落ちる（nano_label・pico_label・nano）。
- **21 文・2 文に集中した誤りなので、系統間の差は小さく統計的に区別できない。** 音質とアクセントは聴取で判断する。
  比較ページ（6 本）: `artifacts/vast/compare_six/index.html`（Mac のローカル。JSUT 由来のため公開しない）。
- 利用者の聴取（2026-12-17、比較ページ 6 本、少数の主観。MOS ではない）: 問題なし。
- 以前から、組み込み段のリスト引数（`require` の files）が展開されず、教師確認の段が必ず失敗していた。修正済み。

---

## 計画中の実験

| ID | 内容 | 前提 | 道具 |
| --- | --- | --- | --- |
| JA-A | 正解特徴量 → Clear-JP Vocoder（test 20 文） | Clear-JP 学習後 | `reconstruct` 段、`darian_jp.evaluate` |
| JA-B | FP32 / FP16 / 8 / 6 / 5 / 4 bit、Reader のみ・Vocoder のみ・両方 | Clear-JP の FP32 チェックポイント | `python -m darian_jp.experiments.quantization` |
| JA-C | Vocoder 16/32/64/96/128ch、深さ | JA-A の結果 | `train_vocoder --model` の追加構成（未実装） |
| JA-D | FFT size、hop、mel 帯域数、窓、位相予測、音源 | JA-A・C の結果 | 未実装（特徴量の再抽出が必要） |
| JA-E | WORLD / iSTFTNet / 軽量 HiFi-GAN 等の代替 Vocoder | A〜D の結果 | 調査のみ（[_research_g2p_datasets.md](_research_g2p_datasets.md) §5 / licenses） |
| JA-F | 帯域別分析 0–500 / 500–2k / 2–4k / 4–8k / 8–12k Hz | JA-A | `python -m darian_jp.experiments.band_analysis` |
| JA-G | 特徴量セット phone / accent / mora / full のアブレーション | Clear-JP | `dataset.fset` を変えた設定 |
| JA-H | CER（kotoba-whisper v2.0）と人手 MOS（比較ページのブラインドテスト） | Clear-JP | `darian_jp.evaluate --asr` |
| JA-I | 学習入力: Open JTalk / 人手ラベル / Mecari（`clear.yaml` / `clear_label.yaml` / `clear_mecari.yaml`） | EXP-005 | 実行中（clear、clear_label） |
