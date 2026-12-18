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

## EXP-008 JA-B 量子化の劣化、JA-F 帯域分析（本線 3 本。完了・実測）

- 2026-12-17 03:39〜05:38 UTC（約 2 時間、3 本並行で CPU が混んだ）、`scripts/vast/experiments_bf.sh`（tmux `darian-exp_bf`）。
  入力: clear_label の Experiment A と同じ test 20 文（BASIC5000_0005 ほか）。合成は jsut-label の記号列を直接入れる（G2P を通さない）。
  結果: インスタンスの `/workspace/artifacts/exp_bf/`（`bands/summary.md`、`quantization/<run>/summary.md`）。

### JA-F 帯域分析（完了・実測）

原音との差。`rel_db` は全体の音量で正規化した帯域の割合の差（合成音は音量正規化で約 +8.5 LU 大きいので、絶対値ではなくこちらを見る）。

| 指標 | 再構成（Clear の Vocoder、正解特徴量） | clear_label | nano_label | pico_label |
| --- | ---: | ---: | ---: | ---: |
| MCD-mel | 0.86 dB | 2.76 dB | 2.55 dB | 2.75 dB |
| 0–500 Hz rel | −0.05 | +0.31 | +0.82 | +0.66 |
| 500–2k Hz rel | +0.11 | −0.36 | −1.34 | −1.24 |
| 2–4k Hz rel | −0.07 | −1.77 | −3.50 | −0.96 |
| 4–8k Hz rel | −0.38 | +0.49 | −0.93 | +2.15 |
| 8–12k Hz rel | −0.40 | +0.33 | −1.33 | +1.80 |
| 調波雑音比（HNR）差 | +0.43 | +1.10 | +2.43 | −0.20 |

- 正解特徴量からの再構成は全帯域で ±0.4 dB 以内。**Clear の Vocoder は原音をほぼ再現でき、合成音との差（MCD 2.6〜2.8 dB）の大半は
  Reader 側（特徴量の予測）にある**（英語での仮説「Clear は Reader 側」と同じ傾向）。
- Nano は 2–4 kHz が相対 −3.5 dB で、500 Hz–12 kHz 全体が弱く低域寄り（こもり方向）。HNR も +2.4 dB（周期成分が多すぎる）。
- Pico は 4–12 kHz が相対 +2 dB（ザラつき方向）。
- 20 文・標準偏差 1〜2 dB。聴取との対応は未確認。

### JA-B 量子化の劣化（完了・実測）

基準は量子化前の FP32 チェックポイントの出力（配布 .bin を戻したものではない）。量子化は較正なしの丸め（`pack.grid`、64 値ブロック）。
`packed` は配布した 5bit ファイルを戻したもの。test 20 文、MCD-mel（dB）と F0 RMSE（cent）。

| 条件 | Clear MCD | Clear F0 | Nano MCD | Nano F0 | Pico MCD | Pico F0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 両方 FP16 | 0.04 | 4 | 0.10 | 8 | 0.10 | 11 |
| 両方 8bit | 0.37 | 23 | 0.30 | 21 | 0.36 | 29 |
| 両方 6bit | 0.36 | 24 | 0.44 | 30 | 0.40 | 31 |
| 両方 5bit | 0.48 | 28 | 0.66 | 41 | 0.80 | 41 |
| 両方 4bit | 0.76 | 36 | 0.82 | 44 | 1.22 | 51 |
| Reader だけ 5bit | 0.33 | 19 | 0.45 | 26 | 0.58 | 26 |
| Vocoder だけ 5bit | 0.26 | 19 | 0.36 | 25 | 0.41 | 28 |
| 配布 5bit（packed） | 0.48 | 28 | 0.59 | 34 | 0.80 | 41 |

- **配布 5bit の FP32 からのずれ（MCD 0.5〜0.8 dB）は、合成音と原音の差（JA-F、2.6〜2.8 dB）より小さい。濁りの主因は量子化ではなく Reader の予測。**
- Pico は 5bit→4bit で劣化が大きい（0.80→1.22）。Vocoder だけ 4bit でも 0.85。Pico の 4bit 化は勧めない。
- 5bit では F0 が 28〜41 cent（半音の 3〜4 割）ずれる。アクセントの聞こえ方への影響は未確認。
- 較正（`calibrate: true`）は Nano でだけ効いた（0.66→0.59）。Clear と Pico は較正なしの丸めと同じ値（Clear の書き出しは補正段の後で較正なし、Pico は最終書き出しで較正なし）。
- Reader を 8bit にしただけで LSD が約 3 dB 増えるのは、継続長の 1 フレームのずれで波形がずれるため（duration MAE 0.02 フレーム）。
  MCD と F0 で見るのがよい。
- 要約は Mac の `artifacts/vast/exp_bf/`（`bands/summary.md`、`quantization/<run>/summary.md`、図）。音声はインスタンスにだけある。

## EXP-009 濁り対策の比較（本線 clear_label を土台に 3 通り。完了・実測。効果なし）

- 2026-12-17 06:35〜07:00 UTC（約 25 分、RTX 3090）。設定 `configs/ja/clearx_{gta,reader,both}.yaml`。
  clear_label の aligner・r2・mix・v3 を使い回し、新しい段だけを学習した。推論の計算量とファイルサイズは変わらない（どれも 501,590 B）。
  - A `clearx_gta`: v3 から Vocoder を 3,000 step 微調整。入力は Reader の予測 mel（継続長と F0 は正解）と正解特徴量の混合（`train_vocoder --reader`）。
  - B `clearx_reader`: r2 から r3（5,000 step、dynamics 0.5、articulation 0.23、ear）→ r4（4,000 step、Reader の critic 0.12）→ mix。Vocoder は v3。
  - C `clearx_both`: B の Reader に合わせて A と同じ方法で Vocoder を微調整。
- 根拠: コード調査で、日本語の設定では反平滑化の仕組み（Reader の critic、GTA、ear、articulation）がほぼ未使用と判明。
  文献では GTA 微調整（HiFi-GAN、MOS 3.91→4.18）と Reader 出力への識別器（FastSpeech2 系で +0.05〜+0.4）が効く。

| モデル | MCD-mel（test 20 文、原音と） | 標準偏差 | 2–4k rel | 4–8k rel | HNR 差 | かな CER 5bit（21 文） | 正解特徴量の再構成 MCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clear_label（基準） | 2.76 | 0.70 | −1.77 | +0.49 | +1.10 | 0.65% | 0.86 |
| A clearx_gta | 2.79 | 0.69 | −1.79 | +0.54 | +0.97 | 0.65% | 0.92 |
| B clearx_reader | 2.65 | 0.21 | −1.39 | −0.01 | +0.85 | 0.43% | —（v3 と同じ） |
| C clearx_both | 2.63 | 0.21 | −1.89 | −0.37 | +1.14 | 0.65% | 0.90 |

- B と C は MCD が 0.1 dB 下がり、文ごとのばらつき（標準偏差）が 0.70→0.21 と大きく減った（外れ値の文が無くなった）。
  B は 2–4 kHz の不足が少し減り（−1.77→−1.39）、高域の過不足もほぼ 0 になった。
- A（GTA）は MCD・帯域ともほぼ変化なし。正解特徴量からの再構成は 0.86→0.92 とわずかに悪化（予測特徴量に寄せた分）。
  GTA の効果は MCD に出にくいとされるので、聴取で判断する。
- 差は 20 文で 0.1 dB 程度と小さい。**音質の判断は聴取で行う。**
  比較ページ（Mac のローカル、公開しない）: `artifacts/vast/compare_exp009_test/index.html`（原音と並べる）、
  `artifacts/vast/compare_exp009_eval/index.html`（評価文 21 文）。
- **利用者の聴取（2026-12-17）: 4 本とも違いが分からない（人には聞き分けられない程度）。**
  → 学習時の設定で入れられる対策（反平滑化の損失、Reader の critic、GTA）では、聞いて分かる改善は得られなかった。
  本線は clear_label のまま（Nano/Pico の作り直しはしない）。B/C は外れ値の文を減らす効果があるので、
  将来、評価文を増やして崩れる文が目立つ場合に再検討する。
- 解釈（推論）: 原音との差 2.6〜2.8 dB の多くは、平均化による濁りではなく、韻律（継続長・F0 の軌跡）の違いを DTW で比べた分と考えられる。
  残る改善の余地は、モデルの容量・構造（音素単位の F0 予測など）かデータの側にある。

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

## EXP-010 公開用の合成コーパス（Irodori-TTS v5、voice_a）で学習した Clear-JP（2026-12-18）

- 目的：JSUT を使わず、公開できる条件の声を作る（ライセンスの根拠は `docs/licenses.md` §4.6）。
- データ：Common Voice ja の CC0 文から 6,000 文（`scripts/vast/irodori/texts.py`、評価文は除外）。
  Irodori-TTS v5-Small の Voice Design で作った架空の声 voice_a の参照録音をクローンして読ませた（`generate.py corpus`、bf16、batch 16）。
  合成は RTX 3090 で 56 分、音声 8.35 h（RTF 0.113、実測）。prepare 後 5,800 / 100 / 100 文、8.26 h、棄却 0。
- 学習：`configs/ja/clear_irodori.yaml`（clear.yaml と同じ段と step 数、G2P は Mecari、無声化あり）。約 55 分。
- 結果（実測、評価文 21 文、kotoba-whisper-v2.0 による推定 CER）：

| 声 | かな CER（5bit） | 文字 CER（5bit） | 正解特徴量→Vocoder の MCD |
| --- | --- | --- | --- |
| clear_irodori | 1.7% | 3.3% | 1.01 dB |
| clear_label（JSUT、参考） | 0.65% | 3.3% | 0.86 dB |

- 5bit 版のサイズは 501,588 B。比較ページは `artifacts/vast/compare_irodori/page/index.html`（git 管理外）。
- 聴取の結果（clear_irodori）：利用者「問題ないです」（2026-12-18）。
- Nano / Pico（`nano_irodori.yaml`、`pico_irodori.yaml`、教師 clear_irodori、同時に学習して約 50 分）：

| 声 | サイズ（5bit） | かな CER | 文字 CER | ブラウザでの実時間倍率（M4 Max、ヘッドレス Chrome 159、1 回） |
| --- | --- | --- | --- | --- |
| clear_irodori | 501,588 B | 1.7% | 3.3% | 228 |
| nano_irodori | 96,981 B | 1.1% | 3.3% | 368 |
| pico_irodori | 48,142 B | 0.65% | 3.1% | 434 |

- 公開用ページ：`python -m darian_jp.web ... --public --notice darian_jp/web/notice_irodori.html`（`docs/web-japanese.md`）。
  出力 `artifacts/web/darian-ja-public.html`（1,277,069 B）、3 声 × 21 文が有限・無音でないことをヘッドレスで確認。
  聴き比べは `artifacts/vast/compare_irodori3/page/index.html`（git 管理外）。
