# 学習の所要時間と費用の見積もり

> **まだ何も測定していません。** この文書の時間と費用は、すべて**推定値**です。
> GPU で `scripts/vast/benchmark.sh` を実行したら、結果を「測定値」の表に書き、測定した GPU・イメージ・日付を添えてください。

## 方法

1. 短いベンチマーク（スモークテストか、各段の最初の数百〜数千ステップ）を走らせる。
2. 各段の `metrics.jsonl` から、記録ごとの経過時間とステップを読み、**1000 ステップあたりの秒数**を求める。
   - 始めの区間（ウォームアップ。CUDA の初期化・データの読み込み・学習率の立ち上がり）は除く。
   - `progress.json` の `steps_per_sec` は確認用に使う。
3. 段ごとに `所要秒数 = 1000 ステップあたりの秒数 × その段のステップ数 / 1000` を計算する。
   - ステップ数は `python -m darian_jp.train --config <設定> --list --json` の `steps` を使う。
   - `schedule` は学習率の計画の長さで、所要時間には関係しない。
4. `GPU 費用 = 所要時間（時間） × VAST_HOURLY_COST_USD`。
5. 段を並行させた場合は、同じ時間帯の段の所要時間を足すのではなく、長いほうを取る。ただし並行すると 1 段ごとの速度が落ちるので、並行させた状態で測った値を使う。

`scripts/vast/benchmark.sh` がこの計算を行い、`$DARIAN_ARTIFACTS/benchmark-<日時>.json` に保存します。

- 使い方：`scripts/vast/benchmark.sh [--run-smoke] [clear nano pico ...]`（Mac からは `scripts/remote/run.sh benchmark.sh`）。
- `--run-smoke` は、測定済みの `metrics.jsonl` が 1 つも無いときだけ、先にスモークテストを走らせます。
- 段の測定値が本番の設定の実行に無いときは、同じ名前の段をスモークテスト（`runs/smoke/<段>`）から借ります。スモークテストはバッチや切り出し長が本番と違うことがあるため、出典の列に `smoke/...` と出た行は粗い推定として扱ってください。
- `metrics.jsonl` の各行の `step` と経過時間（`wall`。無ければ `time` か `elapsed`）を読み、最初の 10% の記録をウォームアップとして除きます。読めなければ `progress.json` の `steps_per_sec` を使います。

### GPU 費用に含まれないもの

次の費用は別に見積もってください。

- **ストレージ**：インスタンスのディスク容量に対する課金。インスタンスを止めている間もかかる。40 GB を確保した場合、学習していない時間も課金される。
- **ネットワーク**：JSUT の取得（約 2.7 GB の下り）、結果の取り出し、バックアップのアップロードに対する転送料。インスタンスごとに単価が違う。
- **準備の時間**：`setup.sh`（torch を入れ直す場合は数 GB の取得）と `prepare_dataset.sh`（取得・展開・特徴抽出）の間も GPU の時間単価がかかる。特徴抽出は CPU で動くため、CPU コア数で時間が変わる。
- **評価と書き出し**：`evaluate.sh`・`export.sh`。

## 段ごとのステップ数

上流（英語版）の [TRAINING.md](../TRAINING.md) と同じステップ数です。括弧内は学習率の計画の長さ（schedule）です。

| モデル | 段 | ステップ | schedule |
| --- | --- | ---: | ---: |
| 共通 | Aligner | 14000 | — |
| Clear | Reader 第 1 段 | 12000 | 66000 |
| Clear | Reader 第 2 段 | 20000 | 50000 |
| Clear | Reader 第 3 段 | 1000 | 6220 |
| Clear | Vocoder 第 1 段 | 34000 | — |
| Clear | Vocoder 第 2 段 | 3600 | 21600 |
| Clear | Vocoder 第 3 段 | 3600 | 13800 |
| Nano | Reader | 3750 | 65250 |
| Nano | Vocoder 第 1 段 | 12000 | 30200 |
| Nano | Vocoder 第 2 段 | 1000 | 39750 |
| Nano | Distill（同時学習） | 25000 | 62250 |
| Pico | Distill（同時学習） | 35000 | 83500 |

合計ステップ数：Aligner 14,000、Clear 74,200、Nano 41,750、Pico 35,000。

依存関係：

- Clear の Reader（3 段）と Vocoder（3 段）は、Aligner のあと互いに独立して進められる。
- Nano の Reader と Vocoder 第 1 段も互いに独立。
- Nano と Pico の Distill は、Clear の最終 Reader と Vocoder 第 3 段を必要とする。

## 推定の表（記入用）

`benchmark.sh` の結果で埋めます。測定するまで空欄のままにしてください。

| モデル | 段 | ステップ | 1000 ステップあたりの秒数 | 所要時間 | GPU 費用 | 区分 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 共通 | Aligner | 14000 | | | | 未測定 |
| Clear | Reader 第 1 段 | 12000 | | | | 未測定 |
| Clear | Reader 第 2 段 | 20000 | | | | 未測定 |
| Clear | Reader 第 3 段 | 1000 | | | | 未測定 |
| Clear | Vocoder 第 1 段 | 34000 | | | | 未測定 |
| Clear | Vocoder 第 2 段 | 3600 | | | | 未測定 |
| Clear | Vocoder 第 3 段 | 3600 | | | | 未測定 |
| Nano | Reader | 3750 | | | | 未測定 |
| Nano | Vocoder 第 1 段 | 12000 | | | | 未測定 |
| Nano | Vocoder 第 2 段 | 1000 | | | | 未測定 |
| Nano | Distill | 25000 | | | | 未測定 |
| Pico | Distill | 35000 | | | | 未測定 |

## 測定値

### Mac CPU（参考、2026-12-16 実測）

GPU ではまだ測っていない。参考として、Mac の CPU で各段を実際のバッチサイズで 25 ステップ走らせ、
step 1→25 の経過時間から 1 ステップの時間を出した。データは `say -v Kyoko` の合成音声 60 文
（`work/smoke_data`）で、Reader と Vocoder は切り出し長（crop / frames）で 1 ステップの計算量が決まるため、
JSUT でもおおむね同じと見ている（**この点は未確認**）。dev 評価と保存の時間は含まない。

- 機械: Apple M4 Max、torch 2.15.0、`--threads 1`、5 本を同時に実行（各 1 コア）

| 段（設定） | 秒 / step | 1000 step | 段のステップ数 | 段の時間（推定） |
| --- | ---: | ---: | ---: | ---: |
| aligner（batch 8） | 0.025 | 25 s | 14,000 | 6 分 |
| reader r1（batch 9, crop 152） | 0.048 | 48 s | 12,000 + 20,000 + 1,000 | 27 分 |
| vocoder v1（base, batch 5, 36 frames） | 0.030 | 30 s | 34,000 | 17 分 |
| vocoder v2/v3（critic + phase, 42 frames） | 0.227 | 227 s | 3,600 + 3,600 | 27 分 |
| pico echo（nano, c 32, crop 124） | 0.035 | 35 s | 35,000 | 20 分 |

ここから、Clear 一式は 1 コアで約 1.3 時間（Reader 系と Vocoder 系を並行すれば約 45 分）、
Clear・Nano・Pico の合計は 1 コアで 2.5〜3 時間程度と見込む（**推定**）。
vast.ai の x86 CPU は M4 Max より 1 コアが遅いことが多いので、1.5〜2 倍を見ておく。

この規模のモデル（0.1〜0.75 M パラメータ、batch 5〜9）は GPU のカーネル起動の待ちが支配的になりやすく、
GPU が CPU より速いとは限らない。最初の GPU スモークテストで `--device cuda` と `--device cpu` の
秒 / step を比べ、遅い場合は CPU コアの多い安いインスタンスで、複数の実験を並行するほうが費用対効果がよい。

### vast.ai RTX 3090（2026-12-16 実測）

インスタンス: RTX 3090 24 GB、AMD EPYC 7551P（2017 年世代、64 スレッド）、$0.196/時、エストニア。
`python -m darian_jp.speed`（step 25→100、実バッチ、Kyoko スモークデータ）。

| 段 | cuda 秒 / step | 同インスタンス cpu 1 コア | M4 Max cpu 1 コア |
| --- | ---: | ---: | ---: |
| aligner | 0.031 | 0.121 | 0.025 |
| reader | 0.078 | 0.226 | 0.048 |
| vocoder（base） | 0.060 | 0.119 | 0.030 |
| vocoder（critic + phase） | 0.107 | 0.699 | 0.227 |

- GPU は同じインスタンスの CPU より 2〜6.5 倍速いが、M4 Max の CPU 1 コアより遅い段もある。
  モデルが小さく、1 step の大半が CPU 側（Python とカーネル起動）なので、**GPU の種類より CPU の 1 コア性能が効く**。
- インスタンスを選ぶときは、GPU は 3090 / 4090 のどちらでもよく、Ryzen 7950X / 9950X など 1 コアの速い CPU を優先する。
- Clear 一式の見込み（このインスタンス、Reader 系と Vocoder 系を並行）: aligner 7 分 + 約 47 分 ≈ 1 時間、約 $0.2（推定）。

### GPU（その他）

まだありません。記録するときは次を書いてください。

- 日付、GPU の型番と台数、CPU コア数、Docker イメージ、torch と CUDA の版
- 時間単価（`VAST_HOURLY_COST_USD`）
- 測定に使った段とステップ範囲、ウォームアップとして除いたステップ数
- 段を並行させていたかどうか
- `benchmark-<日時>.json` の場所
