# 日本語モデルの学習手順

英語版の手順（[TRAINING.md](../TRAINING.md)）を、日本語用の設定ファイルとパイプラインで再現する。
学習はすべて vast.ai 上で行う。Mac では数ステップのスモークテストだけを行う。

## 全体の流れ

```mermaid
flowchart LR
  P[prepare<br/>JSUT→24kHz FLAC・G2P・特徴量] --> A[aligner<br/>CTC 14000]
  A --> AL[align<br/>音素境界 --sharpen]
  AL --> R1[r1 12000/66000] --> R2[r2 20000/50000] --> R3[r3 1000/6220] --> MIX[mix<br/>層ごとの混合]
  AL --> V1[v1 34000] --> V2[v2 3600/21600<br/>波形識別器] --> V3[v3 3600/13800<br/>位相識別器]
  V3 --> REC[reconstruct<br/>Experiment A]
  MIX --> S32[samples_fp32]
  V3 --> S32
  MIX --> ET[export_temp 5bit] --> BAL[balance] --> EX[export<br/>clear-jp.bin] --> S5[samples_5bit]
```

`a/b` は「止めるステップ（`--until`）/ 学習率スケジュールの長さ（`--steps`）」。
スケジュールは `--steps` の長さで cosine 減衰し、`--until` で途中終了する。両者を混同しないこと。

| Stage | 止めるステップ | スケジュール | 設定 |
| --- | ---: | ---: | --- |
| Aligner | 14,000 | 14,000 | `clear.yaml: aligner` |
| Clear Reader 1 | 12,000 | 66,000 | `r1` |
| Clear Reader 2 | 20,000 | 50,000 | `r2` |
| Clear Reader 3 | 1,000 | 6,220 | `r3` |
| Clear Vocoder 1 | 34,000 | 34,000 | `v1` |
| Clear Vocoder 2 | 3,600 | 21,600 | `v2` |
| Clear Vocoder 3 | 3,600 | 13,800 | `v3` |
| Nano Reader（初期） | 3,750 | 65,250 | `nano.yaml: nr` |
| Nano Vocoder（初期） | 12,000 + 1,000 | 30,200 / 39,750 | `nv1`, `nv2` |
| Nano 蒸留 | 25,000 | 62,250 | `echo` |
| Pico 蒸留 | 35,000 | 83,500 | `pico.yaml: echo` |

値は英語版 TRAINING.md と同じ（照合済み）。日本語で最適とは限らないので、評価結果を見て
`configs/ja/*.yaml` の `args` を変える。変えたら `docs/experiments.md` に記録する。

## コマンド

```sh
python -m darian_jp.prepare --config configs/ja/jsut.yaml           # データ準備（キャッシュあり）
python -m darian_jp.train --config configs/ja/clear.yaml --list      # 段の一覧と完了状態
python -m darian_jp.train --config configs/ja/clear.yaml --stage all # Clear を最後まで
python -m darian_jp.train --config configs/ja/clear.yaml --stage aligner   # 段のまとまり
python -m darian_jp.train --config configs/ja/clear.yaml --stage r1 v1     # 段を指定
python -m darian_jp.status --config configs/ja/clear.yaml
python -m darian_jp.evaluate --config configs/ja/clear.yaml [--asr]
python -m darian_jp.train --config configs/ja/nano.yaml --stage all  # Clear を聞いてから
python -m darian_jp.train --config configs/ja/pico.yaml --stage all
```

- 完了した段は飛ばす。学習段は `done.json`（無ければ「止めるステップの EMA と state.pt の step が一致」）で判定する。
- 途中で止まった学習段は、同じコマンドを再実行すると `--resume` 付きで再開する。
- `jobs: 2` のとき、依存関係の無い段（Reader 系と Vocoder 系）を同時に走らせる。
- パイプラインの状態は `runs/<name>/pipeline.json`、各段のログは `runs/<name>/logs/<stage>.log`。
- Nano/Pico は `runs/clear/mix/reader.pt` と `runs/clear/v3/ema-3600.pt` を教師に使う。

## データ準備の中身

`darian_jp/data/prepare.py`。各工程は入力が変わらなければ再実行しない。

1. JSUT `basic5000/transcript_utf8.txt` を読む（`corpus.kind: list` で任意のコーパスも可）。
2. 正規化と G2P（pyopenjtalk-plus）→ 韻律記号列 → tokens / stress。結果は `g2p.json` にキャッシュ（pyopenjtalk-plus の版が変わると作り直し）。
3. 固定 seed で train / dev / test に分割。同じ正規化テキストは同じ split に入る。評価文との重複を `stats.json` の `eval_overlap` に記録。
4. 48 kHz WAV を 24 kHz mono 16bit FLAC に変換（元データは変更しない）。前後の無音はピーク −40 dB を下回る部分を 0.15 s 残して切る（`trim_db`）。
5. 特徴量（80 mel + log F0 + 有声 + 調波性 2 + log エネルギー、hop 256）を並列に抽出し `cond/<id>.npy`（float16）。
6. 異常データを `rejected` にする: 非有限値、音素数に対して短すぎる（Aligner が解けない）、長すぎる、有声区間が 15% 未満。
7. `manifest.jsonl`、`texts.json`、`stats.json`（件数・時間・音素頻度・除外理由）を書く。

## 特徴量セットのアブレーション

`configs/ja/jsut.yaml` の `dataset.fset` を `phone` / `accent` / `mora` / `full` にする。
データフォルダ（`data:`）と設定名（`name:`）を変えて別の実行にすること。
特徴量の幅は常に 36 で、モデル形状は同じ。

## 学習機能

| 機能 | 状態 |
| --- | --- |
| CUDA (`--device cuda`) | 実装済み・**GPU では未検証** |
| AMP (`--amp bf16/fp16`) | 実装済み・**未検証**。FFT・位相は FP32 のまま |
| 勾配クリップ、EMA、seed 固定 | 元から実装済み |
| 再開（optimizer・RNG・scaler） | 実装済み（CPU で検証） |
| JSONL ログ `metrics.jsonl`、`progress.json`、TensorBoard（任意） | 実装済み |
| latest（`state.pt`）/ best（`best.pt`）/ milestone / final（`done.json`） | 実装済み |
| 外部バックアップ（HF private / S3） | `scripts/vast/backup.sh`、明示指定時のみ |

詳細は [gpu-training.md](gpu-training.md)、費用見積もりは [training-cost.md](training-cost.md)。
