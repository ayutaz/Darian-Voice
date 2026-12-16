# GPU での学習

インスタンス上で学習を走らせ、見守るための説明です。
環境の用意は [vast-ai.md](vast-ai.md)、Mac からの操作は [remote-development.md](remote-development.md) を参照してください。

> GPU 上ではまだ何も測定していません。速度・VRAM・所要時間の数値は**推定値**です。

## 段の構成

学習は `python -m darian_jp.train` が段（stage）ごとに進めます。段の一覧と依存関係は次で確認できます。

```sh
python -m darian_jp.train --config configs/ja/clear.yaml --list --json
```

各要素は `name`・`module`・`steps`・`schedule`・`depends`・`out`・`done` を持ちます。
`steps` はその段で実際に進めるステップ数、`schedule` は学習率の計画の長さ（上流の `--until` と `--steps` に相当）です。

## デバイスの指定

```sh
python -m darian_jp.train --config configs/ja/clear.yaml --stage all --device cuda
python -m darian_jp.train --config configs/ja/clear.yaml --stage all --device cpu
```

- `scripts/vast/*.sh` は `DARIAN_DEVICE` を `--device` に渡します。既定は、`nvidia-smi` が動けば `cuda`、動かなければ `cpu` です。
- CPU で試すときは `DARIAN_DEVICE=cpu scripts/vast/train_clear.sh`、スモークテストは `scripts/vast/smoke_test.sh --cpu` です。
- `--dry-run` は、実行せずに各段のコマンドと出力先を表示します。

## AMP（自動混合精度）

- 上流（英語版）の学習コードは fp32 で計算します。日本語版も **fp32 を既定**とします。
- モデルは 100 万パラメーター未満で、バッチも 5〜9 クリップと小さいため、速度は GPU の演算よりもデータ準備と Python の処理で決まると推定しています。AMP で得られる速度の向上は小さいと見込んでいます（未測定）。
- 損失には対数スペクトルや位相の比較が含まれ、fp16 ではあふれや精度落ちが起きやすいので、使う場合も bf16 を優先します。
- AMP を試すときは、必ず fp32 と同じ段・同じシードで短く走らせ、`metrics.jsonl` の損失と速度を比べてから採用してください。AMP の切り替え方法は `darian_jp.train` の実装と `configs/ja/*.yaml` に従います。

## tmux

学習用のスクリプトは、学習を tmux のセッションの中で起動します。SSH が切れても学習は止まりません。

| セッション | 中身 |
| --- | --- |
| `darian-aligner` | アライナー |
| `darian-clear` / `darian-nano` / `darian-pico` | 各モデルの全段 |
| `darian-clear-<段>` など | 段を 1 つだけ指定したとき |
| `darian-all` | Clear → Nano → Pico を順に |
| `darian-prepare` | データの準備 |
| `darian-monitor` | `gpu_monitor.sh` |

よく使う操作：

```sh
tmux ls                        # セッションの一覧
tmux attach -t darian-clear    # 入る
# 抜ける：Ctrl-b d（学習は続く）
tmux kill-session -t darian-clear   # 止める
```

同じ名前のセッションが既にあると、スクリプトは起動を断ります。二重起動で同じチェックポイントに書き込まないためです。

任意のコマンドを同じ方法で走らせるときは `scripts/vast/in_tmux.sh <名前> <コマンド...>` を使います。

### 段を並行して走らせる

Clear の Reader と Vocoder 第 1 段は互いに依存しません。アライナーが終わったあと、別のセッションで同時に起動できます。

```sh
scripts/vast/train_clear.sh <Reader 第1段の名前>
scripts/vast/train_clear.sh <Vocoder 第1段の名前>
```

段の名前は `--list --json` の `name` を使います。VRAM は 1 段あたり 4 GB 未満と推定しているので、24 GB の GPU なら余裕があります。CPU のコア数が少ないと、並行させても速くならないことがあります。

## ログ

- ログは `$DARIAN_LOGS/<名前>-YYYYmmdd-HHMMSS.log` に保存され、`<名前>-latest.log` が最新のログを指します。`<名前>` はセッション名から `darian-` を除いたものです。
- 最後の行は `[darian] exit=<終了コード>` です。

```sh
scripts/vast/logs.sh -f clear
```

## 監視

`scripts/vast/gpu_monitor.sh` は、`DARIAN_MONITOR_INTERVAL` 秒ごと（既定 30 秒）に `nvidia-smi`・`free`・`uptime` の値を `$DARIAN_LOGS/system.csv` に追記します。

```sh
scripts/vast/gpu_monitor.sh --start   # セッション darian-monitor で起動
scripts/vast/gpu_monitor.sh --stop    # 止める
```

学習用のスクリプトは自動で起動します（`DARIAN_MONITOR=0` で無効）。

見るべき点：

- **GPU 使用率が低い**（30% 未満など）：データ準備か CPU が詰まっています。CPU コア数の多いインスタンスを選ぶか、段を並行させます。
- **VRAM が増え続ける**：メモリリークの疑いがあります。ログと一緒に報告してください。
- **RAM の空きが少ない**：並行する段を減らします。
- **load average がコア数を大きく超える**：CPU が足りません。

## 段の出力

各段は `$DARIAN_RUNS/<設定名>/<段>/` に次を書きます。

| ファイル | 内容 |
| --- | --- |
| `metrics.jsonl` | 1 行 1 記録の損失・経過時間など |
| `progress.json` | 現在の進み具合 |
| `done.json` | 段が終わったときだけ作られる |
| `state.pt` | 再開用の状態（重み・最適化器・乱数） |
| `ema-<k>.pt` | ステップ `k` の指数移動平均の重み |
| `audio-<k>.pt` | 同時学習（Nano / Pico）の音声側の重み |
| `best.pt` | 検証で最も良かった重み |

全体の状態は `$DARIAN_RUNS/<設定名>/pipeline.json` にあります。

## `progress.json` の読み方

| 項目 | 意味 |
| --- | --- |
| `step` | 終わったステップ数 |
| `stop` | この段で止まるステップ（上流の `--until`） |
| `steps_per_sec` | 最近の速度（1 秒あたりのステップ数） |
| `eta_seconds` | 残りの推定秒数（`(stop - step) / steps_per_sec`） |
| 推定費用 | 残り時間 × `VAST_HOURLY_COST_USD` による推定 |

- `eta_seconds` と費用は、直近の速度からの**推定**です。並行して別の段を始めると速度が落ちるので、推定も変わります。
- 学習の始めは速度が安定しません。数百ステップ進んでから読んでください。
- `step` が長く増えないときは、ログの最後の行と `tmux ls` を確認してください。

全段をまとめて見るときは次を使います。

```sh
python -m darian_jp.status --config configs/ja/clear.yaml
python -m darian_jp.status --config configs/ja/clear.yaml --json
```

## 再開

```sh
scripts/vast/resume.sh clear            # 全段
scripts/vast/resume.sh clear <段>       # 1 段だけ
```

同じ段を `--resume` 付きで起動します。`done.json` がある段は飛ばし、途中の段は `state.pt` から続けます。
設定（`configs/ja/*.yaml`）を変えてから再開すると、結果が再現できなくなります。設定を変えたときは、出力先を変えて最初からやり直してください。

## 学習のあと

```sh
scripts/vast/evaluate.sh clear      # $DARIAN_ARTIFACTS/clear/ に音声・指標・レポート
scripts/vast/export.sh clear 5      # $DARIAN_ARTIFACTS/clear/models/*.bin
scripts/vast/benchmark.sh           # 測定した速度から所要時間と費用を推定
scripts/vast/collect_artifacts.sh   # 取り出し用にまとめる
```
