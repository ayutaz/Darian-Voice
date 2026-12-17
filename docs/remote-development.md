# Mac から vast.ai のインスタンスを操作する

コードの編集は Mac で行い、学習は vast.ai のインスタンスで行います。
Mac 側のスクリプトは `scripts/remote/`、インスタンス側のスクリプトは `scripts/vast/` にあります。
`scripts/remote/*.sh` は、`ssh` でインスタンスに入り、同名の `scripts/vast/*.sh` を呼びます。

インスタンスの選び方と SSH 鍵の登録は [vast-ai.md](vast-ai.md) を参照してください。

## 準備

1. リポジトリ直下に `.env` を作る。

   ```sh
   cp .env.example .env
   ```

   | 変数 | 内容 |
   | --- | --- |
   | `VAST_HOST` | インスタンスのホスト名または IP |
   | `VAST_PORT` | SSH のポート |
   | `VAST_USER` | ユーザー名（既定 `root`） |
   | `VAST_SSH_KEY` | 秘密鍵のパス |
   | `VAST_WORKSPACE` | 作業領域（既定 `/workspace`） |
   | `VAST_PROJECT_DIR` | コードの置き場所（既定 `/workspace/Darian-Voice-jp`） |
   | `VAST_HOURLY_COST_USD` | 時間単価。費用の推定に使う |
   | `DARIAN_BACKUP` など | 任意。バックアップを使うときだけ（コメントを外す） |

   `.env` は git の管理外です。シェルで既に設定した環境変数は `.env` で上書きされません。

   **API キーだけで埋める:** `.env` に `VAST_API_KEY=` を書き、次を実行すると、vast.ai の API
   （インスタンス一覧と登録済み SSH 鍵、読み取りのみ）から `VAST_HOST`・`VAST_PORT`・`VAST_SSH_KEY`・
   `VAST_HOURLY_COST_USD` を書き込みます。インスタンスが複数あるときは `--id` で選びます。

   ```sh
   python3 scripts/remote/discover.py              # 書き込まずに表示
   python3 scripts/remote/discover.py --id 12345 --write
   ```

   `VAST_SSH_KEY` は、`~/.ssh/*.pub` のうち vast.ai に登録済みの鍵の秘密鍵が選ばれます。

2. `common.sh` が作る SSH の設定：

   - `StrictHostKeyChecking=accept-new`（初回だけホスト鍵を登録し、変わったら止まる）
   - `ControlMaster=auto`・`ControlPersist=10m`（2 回目以降の接続を速くする）
   - `ServerAliveInterval`（無通信で切れにくくする）

## 手順

初回は次の順に実行します。

```sh
scripts/remote/check_connection.sh       # 1. 接続・GPU・ディスクを確かめる
scripts/remote/sync_code.sh              # 2. コードを送る
scripts/remote/setup.sh                  # 3. 環境を作る
scripts/remote/prepare.sh                # 4. JSUT を用意する
scripts/remote/smoke_test.sh             # 5. 全段を数ステップずつ通す
scripts/remote/train.sh clear_label      # 6. Clear を学習する（本線。G2P は Mecari）
scripts/remote/status.sh                 # 7. 進み具合を見る
scripts/remote/logs.sh -f                # 8. ログを追う
scripts/remote/download_samples.sh       # 9. 評価音声を取り出す
scripts/remote/download_results.sh       # 10. 指標とレポートを取り出す
```

### 1. `check_connection.sh`

SSH で接続し、ホスト名・GPU・ディスクの空きを表示します。失敗したら [troubleshooting.md](troubleshooting.md) を参照してください。

### 2. `sync_code.sh`

`rsync` でリポジトリを `$VAST_PROJECT_DIR` に送ります。

- `.git` `.venv` `__pycache__` `.env*` `*.pem` `id_*` `.ssh` `artifacts` `runs` `checkpoints` `datasets` `cache` `logs` `data` `work` `*.wav` `*.flac` `*.pt` `*.npy` `.DS_Store` `build` `dist` `*.egg-info` `.ruff_cache` `.pytest_cache`（ほかに `.claude` `node_modules`）は送りません。秘密情報と大きなデータが送られないようにするためです。
- インスタンスに `rsync` が無ければ、最初に `apt-get` で入れます（`setup.sh` より前に送るため）。
- macOS 標準の `openrsync` でも動きますが、Homebrew の `rsync` があればそちらを使います（`RSYNC` で指定も可）。
- `sync_code.sh -n` で、送らずに対象だけを確かめられます。
- **`--delete` は使いません。** インスタンス側にある学習結果・データセット・venv を誤って消さないためです。そのため、Mac で消したり名前を変えたりしたファイルは、インスタンスに古いまま残ります。困るときはインスタンス上で該当ファイルを手で消してください。

コードを変えたら、学習を始める前に毎回実行します。学習中に送ると、実行中のプロセスには反映されませんが、次に起動する段には反映されます。

### 3. `setup.sh`

インスタンスで `scripts/vast/setup.sh` を実行します。システム情報の表示、apt パッケージ、`uv`、venv、torch、`pip install -e ".[train,listen,ja,eval,dev]"`、CUDA の動作確認までを行います。何度実行しても構いません。

### 4. `prepare.sh [--limit N]`

インスタンスの tmux セッション `darian-prepare` で `scripts/vast/prepare_dataset.sh` を起動し、終わるまでログを表示します（終了コードもそのまま返します）。既にセッションが動いていれば、新しく起動せずにそのログを追います。
`Ctrl-c` はログの表示を止めるだけで、前処理は続きます。もう一度見るときは `scripts/remote/logs.sh -f prepare` を使います。
JSUT は非商用の研究目的に限って使えます。再配布はできません。

### 5. `smoke_test.sh`

`configs/ja/smoke.yaml` で、全段を少ないステップずつ走らせます（数分で終わる想定）。本番の学習の前に、依存関係・データ・GPU・書き出しの不具合を見つけるためのものです。

### 6. `train.sh <clear|nano|pico|all|aligner> [STAGE]`

tmux のセッション `darian-<対象>`（段を指定したときは `darian-<対象>-<段>`）の中で学習を始め、すぐに戻ります。SSH が切れても学習は続きます。
同じ名前のセッションが既にあれば起動を断り、`scripts/remote/attach.sh <セッション名>` を案内します。

`all` は Clear → Nano → Pico を 1 つのセッション（`darian-all`）で順に実行します。
学習を始めると、GPU とメモリの記録（`gpu_monitor.sh`）もセッション `darian-monitor` で自動的に始まります（`DARIAN_MONITOR=0` で無効）。

### 7. `status.sh`

`python -m darian_jp.status` の結果、`nvidia-smi`、`tmux ls` を表示します。

### 8. `logs.sh [-f|-w] [-n 行数] [NAME]`

`$DARIAN_LOGS/<NAME>-<日時>.log` のうち最新のものの末尾を表示します（`<NAME>-latest.log` も同じファイルを指します）。`-f` で追い続け、`-w` は実行が終わるまで追って、その終了コードで終わります。`NAME` を省くと最も新しいログを表示します。`--list` でログの一覧を出します。
ログの最後の行は `[darian] exit=<終了コード>` です。0 以外なら失敗しています。

### 9. `download_samples.sh`

評価で作った `samples/` の wav と比較用の HTML だけを、`artifacts/vast/` に取り出します。先に `scripts/remote/evaluate.sh <名前>` を実行してください。

### 10. `download_results.sh [--with-checkpoints]`

指標・レポート・`progress.json`・`metrics.jsonl` を取り出します。チェックポイントは既定では取り出しません（容量が大きいため）。必要なら `--with-checkpoints` を付けます。

## その他のコマンド

| コマンド | 内容 |
| --- | --- |
| `scripts/remote/resume.sh <対象> [STAGE]` | 同じ段を `--resume` で再開する |
| `scripts/remote/attach.sh [SESSION]` | `ssh -t` で tmux に入る。抜けるときは `Ctrl-b d` |
| `scripts/remote/evaluate.sh <名前>` | 評価音声・指標・レポートを作る |
| `scripts/remote/download_models.sh` | 書き出した `.bin` を取り出す（先に `run.sh export.sh <名前>`） |
| `scripts/remote/run.sh <script.sh> [引数...]` | `scripts/vast/` の任意のスクリプトを実行する。例: `run.sh export.sh nano 5`、`run.sh benchmark.sh`、`run.sh collect_artifacts.sh`、`run.sh gpu_monitor.sh --stop` |

取り出し先は `DARIAN_LOCAL_RESULTS` で変えられます（既定 `artifacts/vast/`）。

## よくある流れ

コードを直して同じ段をやり直す：

```sh
scripts/remote/sync_code.sh
scripts/remote/smoke_test.sh
scripts/remote/train.sh clear reader1
```

接続が切れたあとに様子を見る：

```sh
scripts/remote/status.sh
scripts/remote/logs.sh -f clear
```
