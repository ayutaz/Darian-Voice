# 困ったとき

症状ごとに、確かめることと対処を書きます。まず `scripts/vast/check_environment.sh`（Mac からは `scripts/remote/status.sh`）の結果とログの最後の行を確認してください。

## 接続

### `check_connection.sh` が失敗する

- `.env` の `VAST_HOST`・`VAST_PORT`・`VAST_USER`・`VAST_SSH_KEY` が、vast.ai の「Connect」の表示と合っているか確認する。
- 秘密鍵の権限を `chmod 600` にする。
- 公開鍵が vast.ai のアカウントに登録され、インスタンスに反映されているか確認する。インスタンス作成後に鍵を登録した場合は反映されないことがある。
- インスタンスが起動中（Running）か確認する。

### `REMOTE HOST IDENTIFICATION HAS CHANGED`

`StrictHostKeyChecking=accept-new` は、変わったホスト鍵を受け入れません。同じホスト・ポートで別のインスタンスを借り直した場合は、古い鍵を消してから接続し直します。

```sh
ssh-keygen -R "[<HOST>]:<PORT>"
```

別のインスタンスを借りた覚えがないのに表示された場合は、接続しないでください。

### 接続が固まる・古い接続が使われる

ControlMaster の接続が残っています。次で閉じます。

```sh
ssh -O exit -o ControlPath=<common.sh の ControlPath> -p <PORT> root@<HOST>
```

またはソケットファイル（`common.sh` が使う `ControlPath`）を消します。

## コードの同期

### インスタンスに古いファイルが残っている

`sync_code.sh` は、学習結果を誤って消さないために `--delete` を使いません。Mac で消したファイルは、インスタンスで手で消してください。

### 変更が反映されない

- `sync_code.sh` を実行したか確認する。
- 実行中の学習には反映されません。段を止めて `resume.sh` で再開すると反映されます（設定を変えた場合は結果の再現性に注意）。

## セットアップ

### `torch.cuda.is_available()` が `False`

- `nvidia-smi` が動くか確認する。動かなければ GPU のないイメージか、ドライバーに問題があります。インスタンスを替えてください。
- ドライバーの CUDA 版より新しい CUDA の torch を入れると動きません。`DARIAN_TORCH_INDEX=cu124 DARIAN_RECREATE_VENV=1 scripts/vast/setup.sh` のように古い索引を指定して作り直します。
- `nvidia-smi` に表示される「CUDA Version」は、ドライバーが対応する最大の版です。

### `pyworld` や `pyopenjtalk-plus` のビルドに失敗する

- `build-essential` が入っているか確認する（`setup.sh` が入れます）。
- `cmake` が必要な場合は `apt-get install -y cmake` を実行してから `setup.sh` をやり直す。
- Python の版が 3.12 か確認する（`.venv/bin/python --version`）。

### CI の Windows ジョブが失敗する

`.github/workflows/ci.yml` の Windows のテストは `continue-on-error` にしています。`pyworld` や `pyopenjtalk-plus` が Windows でビルドを必要とすることがあるためです。Linux と macOS のジョブが通っていれば、まずは問題ありません。

## データの準備

### ダウンロードが途中で止まった

`prepare_dataset.sh` をもう一度実行してください。`curl -C -` で続きから取得します。

### サイズが合わない

期待するサイズは 2,688,749,844 バイトです。

- 小さい：取得の途中です。もう一度実行します。
- 大きい、または取得を続けても変わらない：ファイルが壊れています。`$DARIAN_DATASETS/jsut/jsut_ver1.1.zip` を消してやり直します。

### sha256 が合わない

初回に記録した `$DARIAN_DATASETS/jsut/jsut_ver1.1.zip.sha256` と一致しません。ファイルが壊れたか、差し替えられています。zip と `.sha256` を両方消して取得し直してください。

### 元の音声に書き込めない

展開した元の音声は、変更されないように読み取り専用にしています。前処理の出力は `$DARIAN_DATA`（既定 `$DARIAN_DATASETS/jsut/work`）に書きます。

### 特徴抽出が遅い

`pyworld` は CPU で動きます。CPU コア数の多いインスタンスを選んでください。動作確認だけなら `scripts/vast/prepare_dataset.sh --limit 200` のように件数を絞れます。

## 学習

### 「session already exists」と表示されて起動しない

同じ名前の tmux セッションがあります。学習中なら `tmux attach -t <名前>` で様子を見ます。終わっているなら `tmux kill-session -t <名前>` で消してから起動します。

### ログの最後が `[darian] exit=0` 以外

ログの最後の数十行を見ます。

```sh
tail -n 80 "$DARIAN_LOGS/clear-latest.log"
```

### `CUDA out of memory`

1 段あたりの VRAM は 4 GB 未満と推定していますが、未測定です。

- 同じ GPU で並行している段を減らす。
- `nvidia-smi` で、ほかのプロセスが VRAM を使っていないか確認する。

### GPU 使用率が低い・遅い

- `$DARIAN_LOGS/system.csv` で CPU の負荷を見る。load average がコア数を超えていれば CPU が足りません。
- この規模のモデルでは、GPU が遊ぶのは珍しくありません。`benchmark.sh` で CPU 学習（`--device cpu`）と比べ、費用の安いほうを選んでください。

### SSH が切れたら学習が止まった

tmux を通さずに起動した可能性があります。`scripts/vast/train_*.sh` か `scripts/remote/train.sh` を使ってください。止まった段は `resume.sh` で再開できます。

### `--resume` で始めから学習される

`state.pt` が出力先にあるか確認します。設定名や段の名前を変えると、出力先（`$DARIAN_RUNS/<設定名>/<段>/`）が変わります。

### ディスクが足りない

```sh
df -h /workspace
du -sh /workspace/* | sort -h
```

`ema-<k>.pt` の古いものや `$DARIAN_CACHE` を消します。JSUT の zip は、展開と sha256 の確認が済んでいれば消せます（再取得には時間と転送料がかかります）。

## 取り出し

### `download_samples.sh` で何も取れない

先に `evaluate.sh <名前>` を実行して、`$DARIAN_ARTIFACTS/<名前>/samples/` を作ってください。

### チェックポイントが取れない

`download_results.sh` は既定でチェックポイントを取りません。`--with-checkpoints` を付けてください。

## バックアップ

### `backup.sh` が何もしない

`DARIAN_BACKUP` を明示的に `hf` か `s3` にしたときだけ動きます。既定では何も送りません。

- `hf`：`DARIAN_HF_REPO`（**非公開**のリポジトリ）と `HF_TOKEN` が必要です。
- `s3`：`DARIAN_S3_URI` と AWS の認証情報が必要です。
- チェックポイントは `DARIAN_BACKUP_CHECKPOINTS=1` のときだけ送ります。

JSUT の音声とその派生データは再配布できません。公開の場所に送らないでください。
