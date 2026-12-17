# vast.ai で学習する

Darian-Voice-jp の日本語モデル（Clear・Nano・Pico）を vast.ai の GPU インスタンスで学習する手順です。
Mac からの操作手順は [remote-development.md](remote-development.md)、学習中の監視は [gpu-training.md](gpu-training.md)、費用の見積もりは [training-cost.md](training-cost.md) を参照してください。

> **数値について**
> GPU 上ではまだ何も測定していません。この文書の時間・VRAM・ディスク・費用の数値は、すべて**推定値**です。
> 測定した値は、`scripts/vast/benchmark.sh` の結果を得てから「測定値」と明記して追記します。

## データセットのライセンス

学習には JSUT（`jsut_ver1.1`）を使います。

- JSUT の利用は**非商用の研究目的に限られます**。
- **再配布は禁止**されています。音声ファイルも、展開したデータも、インスタンスから公開の場所へ置かないでください。
- `scripts/vast/backup.sh` は、明示的に有効にしたときだけ動き、Hugging Face は**非公開リポジトリ**だけを想定しています。既定では JSUT の音声も特徴量も送りません。
- 学習済みモデルや生成音声を公開する前に、JSUT の利用条件を必ず確認してください。

## 推奨する構成

### GPU

モデルはとても小さいため、高価な GPU は必要ありません。

| 項目 | 内容 |
| --- | --- |
| パラメーター数 | Clear 756,399、Nano 161,543、Pico 93,087（英語版の値。日本語版も同程度の規模） |
| バッチ | Reader 9 クリップ、Vocoder 5 クリップ、Nano/Pico の同時学習 8 クリップ（上流の既定値） |
| 切り出し長 | Reader は約 150 フレーム（`--crop 152` など）、Vocoder は 40〜45 フレーム |

この規模では、GPU の演算能力よりも CPU 側（Python とカーネル起動）が速度を決めます。
**実測**（RTX 3090 + EPYC 7551P）で、GPU の 1 step は M4 Max の CPU 1 コアより遅い段がありました（[training-cost.md](training-cost.md)）。

- **CPU の 1 コア性能を最優先**にします。Ryzen 7950X / 9950X、EPYC 9004 系など新しい世代を選び、
  EPYC 7551P や Xeon E5 v4 など 2017 年前後の世代は避けます。
- vast.ai は CPU 数をホスト全体で表示することがあります（64 と表示されて実際は 15 など）。
  前処理は cgroup の割り当てから並列数を決めます。
- JSUT は日本のサーバーから取ります。遠い地域では 1 接続が遅い（0.5 MB/秒の例）ので、
  `prepare_dataset.sh` は 8 本の分割取得（約 4 MB/秒の例）をします。アジアのホストならさらに速い見込みです。

- **第一候補：RTX 3090 / RTX 4090**（1 台）。時間単価が安く、VRAM にも十分な余裕があります。
- **A100 / H100 は勧めません。** 単価が数倍になる一方で、この規模のモデルでは速度の差が小さいと推定しています。
- **CPU の多いインスタンス**も候補です。CPU 学習（`--device cpu`）でも動くため、GPU が安く借りられないときは、コア数の多い CPU インスタンスのほうが費用対効果が良い場合があります。まず短い `benchmark.sh` で 1000 ステップあたりの秒数を比べてください。
- 複数 GPU は不要です。ただし後述のとおり、独立した段を並行して走らせることはできます。

### VRAM（推定）

1 つの学習段あたり **4 GB 未満**と推定しています。根拠は次のとおりです。

- パラメーターは 100 万未満で、重み・勾配・AdamW の状態を合わせても数十 MB 程度。
- バッチは 5〜9 クリップ、1 クリップは約 150 フレーム（Vocoder は 40〜45 フレーム×256 サンプル）と小さい。
- 実際の使用量の大半は CUDA コンテキストと PyTorch のキャッシュと見込んでいます。

8 GB 以上の GPU であれば、2 つの段を同じ GPU で並行して走らせても足りる見込みです（未測定）。

### CPU

**8 コア以上**を推奨します。

- `python -m darian_jp.prepare` の特徴抽出（`pyworld` による F0 推定など）は CPU で動き、コア数で所要時間が大きく変わります。
- 学習中のデータ準備も CPU を使います。GPU 使用率が低いときは CPU が詰まっていることが多いです。

### メモリ（RAM）

**16 GB 以上**を推奨します。JSUT BASIC5000（5,000 発話、約 6.8 時間）の特徴量は全体をメモリに載せても数 GB 以内と推定していますが、2 段を並行させる場合や特徴抽出の並列処理に余裕を持たせるためです。

### ディスク（推定）

| 内容 | 容量 |
| --- | ---: |
| `jsut_ver1.1.zip`（元のアーカイブ。2,688,749,844 バイト） | 約 2.7 GB |
| 展開した JSUT（元の音声。変更しない） | 約 3 GB |
| 24 kHz の FLAC（`$DARIAN_DATA/audio`） | 約 0.6 GB |
| 特徴量（`cond/*.npy` など） | 約 0.5 GB |
| チェックポイント（全段） | 1 GB 未満 |
| venv・PyTorch・キャッシュ | 約 5〜10 GB（イメージに torch がない場合） |

合計は 15〜20 GB 程度ですが、ログ・評価音声・作業の余裕を見て **40 GB 以上**を確保してください。インスタンスのディスクは作成後に増やせないことが多いので、最初から余裕を持たせます。

### Docker イメージ

PyTorch と CUDA が入ったイメージを選びます。`scripts/vast/setup.sh` は、イメージに CUDA 対応の torch があればそれを再利用します（`uv venv --system-site-packages`）。

- `pytorch/pytorch:2.x-cuda12.x-cudnn9-runtime`（例：`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`）
- vast.ai の `vastai/pytorch` テンプレート

`runtime` イメージで十分です（`pyworld` などのビルドに必要な `build-essential` は `setup.sh` が入れます）。

### 並行して走らせられる段

Clear の Reader と Vocoder の第 1 段は、互いの結果に依存しません。

- Reader（3 段）と Vocoder 第 1 段は、アライナーが終わったあと同時に始められます。
- Nano の初期 Reader と初期 Vocoder 第 1 段も互いに独立です。
- Nano / Pico の同時学習（distill）は、Clear の最終 Reader と Vocoder が揃ってから始まります。

段ごとに別の tmux セッションで起動すると並行できます（`scripts/vast/train_clear.sh <STAGE>`）。段の名前は `python -m darian_jp.train --config configs/ja/clear.yaml --list --json` で確認してください。

## インスタンスを選ぶ

1. vast.ai のコンソールで「Search」を開く。
2. 条件を絞る。
   - GPU：RTX 3090 または RTX 4090、台数 1
   - Disk Space：40 GB 以上
   - CPU cores：8 以上、RAM：16 GB 以上
   - Reliability：高いもの（途中で止まると再開の手間が増えます）
   - インターネット速度：下り 100 Mbps 以上（JSUT の 2.7 GB を取得するため）
3. テンプレート（イメージ）に上記の PyTorch イメージを指定し、SSH 接続を有効にする。
4. 時間単価（$/hr）を控え、`.env` の `VAST_HOURLY_COST_USD` に書く。費用の推定に使います。
5. 「Rent」する（借りる操作は利用者が手で行います。スクリプトはインスタンスの作成・停止・削除をしません）。

ストレージ代は GPU を止めている間もかかります。料金表示の「storage」「bandwidth」も確認してください（[training-cost.md](training-cost.md)）。

## SSH を設定する

1. Mac で鍵を作る（既にあれば不要）。

   ```sh
   ssh-keygen -t ed25519 -f ~/.ssh/vast_ed25519 -C vast
   ```

2. 公開鍵（`~/.ssh/vast_ed25519.pub`）を vast.ai の「Account → SSH Keys」に登録する。インスタンス作成後に追加した場合は、インスタンスにも反映されているか確認する。
3. インスタンスの「Connect」に表示される `ssh -p <PORT> root@<HOST>` から、ホストとポートを控える。
4. リポジトリ直下に `.env` を作る。

   ```sh
   cp .env.example .env
   ```

   ```sh
   VAST_HOST=<HOST>
   VAST_PORT=<PORT>
   VAST_USER=root
   VAST_SSH_KEY=~/.ssh/vast_ed25519
   VAST_WORKSPACE=/workspace
   VAST_PROJECT_DIR=/workspace/Darian-Voice-jp
   VAST_HOURLY_COST_USD=0.35
   ```

   `.env` は git の管理外です。コミットしないでください。

5. 接続を確かめる。

   ```sh
   scripts/remote/check_connection.sh
   ```

インスタンスに GitHub のトークンは置きません。コードは Mac から `rsync` で送ります（`scripts/remote/sync_code.sh`）。

## 初回のセットアップ

Mac から次の順に実行します。詳しくは [remote-development.md](remote-development.md) を参照してください。

```sh
scripts/remote/sync_code.sh     # コードを送る
scripts/remote/setup.sh         # apt・uv・venv・torch・CUDA の確認
scripts/remote/prepare.sh       # JSUT の取得・検証・展開・前処理
scripts/remote/smoke_test.sh    # 全段を数ステップずつ通す
```

インスタンス上で直接実行する場合は、`scripts/vast/` の同名のスクリプトを使います。

```sh
cd /workspace/Darian-Voice-jp
scripts/vast/setup.sh
scripts/vast/prepare_dataset.sh
scripts/vast/smoke_test.sh
```

`setup.sh` が行うこと：

- OS、ドライバーと CUDA の版、GPU 名と VRAM、CPU コア数、RAM、ディスクの空きを表示する。
- `git rsync tmux ffmpeg libsndfile1 build-essential curl unzip` を入れる。
- `uv` がなければ入れる。
- イメージの torch が CUDA を使えれば `uv venv --system-site-packages` で再利用する。使えなければ `uv venv --python 3.12` で venv を作り、ドライバーの CUDA 版に合う索引（`cu124` / `cu126` / `cu128`）から torch を入れる。索引は `DARIAN_TORCH_INDEX=cu126` などで上書きできる。
- `uv pip install -e ".[train,listen,ja,eval,dev]"` を実行する。
- GPU で行列積と `rfft` を試し、最後に `check_environment.sh` を実行する。

何度実行しても同じ状態になります。venv を作り直すときは `DARIAN_RECREATE_VENV=1 scripts/vast/setup.sh` とします。

`prepare_dataset.sh` が行うこと：

- `http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip` を `curl -C -` で取得する（途中で切れても続きから再開）。
- サイズが 2,688,749,844 バイトか確かめる。
- 初回に sha256 を `$DARIAN_DATASETS/jsut/jsut_ver1.1.zip.sha256` へ記録し、2 回目以降はそれと照合する。
- 一度だけ展開し、元の音声を読み取り専用にする（元の音声は変更しません）。
- `python -m darian_jp.prepare --config configs/ja/jsut.yaml` を実行する（`--limit N` で件数を絞れます）。

## 学習を始める・見る・止める・再開する

### 始める

```sh
scripts/remote/train.sh clear_label    # Mac から（本線: jsut-label で学習、G2P は Mecari）
scripts/vast/train_clear_label.sh      # インスタンス上で
```

対象は `aligner`・`clear`・`nano`・`pico`・`all` です。2 つ目の引数に段の名前を渡すと、その段だけを走らせます。
学習は tmux のセッション（`darian-clear`、段を指定したときは `darian-clear-<段>`）の中で動くので、SSH が切れても止まりません。
同じ名前のセッションが既にあるときは起動を断り、接続するコマンドを表示します。

### 見る

```sh
scripts/remote/status.sh       # 各段の進み具合・nvidia-smi・tmux のセッション
scripts/remote/logs.sh -f      # ログを追う
scripts/remote/attach.sh       # tmux に入る（抜けるときは Ctrl-b d）
```

`progress.json` の読み方は [gpu-training.md](gpu-training.md) を参照してください。

### 止める

tmux に入って `Ctrl-c` を押すか、インスタンス上で `tmux kill-session -t darian-clear` を実行します。
チェックポイント（`state.pt`）は一定間隔で保存されるので、最後の保存以降の分だけが失われます。

インスタンス自体を止める（Stop）と GPU の課金は止まりますが、ストレージの課金は続きます。再開時に同じ GPU が空いているとは限りません。

### 再開する

```sh
scripts/remote/resume.sh clear             # 全段を --resume で
scripts/remote/resume.sh clear reader2     # 1 段だけ
```

完了した段（`done.json` がある段）は飛ばされ、途中の段は `state.pt` から続きます。

## モデルと結果を取り出す

```sh
scripts/remote/evaluate.sh clear_label --asr  # 評価用の音声と指標を作る
scripts/remote/download_samples.sh      # samples/ の wav と比較用 HTML
scripts/remote/download_models.sh       # 書き出した .bin
scripts/remote/download_results.sh      # 指標・レポート・progress.json・metrics.jsonl
scripts/remote/download_results.sh --with-checkpoints   # チェックポイントも
```

取得したファイルは、リポジトリの `artifacts/vast/` に入ります（git の管理外。`DARIAN_LOCAL_RESULTS` で変更可）。
インスタンス上でまとめる場合は `scripts/vast/collect_artifacts.sh` が `$DARIAN_ARTIFACTS/bundle-<日時>.tar.gz` を作ります。

## インスタンスを削除する前の確認

削除（Destroy）すると、ディスクの中身はすべて消えます。次を確認してから削除してください。

- [ ] `scripts/remote/status.sh` で、必要な段がすべて完了している（または中断してよい）
- [ ] tmux のセッションで学習が動いていない（`tmux ls`）
- [ ] `scripts/remote/evaluate.sh` を実行し、`download_samples.sh` で音声を取り出した
- [ ] `scripts/vast/export.sh` で `.bin` を書き出し、`download_models.sh` で取り出した
- [ ] `download_results.sh` で指標・ログ・`progress.json` を取り出した
- [ ] 続きを学習する可能性があれば、`download_results.sh --with-checkpoints` で `state.pt` と `ema-*.pt` も取り出した
- [ ] `benchmark.sh` の結果（`$DARIAN_ARTIFACTS/benchmark-<日時>.json`）を取り出し、[training-cost.md](training-cost.md) に測定値として記録した
- [ ] Mac 側で取り出したファイルを開いて、壊れていないことを確かめた
- [ ] JSUT の音声やその派生データを、公開の場所に置いていない
