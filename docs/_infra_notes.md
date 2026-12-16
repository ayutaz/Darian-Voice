# 学習基盤の追加機能メモ（device / AMP / 記録 / チェックポイント）

`darian/trainer.py` の `run()` と `parser()` を使う学習スクリプト（`train_aligner`・`train_reader`・`train_vocoder`・`train_echo` など）に共通で入る機能のメモです。
CUDA の経路は Apple Silicon の Mac では動かしておらず、**vast.ai で未検証**です（最後の節を参照）。

## 新しいオプション

| オプション | 既定値 | 内容 |
| --- | --- | --- |
| `--device` | `cpu` | `cpu`・`cuda`・`cuda:N`。`cpu` のときは従来と同じ処理を通り、乱数の流れも数値もビット単位で同じ。`cuda` は CUDA が無いとエラー。 |
| `--amp` | `none` | `none`・`bf16`・`fp16`。`torch.autocast("cuda")` を学習の順伝播だけに掛ける。`--device cpu` と組み合わせるとエラー（`Mixed precision requires --device cuda`）。 |
| `--tensorboard` | 無効 | `<out>/tensorboard` にスカラーを書く。`tensorboard` が入っていなければ警告を1回出して無視する。 |
| `--keep N` | `0` | 0 は全部残す。N>0 のとき、新しい N 個の `ema-{k}.pt`/`audio-{k}.pt` だけを残す（保護される step は後述）。 |
| `--milestones` | `""` | カンマ区切りの step。`--keep` でも消さない。 |

- AMP は `bf16` を推奨します（A100・H100・RTX 30/40 系）。`fp16` は `torch.amp.GradScaler` を使い、その状態を `state.pt` の `scaler` に保存します。`fp16` では勾配の inf/NaN をエラーにせず（`error_if_nonfinite=False`）、GradScaler がその step を飛ばします。
- 再開（`--resume`）時の設定比較から外すオプションは `trainer.MACHINE = ("device", "amp", "tensorboard", "keep", "milestones")` です。これらは `args.json` にも書きません。マシンを替えて再開するときに違ってよい値だからです。
- `--threads` は従来どおり比較に**残しています**。CPU の intra-op スレッド数が変わると浮動小数点の足し算の順序が変わり、ビット単位の再現性が崩れるためです。ただのフラグなので、GPU のマシンで再開するときも元と同じ `--threads` を渡してください（`darian_jp` のパイプラインは毎回 `--threads` を付けます）。

## 出力フォルダのファイル

- `args.json`：中身は従来と同じです。マシン依存のオプションは書きません。
- `metrics.jsonl`：既存の `train` と `development` の print 1回につき1行。標準出力の print の書式は変えていません（他のツールが読むため）。
  - `train` 行：`kind, step, wall, loss, scores, grad_norm, lr, steps_per_sec` とシステムの値。
  - `development` 行：`kind, step, wall, loss`（evaluate が返す最初の値）`, scores`（残りの値）`, best_step, steps_per_sec` とシステムの値。
  - `scores` は番号順のリストです。`loss_fn.names` や `evaluate.names` に同じ長さの名前のリストを付けると、名前付きの辞書になります。
  - システムの値：`cpu_percent`、`rss_mb`（psutil か `/proc/self/statm`。どちらも無いときは `rss_peak_mb` を `getrusage` から）。CUDA では `gpu_util, gpu_mem_mb`（`nvidia-smi`、約30秒に1回だけ呼ぶ。失敗しても黙って省く）と `gpu_mem_peak_mb`（`torch.cuda.max_memory_allocated`）。
  - 有限でない値は `null` に置き換えます。
  - 再開すると、再開した step より後の行を消してから書き足します（同じ step が二重に並ばないように）。
- `progress.json`：一時ファイルに書いてから置き換えます（atomic）。train の print、dev 評価、および学習の wall 時間で約30秒ごとに更新します。
  - 項目：`step, stop`（`--until`）`, steps`（`--steps`）`, wall, steps_per_sec`（直近200 step の平均）`, eta_seconds, hourly_cost_usd`（環境変数 `VAST_HOURLY_COST_USD`）`, cost_so_far_usd, cost_to_finish_usd, last_train_loss, last_train, last_dev, best, device, amp, git_commit, git_dirty, updated`（UTC）。
  - `wall` と費用は学習ループの時間だけです。データの読み込み（`setup()`）や準備の時間は含みません。
- `done.json`：stop step まで到達したときに書きます（中身は `progress.json` と同じ）。**毎回の実行の開始時に消します**。そのため、`--until` を先に延ばして再開した段が、前回の `done.json` で終わったと見なされることはありません。`darian_jp/training/pipeline.py` はこのファイルで段の完了を判定します。
- `best.pt`／`best-audio.pt`／`best.json`：dev の最初の値（evaluate の第1要素）が最小の時点の EMA の重みを、その step の `ema-{k}.pt`（`audio-{k}.pt`）からコピーします。`best.json` は `step, loss, values, wall`。値が同じなら更新しません。NaN のときも更新しません。再開時は `best.json` から続けます。
- `ema-{k}.pt`／`audio-{k}.pt` の間引き（`--keep N`）：見つかった step のうち新しい N 個を残します。それより古いものでも、stop step、`--steps`、`--milestones` の step、best の step は**消しません**。別の段が途中の checkpoint を参照する場合は、その step を `--milestones` に入れてください。
- `state.pt`：書き方は従来どおり atomic です。キーは `k, step`（同じ値。epoch なし）`, elapsed, model, ema, opt, extras, rng`（numpy）`, torch`（CPU の RNG）`, cuda`（CUDA の RNG 状態のリスト。CPU では None）`, scaler`（fp16 のときだけ）`, seed, config`（全引数を JSON にできる形で）`, git`（`commit, dirty, diff_sha256`。`dirty` は追跡中のファイルの変更だけを見る。git が無いときは None）。
- テンソルはすべて CPU に移してから保存するので、`ema-*.pt`・`audio-*.pt`・`best*.pt`・`state.pt` は CPU だけのマシンで読めます。CPU の経路では従来どおり何も変換せずに保存します。

## device の設計

- `setup()` は既定の（CPU の）device のまま呼びます。データの準備はすべて CPU で行います。
- そのあと model・EMA（`deepcopy`）・optimizer を device に置きます。`extras` のうち `to()` を持つもの（`critic.Game` は `to()` を追加済み）も移します。
- 補助のモデルは各 setup の中で `.to(device)` します（`train_reader` の `--teacher` と `--ear`、`train_echo` の `instructor` と `master`）。
- `loss_fn` は `trainer.scope()`、つまり `with torch.device("cuda")`（と autocast）の中で呼びます。順伝播や損失の中の `torch.arange`・`randn`・`zeros` などは GPU に作られます。backward・clip・`opt.step()`・EMA の更新はこの文脈の外です（optimizer の step テンソルは CPU のまま）。
- `trainer.fetch(args, sample, ...)` は、`with torch.device("cpu")` の中でバッチを作り、`trainer.place()` で device に移します。dict・list・tuple の入れ子に対応します。CPU では何もせずそのまま呼びます。使っている場所は aligner の train/dev、reader の train/dev の `collate`、vocoder の train、echo の `inputs` です。vocoder の validate は `place()` で移し、ノイズは CPU の `torch.Generator` で作ってから移します。
- `evaluate` は device の文脈の中で、autocast なしで呼びます。validate の中の `torch.manual_seed` は CUDA の RNG も初期化してしまうので、評価の前後で `torch.cuda.get_rng_state`/`set_rng_state` を使って CUDA の乱数の流れを元に戻します。
- `joint.windows` は CPU で読んだ波形を `x.device` に移します。
- `trainer.rounded`（`--bits`）は `.cpu().numpy()` を通して、結果を元の device に戻します。
- `darian/precision.py` は FP32 で計算する部分を受け持ちます。autocast が無効なときはそのまま呼ぶだけなので、CPU の結果は変わりません。
  - `exact`：デコレータ。autocast を切り、浮動小数点の引数を float32 にします。使っている場所は `vocoder.Filters.render`（`forward` を、autocast を使える `project` と FP32 の DSP に分けた）、`train_vocoder.log_loss`、`dynamics.dynamics`、`dynamics.articulation`。
  - `full(device)`：autocast を切る文脈。`critic.Game` の識別器の step（float32 の入力で、loss scaling なし）に使います。
  - `spec`：`features.spec` と同じ計算です。入力を float32 にし、窓を入力と同じ device に置きます。critic と `log_loss` で使います。
  - `cached(name, n, device)`：`features.hann` と `features.melmap` を CPU で作ってから device ごとにコピーします。共有の lru_cache に GPU のテンソルが入るのを防ぎます。

### CUDA に対応させていないスクリプト

`train_bank`・`train_detail`・`tune`・`letters` も新しいオプションを受け付けますが、loss の中で `fetch` を使っていません。`--device cuda` は未検証で、おそらく device の不一致で止まります。

## ローカルで行った擬似的な確認（GPU なし）

- **device の混在**：`meta` デバイスを GPU の代わりにして、各 setup の `loss_fn`→`backward`→`evaluate` を通した（`trainer.scope("meta")`、`fetch` も meta へ移す）。vocoder（素・`--critic`・`--critic --phase`）、reader（`--dynamics --articulation`、`--critic`）、echo は、損失と backward が通り、evaluate も `.item()` の手前まで通った。aligner は `ctc_loss` に meta の実装が無いため、Recognizer の順伝播までしか確かめていない。`joint.windows`（reader の `--decoder`）は `.tolist()` があるため meta では通せず、コードを読んで確認しただけ。meta は CPU テンソルとの行列積や index を許すので、その種の混在は見逃しうる。
- **dtype の流れ**：`torch.autocast("cpu", bf16/fp16)` を CUDA の autocast の代わりにして、同じ経路を通した。損失はどれも float32 で有限、FFT はすべて float32 の入力で動いた。CUDA の autocast は対象の演算の一覧が CPU と少し違う。

## 未検証の CUDA 項目（vast.ai で確認すること）

1. 段ごとに `--device cuda` の短いスモークテストを行う。
   - aligner：`F.ctc_loss` を CUDA で（cuDNN か native か、targets が GPU の場合）。
   - reader：`Attn` の `torch.arange`、`acoustic` の `torch.rand`、`--ear`／`--teacher`／`--decoder`（joint）の組み合わせ。
   - `joint.windows`：波形を GPU に移す処理と、`rows`／`cols` の index。
   - echo：`inputs` を CPU で作って移す処理、`frames()` の乱数、`valid` の `.cpu().numpy()`。
   - vocoder：`--critic` と `--phase` の有無、`--reader`（pair）を使う場合。
2. `bf16`／`fp16` の dev loss を fp32 と比べる（数千 step）。spectral の対数・位相が崩れていないか。
3. `fp16`：GradScaler と `clip_grad_norm_` の順序（unscale→clip→step→update）、step が飛ばされる頻度、`grad_norm` に inf が出る頻度。
4. `Game` の識別器 step を FP32 にしたときの速度と安定性。生成器側の critic の通過は autocast のまま。
5. `nvidia-smi` の出力の読み取りと、`CUDA_VISIBLE_DEVICES`（番号でも UUID でも）と `cuda:N` の対応。`gpu_util` と `gpu_mem_mb` が入るか。
6. 毎 step の `loss.item()` と `scores.tolist()` による同期のコスト（小さなモデルでは CPU 側の律速になりうる）。`torch.device` の文脈（TorchFunctionMode）の Python のオーバーヘッド。
7. `precision.cached` は device の文字列（`"cuda:0"` など）を鍵にしている。`cuda` と `cuda:0` が別々の項目になるだけなので、害はないことを確認する。
8. 評価の前後の `torch.cuda.set_rng_state` による復元。保存した `cuda` の RNG を `device_count` に合わせて戻す処理。
9. 決定性：CUDA はビット単位では決定的でない（ctc_loss の backward、`index_put_` の accumulate、`scatter_reduce` など）。中断と再開の結果は CPU と違って近似的にしか一致しない。
10. 推論用の `torch.Generator()` を使う箇所（`arc.tokens`、`flow`／`pulse`／`detail` の `refine`／`forward`）は学習では通らないが、CUDA の既定 device の下で呼ぶと失敗する。
11. device をまたぐ再開（CPU で学習→CUDA で再開、またはその逆）。保存はすべて CPU のテンソルで、`optimizer.load_state_dict` が状態を param の device に移すので動くはず。`--amp` を途中で変えるのも可能（比較の対象外）。
