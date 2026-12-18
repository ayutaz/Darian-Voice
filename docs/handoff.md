# 引き継ぎ

最終更新: 2026-12-18。ブランチ `feature/japanese-support`（2026-12-18 に fork ayutaz/Darian-Voice へ push 済み。upstream には push しない）。
公開ページは fork の `gh-pages` ブランチ（ページ・LICENSE・.nojekyll だけ）から GitHub Pages で配信: https://ayutaz.github.io/Darian-Voice/

## 公開できる声（2026-12-18、利用者の承認で公開）

- JSUT を使わず、Common Voice ja の CC0 文 6,000 文を Irodori-TTS v5-Small（MIT）の架空の声 voice_a に読ませた
  合成コーパス（8.35 h）で `clear_irodori` → `nano_irodori` / `pico_irodori` を学習・評価した（EXP-010）。
  根拠は [licenses.md](licenses.md) §4.6。合成の手順は `scripts/vast/irodori/`（`texts.py`、`generate.py`）。
- 利用者が聴いて問題なしと判断し、`python -m darian_jp.web ... --public --notice darian_jp/web/notice_irodori.html`
  で作ったページ（3 声、1,277,069 B）を `gh-pages` に push、Pages を有効にした。コミットの作者は GitHub の noreply アドレス。
- 2026-12-18: ページに日本語の文の入力欄を足した（Google Mecari の WebAssembly 版とモデルを `mecari/` に同梱、`--mecari`）。
  Python と記号列が 3,037 文で全件一致（docs/web-japanese.md）。`gh-pages` は index.html・mecari/・LICENSE・.nojekyll。
- ページを更新するときは、`docs/web-japanese.md` の公開用のコマンドで `artifacts/web/public/` に作り直し、`gh-pages` に新しいコミットを足す（公開操作なので利用者の承認を取る）。
- Hugging Face にも公開した（2026-12-18、利用者の指示）: https://huggingface.co/ayousanz/darian-voice-jp
  （public、gated=manual。3 声の `.bin`/`.json`、サンプル 9 本、`demo.html`、LICENSE、モデルカード）。
  モデルカードの元は Mac の `artifacts/hf/darian-voice-jp/README.md`（git 管理外）。
- `*_irodori` の学習済みチェックポイント（`.pt` 158 個、設定・指標・評価音声）も HF の `checkpoints/` に公開した（2026-12-18、利用者の指示）。
  合成コーパスの公開は、作り直しが必要なため利用者の判断で取りやめた（作り直し用に借りた `66575259` は約 20 分で削除）。
- vast.ai インスタンス `66219555` は利用者の指示で削除した（2026-12-18）。削除前に `*_irodori` の run（チェックポイント 158 個）を
  `artifacts/vast/runs_irodori/`、声の参照録音・文リスト・合成設定を `artifacts/irodori/corpus_a/` に取得した。
  合成コーパスの音声（2.8 GB）は取っていない。`scripts/vast/irodori/` で約 1 時間で作り直せる。
  JSUT 系の run のチェックポイントはインスタンスとともに消えた（配布形式の `.bin` は Mac にある）。

## 現在の状態（2026-12-17 08:00 UTC 時点）

- vast.ai インスタンス `66219555`（ラベル `darian-voice-jp`、RTX 3090、EPYC 7551P、$0.196/時）を利用者の承認で借りた。
  接続情報は `.env`（`python3 scripts/remote/discover.py --id 66219555 --write` で再生成できる）。
  同じアカウントの `hojo-*` インスタンスは別プロジェクトのもの。触らない。
- JSUT BASIC5000 を取得・前処理済み（train 4,799 / dev 100 / test 101、除外 0、6.76 時間）。zip の SHA256 は
  `081da547f63fd2868184d3a5b488ff325b7ea88464fec2168222b8aeacb20faf`。
- GPU スモークテスト（JSUT 120 文、全 24 段）が CUDA で通った。GPU / CPU の秒 / step は [training-cost.md](training-cost.md)。
- 最初の GPU 学習は、CUDA の `avg_pool1d` の勾配の不具合で Reader が発散した（[experiments.md](experiments.md) EXP-004）。
  `darian/pool.py` で修正し、r1 以降をやり直した（aligner は流用）。
- Clear-JP 2 本（`clear`: Open JTalk、`clear_label`: jsut-label + Mecari）は学習・評価済み（EXP-006）。
  利用者が聴き、どちらも聞き取れて問題なし、若干の濁りあり、と判断した。
- Nano/Pico を 2 種類の教師で 4 本学習・評価済み（EXP-007）。聴き比べ: `artifacts/vast/compare_six/index.html`。
  利用者が聴き、問題なしと判断した（2026-12-17）。配布形式の 6 本は Mac の `artifacts/vast/artifacts/*/models/` に取得済み
  （SHA256: clear_label 7433c98c…、nano_label a07ea218…、pico_label f0da5664…）。JSUT 由来のため公開しない。
- JA-B（量子化）と JA-F（帯域）を本線 3 本で実施（EXP-008）。濁りの主因は Reader の予測で、量子化と Vocoder は小さい。
  要約は Mac の `artifacts/vast/exp_bf/`。
- 濁り対策の比較（EXP-009: GTA、Reader の損失強化と critic、両方）は、聴取で違いが分からなかった。本線は clear_label のまま。
- Mac 側（2026-12-17）: 推論速度（[benchmarks-ja.md](benchmarks-ja.md)）、ブラウザ版 WASM（[web-japanese.md](web-japanese.md)、`python -m darian_jp.web`）、Unity 向け C ABI（[unity.md](unity.md)、`bindings/unity`）を作り、ネイティブ C++ と一致を確認。
  生成物（JSUT の声を含むページ・プラグイン）は `artifacts/`・`work/` にだけ置き、公開しない。
- vast.ai の GPU 作業はすべて完了。インスタンスは利用者が停止する。
- **G2P は Mecari に決定（2026-12-17、利用者）。** 本線は `clear_label` → `nano_label` → `pico_label`
  （jsut-label の人手ラベルで学習、推論は Mecari、無声化なし）。`clear`/`nano`/`pico`（Open JTalk）は比較用に残す。
  JSUT 以外のコーパスを足すときは、学習入力も Mecari の出力にする（`clear_mecari.yaml` の形）。
- インスタンスの停止・削除は利用者が判断する（Claude Code は行わない）。

## 確認済み（Mac、実測）

- 全テスト通過（`pytest -q tests`）、`ruff check darian_jp tests` 通過。英語の出力は回帰テストで変わっていない。
- `configs/ja/smoke_local.yaml`（Kyoko 合成音声 60 文）で 24 段が 15.5 秒で通る。エクスポート・サンプル生成・比較ページまで。
- 日本語 C++ エンジン（音素列入力）が Python と特徴量・継続長で一致、波形も同じ雑音なら相関 0.999996 以上。
- CPU の秒 / step（[training-cost.md](training-cost.md)）。全工程で 1 コア 2.5〜3 時間の見込み（推定）。

## 未確認・注意

- **CUDA**: `--device cuda` / `--amp` は Mac で試せない。危険点は [_infra_notes.md](_infra_notes.md)。
  最初の GPU スモークで落ちたら、まず `--device cpu` で同じ段が通るかを見る。
- **GPU が CPU より速いとは限らない**（モデルが小さい）。`smoke_test.sh` の最後に `darian_jp.speed` が
  GPU と CPU の秒 / step を比べて `artifacts/speed-*.json` に書く。遅ければ、インスタンス側で `DARIAN_DEVICE=cpu` を設定して CPU で学習することもできる（`scripts/vast/env.sh` が読む）。
- JSUT（`scripts/vast/prepare_dataset.sh`）は 2.69 GB の zip。サイズを照合し、初回取得時に SHA256 を記録して以後照合する。
- JSUT で学習した重みは公開しない（[licenses.md](licenses.md)）。
- 既知の制約: [japanese-design.md](japanese-design.md) の注意、[native-japanese.md](native-japanese.md) の未対応（WASM・device ビルド）。

## 次にすること（利用者）

1. vast.ai でインスタンスを借りる（RTX 3090/4090 1 台、8 コア以上、RAM 16 GB 以上、ディスク 40 GB 以上（ASR モデルも置くなら 50 GB）。[vast-ai.md](vast-ai.md)）。
2. `cp .env.example .env` し、`VAST_HOST`、`VAST_PORT`、`VAST_SSH_KEY`、`VAST_HOURLY_COST_USD` を記入する。
3. Claude Code に「vast.ai の準備ができた」と伝える。

## 次にすること（Claude Code、Mac から）

```sh
bash scripts/remote/check_connection.sh
bash scripts/remote/sync_code.sh
bash scripts/remote/setup.sh           # uv、venv、依存、GPU の確認
bash scripts/remote/prepare.sh         # JSUT の取得と前処理（数十分、CPU）
bash scripts/remote/smoke_test.sh      # 全段を数ステップ + GPU/CPU 速度比較
bash scripts/remote/train.sh clear_label  # tmux で本学習（本線）。SSH が切れても続く
bash scripts/remote/status.sh          # 進捗・損失・残り時間・推定費用
bash scripts/remote/logs.sh -f
bash scripts/remote/evaluate.sh clear_label --asr  # 学習後。CER は GPU の ASR
bash scripts/remote/download_samples.sh && bash scripts/remote/download_results.sh
```

学習は Clear で止める。利用者が聴いてから `nano_label` と `pico_label` を走らせる。
結果は [experiments.md](experiments.md) に EXP-XXX で記録し、[training-cost.md](training-cost.md) に GPU の実測を書く。

## Claude Code がしてはいけないこと

インスタンスの契約・起動・停止・削除、モデルやデータの外部アップロード、リポジトリの公開範囲変更、
upstream への push は、利用者の明示の承認なしに行わない。`sync_code.sh` は `--delete` を使わない。
