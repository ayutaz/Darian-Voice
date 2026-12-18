# 日本語のブラウザ版（WebAssembly）

学習済みの日本語の声（Pico-JP / Nano-JP / Clear-JP）を、ブラウザと Node で動かすための説明。入力は **韻律記号列**（音素とアクセント記号）で、ネイティブ版（[native-japanese.md](native-japanese.md)）と同じ記号を受ける。テキストを記号列に変える処理（G2P）はブラウザに入れていない（§7）。

```
^ ky o ] o w a # i ] i # t e ] N k i d e s u n e $
```

**JSUT で学習した声（`*_label` など）は非商用の研究用途に限る。** 声を埋め込んだページや `.wasm` は公開・再配布しない。ビルドの出力は既定で `artifacts/web/`（git の対象外）に置く。

## 1. 仕組み

ネイティブの日本語エンジン（`darian/speech.h` を `DARIAN_JAPANESE` 付きでコンパイルしたもの、`darian/japanese.h` の記号解析を含む）を、そのまま **wasm32 にコンパイル**した。JS 側に推論の処理は書いていない。

| ファイル | 役割 |
|---|---|
| `darian_jp/web/engine.cc` | wasm の入口。`speech.h` を取り込み、`darian_plan` / `darian_render` などを公開する |
| `darian_jp/web/libc/` | C ライブラリの代わりの最小のヘッダ（`math.h`、`string.h`、空の `stdio.h`・`stdlib.h`） |
| `darian_jp/web/engine.mjs` | ブラウザと Node 共通のローダ（`JapaneseEngine.load(bytes)`、`synthesize(symbols, {speed, pause, seed})`、WAV 化） |
| `darian_jp/web/cli.mjs` | Node のコマンドライン。出力形式はネイティブの `darian-ja` と同じ（`--dump`、`--dump-frames`、`--raw`、`--bench`） |
| `darian_jp/web/page.html` | デモページのひな形 |
| `darian_jp/web/__init__.py`, `__main__.py` | ビルド（`python -m darian_jp.web`） |
| `darian_jp/web/parity.py`, `bench.py` | 一致度と速度の測定 |
| `darian_jp/web/headless.mjs` | ヘッドレス Chrome でページの自己テストを走らせる |
| `tests/regression/test_japanese_web.py` | 回帰テスト |

### 1.1 ツールチェーンを選んだ理由

既存のブラウザ版は 2 通りある（[_research_native.md](_research_native.md) §7）。

1. `darian/web.py`（英語の studio）: 数値カーネル（`signal.cpp`、`layers.cpp`）だけを clang で wasm32 にし、前処理と制御は JS（`engine.mjs` など）。
2. `darian/native.py` の `.wasm` 出力: `embed.cc`（C++ パイプライン全体）を `zig c++ -target wasm32-wasi` でコンパイルする。

日本語では 2 の形（C++ パイプライン全体）を選んだ。1 だと日本語の記号解析・特徴量・継続長を JS に書き直すことになり、C++ と Python の 3 実装を一致させ続ける必要が出るため。ただし、この Mac には zig も emscripten も WASI の sysroot も無い。そこで **Homebrew の clang（`--target=wasm32 -ffreestanding -nostdlib`）と wasm-ld だけ**でビルドできるようにした（1 と同じ道具）。

- 日本語モードの `speech.h` と `japanese.h` が使う C ライブラリは少ない。文字列関数（`strlen`、`strcmp`、`memcmp`、`strcpy` など）は `libc/string.h` にインラインで書いた。
- `memcpy`、`memmove`、`memset` はコンパイラが生成する呼び出しにも使われる。そのため実体を `engine.cc` に置き、`-mbulk-memory` で `memory.copy` / `memory.fill` 命令にした。
- `sqrt`、`fabs`、`rintf`（偶数丸め）、`fmax` は WebAssembly の命令にした。`ldexpf` はビット操作で書いた。
- 超越関数（`exp`、`log`、`sin`、`cos`、`tanh`、`log1p`、`expm1` と、その `f` 版）は JS の `Math.*` から import する。web.py の studio と同じ方式で、倍精度で計算して float に丸める。
- ヒープは使わない（日本語エンジンは元から静的領域だけ）。作業領域・音声バッファ（最大 2400 フレーム = 25.6 秒）は wasm の線形メモリに静的に置く。スタックは 1 MiB。
- `darian/` のファイルは変えていない。`darian_jp.native.header()` が出す `voice.h` をそのまま使う。英語のビルドにも `darian/web.py` にも影響しない。

フラグ: `-std=c++17 --target=wasm32 -O3 -ffast-math -fno-exceptions -fno-rtti -ffreestanding -nostdlib -msimd128 -mbulk-memory -mnontrapping-fptoint`。SIMD 幅は `fast.h` の `tile=8`（wasm simd128）で、arm64 のネイティブ版と同じになる。

### 1.2 呼び出しの流れ

```js
import { JapaneseEngine, wav } from "./engine.mjs";
const engine = await JapaneseEngine.load(wasmBytes);   // instantiate と重みの展開（setup）
const r = engine.synthesize("^ k o [ N n i ch i w a $", { speed: 1, pause: 1, seed: 73 });
// r.audio: Float32Array（24 kHz、ピーク 0.85）、r.frames、r.readerMs、r.vocoderMs
const bytes = wav(r.audio);                              // 16 bit WAV（ネイティブの --raw と同じ丸め）
```

- 1 つの `.wasm` に 1 つの声が入る。重みは 5 bit のまま data セグメントに入り、起動時に float へ展開される。
- エラー（未知の記号、640 トークン超、2400 フレーム超、speed/pause の範囲外）は、ネイティブと同じ状態番号と文言の例外になる。
- 雑音はネイティブと同じ（xorshift32 + Box-Muller、初期位相 0.31、既定シード 73）。同じシードならネイティブとほぼ同じ波形になる（§3）。

## 2. コマンド

```sh
M=artifacts/vast/artifacts
# 3 声を 1 枚のページに（wasm を base64 で埋め込む。file:// で開ける）
.venv/bin/python -m darian_jp.web $M/pico_label/models/pico-jp.bin $M/nano_label/models/nano-jp.bin \
    $M/clear_label/models/clear-jp.bin artifacts/web/darian-ja-label.html --embed
# 埋め込まない形（HTML と声ごとの .wasm。HTTP で配る必要がある。file:// では fetch できない）
.venv/bin/python -m darian_jp.web $M/pico_label/models/pico-jp.bin artifacts/web/pico.html
# wasm だけ
.venv/bin/python -m darian_jp.web $M/pico_label/models/pico-jp.bin artifacts/web/pico-jp.wasm --wasm-only

# Node で合成（ネイティブの darian-ja と同じ出力形式）
node darian_jp/web/cli.mjs artifacts/web/pico-jp.wasm --raw --phonemes "^ k o [ N n i ch i w a $" > out.s16
node darian_jp/web/cli.mjs artifacts/web/pico-jp.wasm --dump-frames --phonemes "..."

# 一致度（wasm と、ネイティブ C++ と、Python）と速度
.venv/bin/python -m darian_jp.web.parity $M/pico_label/models/pico-jp.bin --count 21 --out artifacts/web/parity/pico.json
.venv/bin/python -m darian_jp.web.bench $M/{pico,nano,clear}_label/models/*-jp.bin --runs 5 --out artifacts/web/bench.json

# ページの自己テスト（ヘッドレス Chrome。全声・全評価文を合成し、有限・無音でないことと速度を返す）
node darian_jp/web/headless.mjs artifacts/web/darian-ja-label.html
```

### 公開用のページ（`*_irodori` の声だけ）

```sh
M=artifacts/vast/artifacts
bash scripts/local/fetch_mecari_web.sh                      # artifacts/web/mecari（WASM 3.9 MB とモデル 25 MB）
.venv/bin/python -m darian_jp.web $M/{pico,nano,clear}_irodori/models/*-jp.bin artifacts/web/public/index.html \
  --embed --public --notice darian_jp/web/notice_irodori.html --title "Darian 日本語音声（WebAssembly）" \
  --mecari artifacts/web/mecari
.venv/bin/python -m darian_jp.web.g2p_parity --texts TEXTS --limit 3000 [--wasm artifacts/web/mecari]
```

- `--public` は、サイドカーの `data` か `labels` に JSUT を含む声を拒否し、`--notice` を必須にする。
- `--mecari` を付けると、日本語の文の入力欄が出る。Google Mecari の WebAssembly 版（`mecari/` に同梱、初回にモデル約 25 MB を取得）で
  読みとアクセントを予測し、`darian_jp/web/g2p.mjs`（Python の `normalize`・`g2p(backend="mecari")`・pymecari の
  `to_prosody_symbols(style="espnet", devoice=True, extended=True)` を移したもの）で記号列にしてから合成する。
  `mecari/` があるので `--embed` でもファイルは 1 つにならない。file:// では WASM を取得できないので HTTP で配信する。
- `g2p_parity` は、pymecari の解析結果を記録して g2p.mjs に通し、Python と同じ記号列になるかを比べる。
  2026-12-18 に評価文 21 文、境界例 16 文、Common Voice の 3,000 文で全件一致した（実測）。
  `--wasm` は WASM 版の Mecari そのものも Node で動かして比べる。
  同じ 3,037 文で、WASM 版の Mecari（公式デモのビルド、モデル models-20261212）も Python と全件一致した（2026-12-18、実測。
  Node 上でモデルの読み込み 1.1 秒、変換は 3,037 文で 16.2 秒）。
- ヘッドレス Chrome の自己テスト（`#selftest`）は、`--mecari` 付きのページでは日本語 2 文を全声で合成し、有限・無音でないことも確かめる。
  手元の HTTP 配信で、Mecari の読み込み 0.9 秒、1 文の変換 9〜15 ms（M4 Max、実測）。
- `--notice` は見出しの下に出す HTML の断片（出所・ライセンス・使い方の制限）。省くと JSUT 用の警告が出る。
- 公開（GitHub Pages への push など）は、利用者の明示的な承認を得てから行う（`docs/licenses.md` §6）。

- 出力先を省くと `artifacts/web/darian-ja.html` になる。既存のファイルは `--force` が無ければ上書きしない。
- clang は `$WASM_CXX`、`/opt/homebrew/opt/llvm/bin/clang++`、`clang++` の順に探し、wasm32 の target を持つものを使う。Apple clang は wasm32 を持たない。`wasm-ld` は PATH から使う（Homebrew の `lld`）。
- ページの内容は次のとおり。
  - 声の選択、速さ・ポーズ・シードの指定。
  - 評価文 21 文の表（ID、文、記号列、再生ボタン、合成時間）。
  - 自由入力の記号列欄、WAV の保存、全文を合成して計測するボタン。
- 評価文（`configs/ja/eval_sentences.jsonl`、変更しない）は、ビルド時に各声のフロントエンドで記号列にして埋め込む。`JapaneseVoice.open(model).symbols(text=...)` を使い、label 版の声ではサイドカーに従って Mecari、無声化なしになる。21 文の記号列は 3 声とも同じ。

## 3. 一致度（実測）

`python -m darian_jp.web.parity`。条件は次のとおり。

- 機械: Apple M4 Max、macOS 26.2、Node v25.2.0、Homebrew clang/lld 22.1.7。
- コード: コミット `c99d4b3`。
- 声: 本線 3 本（`artifacts/vast/artifacts/*_label/models/*-jp.bin`）。
- 文: 評価文 21 文（Mecari の記号列、計 907 トークン）。シード 73。
- 比べた相手: ネイティブは同じ声の `darian_jp.native` ビルド（Apple clang、arm64）。Python は `JapaneseVoice` の reader。

| 項目 | pico | nano | clear |
|---|---|---|---|
| トークン・強勢（wasm = ネイティブ = `prosody.encode`） | 一致 | 一致 | 一致 |
| 36 次元特徴の最大差（対ネイティブ／対 Python） | 0 / 0（ビット一致） | 0 / 0 | 0 / 0 |
| 継続長（対ネイティブ／対 Python） | 907/907 / 907/907 | 907/907 / 907/907 | 907/907 / 907/907 |
| reader 出力 85 次元の最大絶対差（対ネイティブ） | 8.9e-6 | 7.0e-6 | 7.3e-6 |
| reader 出力 85 次元の最大絶対差（対 Python） | 9.4e-6 | 6.3e-6 | 6.3e-6 |
| 16 bit 波形（同じシード）の最大差（対ネイティブ） | 45 LSB（1.4e-3） | 33 LSB | 34 LSB |
| 16 bit 波形の相関（対ネイティブ、21 文の最小） | 0.99999978 | 0.99999989 | 0.99999990 |
| 同じ雑音での Python ボコーダとの相関（最小） | 0.999991 | 0.999996 | 0.999995 |
| 音声長 | 一致 | 一致 | 一致 |

- 数値の差の原因は 2 つ。超越関数が JS の倍精度 `Math.*` か Apple の libm か、の違いと、`-ffast-math` の下での命令選択の違い。差はネイティブ対 Python の差と同じ桁（[native-japanese.md](native-japanese.md) §5）。
- 継続長は 21 文すべてで 1 フレーム単位で一致した。原理的には、丸めの境界（x.5）の近くで 1 フレームずれうる（ネイティブと同じ注意）。
- Python 推論そのもの（`torch.randn` の雑音）とは、雑音が違うので波形は一致しない。決定的な部分は、上の「同じ雑音での Python ボコーダとの相関」で確かめた。
- 結果の JSON は `artifacts/web/parity/{pico,nano,clear}.json`（git の対象外）。

## 4. 大きさ（実測）

| 声 | `.bin` | `.wasm` | `.wasm` gzip -9 | ページ（`--embed`、1 声） | 同 gzip -9 | 参考: ネイティブ CLI |
|---|---|---|---|---|---|---|
| Pico-JP | 48,144 B | 149,956 B | 75,175 B | 218,568 B | 95,925 B | 153,976 B |
| Nano-JP | 96,983 B | 191,713 B | 122,038 B | 274,244 B | 142,188 B | 203,512 B |
| Clear-JP | 501,590 B | 594,636 B | 524,537 B | 811,474 B | 549,259 B | 616,312 B |

- 声の重みを除くと、エンジンのコードと表は約 100 KB（gzip 後は約 30 KB）。
- 3 声を 1 枚に埋め込んだページは 1,275,804 B（gzip -9 で 775,171 B）。埋め込まない形の HTML は 27,492 B で、ほかに声ごとの `.wasm` を配る。
- base64 で 4/3 倍になる。HTTP で配るなら、埋め込まない形のほうが小さい。
- wasm の線形メモリ（静的領域とスタック。合成中に増えない）は、実測で pico 11.0 MB、nano 12.1 MB、clear 16.6 MB（Node で読み込んだ直後の `memory.buffer.byteLength`）。

## 5. 速度（実測）

`python -m darian_jp.web.bench --runs 5` の条件は次のとおり。

- 機械: Apple M4 Max（16 コア）、macOS 26.2、Node v25.2.0。1 スレッド。
- コード: コミット `c99d4b3`（記録上の HEAD は `f956225`。差分は `darian/` と `darian_jp/` に無い）。
- 文: 評価文 21 文。先頭 1 文でウォームアップしたあと 21 文の合計を測った。5 回のうち中央値の回と、全回の範囲を示す。
- 合成時間は、記号列の解析から 24 kHz 波形までの壁時計。
- 負荷: 測定中は別の処理（ブラウザのタブなど）が数コアを使っていた。ロードアベレージは約 5。ネイティブは [benchmarks-ja.md](benchmarks-ja.md) の静かな測定より 5〜8% 遅く出ている。

| 声 | Node（wasm） RTF | 実時間倍率（範囲） | ms/文 | 起動（instantiate + 展開） | ネイティブ C++ 実時間倍率（同時測定） | wasm / ネイティブ |
|---|---|---|---|---|---|---|
| Pico-JP | 0.0024 | 424 倍（421–424） | 7.9 ms | 2.1 ms | 787 倍（759–796）、4.3 ms/文 | 0.54 |
| Nano-JP | 0.0028 | 356 倍（340–357） | 9.5 ms | 2.4 ms | 644 倍（635–651）、5.3 ms/文 | 0.55 |
| Clear-JP | 0.0046 | 219 倍（217–221） | 15.0 ms | 3.7 ms | 368 倍（364–368）、8.9 ms/文 | 0.60 |

- 1 巡の音声は pico 70.29 秒、nano 71.05 秒、clear 68.76 秒（1 文平均 3.3 秒）。
- 参考として、ヘッドレス Chrome 159 でも測った（同じ機械、同じ 21 文、`headless.mjs`、1 回）。pico 457 倍、nano 387 倍、clear 235 倍で、Node と同じ水準だった。結果は全文で有限、無音でない。
- wasm はネイティブのおよそ 0.55〜0.6 倍の速さ。それでも Python（torch 1 スレッド、pico 約 430 倍・clear 約 300 倍、[benchmarks-ja.md](benchmarks-ja.md)）と同じくらい速い。
- 1 文を 15 ms 以内に合成するので、メインスレッドで同期的に呼んでいる（Worker は使っていない）。

## 6. テスト

```sh
.venv/bin/python -m pytest -q tests/regression/test_japanese_web.py   # 4 件
```

- 乱数初期化の小さな声（fold、C=32、ボコーダ nano）を作って wasm にし、Node で動かす。学習済みの声は要らない。
- 確かめること:
  - 2 文で、トークン・強勢・特徴が Python と一致する（1e-6 以内）。
  - 継続長が Python と一致し、reader 出力が 1e-4 以内に収まる。
  - 音声長が `frames×256`、値が有限、ピークが 0.85 以下になる。
  - 同じ雑音の Python ボコーダとの相関が 0.999 を超える。
  - ネイティブ版（`c++` があるとき）と、トークン・継続長・特徴が完全に一致し、波形の相関が 0.9999 を超える。
  - 不正な記号・長すぎる入力・範囲外の speed を拒否する。速さでフレーム数が変わり、シードで波形が変わる。
  - ページのビルド（埋め込みと分割）を通す。pyopenjtalk が無ければ、このテストだけスキップする。
- clang（wasm32）、wasm-ld、Node のどれかが無ければスキップする。
- ヘッドレス Chrome の自己テスト（`headless.mjs`）はテストに入れていない（Chrome が要るため）。手で走らせる。

## 7. 制約と今後

- **ブラウザでの G2P は無い。** 漢字かな混じりの自由文は合成できない。入力は記号列だけで、評価文はビルド時に変換したものを埋め込んでいる。
- 1 発話は 640 トークン・2400 フレーム（25.6 秒）まで。長い文は呼び出し側で分ける（ネイティブと同じ）。
- ストリーミング（音声の逐次出力）は無い。1 発話を合成し終えてから再生する。
- 1 つの `.wasm` に 1 つの声が入る（重みはコンパイル時に埋め込む）。声を増やすと、エンジンのコード（約 100 KB）も声の数だけ重複する。
- 超越関数を JS から import しているので、ブラウザや JS エンジンが違うと末尾の桁が変わりうる（`Math.*` の精度は仕様で決まっていない）。V8（Node と Chrome）以外では一致度を測っていない。

### 7.1 ブラウザで G2P をする方法（調査）

以下は調査で、実装も計測もしていない。［確認］は出典のページやファイルで確かめたこと、［推測］は推論、［見積り］は概算。

1. **Mecari を WebAssembly で動かす。**
   - ［確認］公式に、ブラウザだけで動く WASM デモがある（<https://google.github.io/mecari/>、ソースは <https://github.com/google/mecari/tree/main/mecari/web_demo>）。
     - Emscripten と Bazel でビルドしている。
     - pitch 付きモデルではアクセント句の境界と下がり目を出す。
     - 入力文はサーバーに送らない。モデルは CacheStorage に保存される。
   - ［確認］配信サイズ: wasm が 3.9 MB（gzip 転送 1.6 MB）、モデル `mecari_prons_pitch.bin.xz` が 25.9 MB（展開すると 28.0 MB）。
   - ［確認］依存は ICU、abseil、flatbuffers など。辞書や別の形態素解析器は要らない。C++20 で、Clang 22 以上・libc++ 22 以上が必要。
   - ［確認］コードもモデルも Apache-2.0（<https://github.com/google/mecari>）。
   - ［確認］ローカルの pymecari 0.1.0 は、C++ の C API（ビルド済みの `libmecari_capi.dylib` 5.2 MB）を ctypes で呼ぶもの。sudachi にも辞書にも依存しない。
   - ［推測］学習・評価と同じ G2P を使えるのが最大の利点。境界と下がり目から `#` と `]` は作れ、`[` は pymecari の変換規則を JS に移せば作れる。
   - ［推測］欠点は転送量。約 27 MB で、声（50 KB〜0.5 MB）の数十〜数百倍になる。
   - ［見積り］工数は、デモのビルド成果物を流用すれば 0.5〜1 日、自前でビルドすれば 2〜4 日。
2. **Open JTalk 系を WebAssembly で動かす。**
   - ［確認］piper-plus（MIT、<https://github.com/ayutaz/piper-plus>）は、Rust 版 Open JTalk の jpreprocess と NAIST-JDIC を WASM に同梱している。full-context label から `_ # [ ] ^ $ ?` を付けていて、記号の体系はこのプロジェクトにいちばん近い。大きさは約 58〜60 MB（gzip で約 19 MB）。
   - ［確認］`@piper-plus/g2p`（Emscripten 版 Open JTalk、約 10 MB）は A1/A2/A3 を返す。記号はこちらで組み立てる。
   - ［確認］ほかに `wasm_open_jtalk`（2021、保守されていない、<https://github.com/hrhr49/wasm_open_jtalk>）と `openjtalkjs`（2026、初期段階、<https://github.com/keanu-thakalath/openjtalkjs>）がある。
   - ［確認］jpreprocess 本体（<https://github.com/jpreprocess/jpreprocess>）には、公式の WASM バインディングが無い。
   - ［推測］本線の声は Mecari の記号で使う前提（無声化なし）。Open JTalk の読みやアクセントで入力すると、学習・評価とずれる。使うなら ASR CER で評価し直す必要がある。
3. **サーバー側で G2P する。**
   - ［推測］小さな HTTP の口で、pymecari の記号列を返す形。実装は最小で、ブラウザに辞書もモデルも落とさなくて済む。
   - ［推測］欠点は 3 つ。入力文がサーバーに届く。往復の遅延がある。オフラインでは使えない。
   - ［見積り］工数は 0.5〜1 日。
4. ［推測］推奨の順は、(1) Mecari の WASM 化、(2) デモ用のサーバー側 G2P、(3) piper-plus の流用。
   - どの G2P も、辞書やモデルは声より桁違いに大きい。
   - 「超軽量」を前面に出すなら、G2P は別ファイルとして一度だけ取得してキャッシュする構成にする。そう明記する。
