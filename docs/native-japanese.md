# 日本語ネイティブ（C++）エンジン

Darian の C++ エンジンで日本語の音声を合成するための説明。入力は **韻律記号列**（音素とアクセント記号を空白で区切ったもの）で、テキストではない。漢字かな混じり文を記号列に変える処理（Open JTalk と辞書）は Python 側に残し、C++ には入れていない。

```
^ k o [ N n i ch i w a _ ky o ] o w a # i [ i t e N k i d e s U n e $
```

記号の意味は `darian_jp/frontend/prosody.py` の説明と同じ（`^` 発話の始まり、`$ ? !` 発話の終わり、文中の `. ? !` 文の終わり、`_` ポーズ、`#` アクセント句の境界、`[` 上昇、`]` アクセント核、`ty dy fy vy kw gw` は 2 音素に分ける、`pau` は `_`、`sil` は読み飛ばす）。

## 1. 構成

| ファイル | 役割 |
|---|---|
| `darian/japanese.h` | 記号列の解析と 36 次元特徴の計算。`darian_jp.frontend.prosody.encode` の移植。C ライブラリ以外に依存せず、ヒープも使わない |
| `darian/speech.h` | `DARIAN_JAPANESE` が定義されたときだけ、英語の前処理（辞書・発音モデル・単語規則）を外し、`plan_phonemes` / `voice_phonemes` / `render_phonemes` を有効にする |
| `darian/japanese_cli.h` | 日本語ビルドのコマンドライン（`native.cc` が英語の `main` の代わりに取り込む） |
| `darian/darian_c.h`, `darian/darian_c.cc` | C ABI（静的ライブラリ用） |
| `darian/native.py` | `emit(..., english=None)` で英語辞書なしの `voice.h` を出せるようにした。コンパイル部分を `compile_header` に切り出した（英語の動作は変えていない） |
| `darian_jp/native.py` | 日本語ビルドのコマンド |
| `darian_jp/native_parity.py` | Python 推論との一致度の測定 |
| `tests/regression/test_japanese_native.py` | 回帰テスト |

英語ビルドへの影響: 追加はすべて `#ifdef DARIAN_JAPANESE` の中にある。pico / nano / clear のデスクトップ版とデバイス版について、`native.cc` と `embed.cc` のプリプロセス結果が変更前と（空行を除いて）同一で、生成される `voice.h` もバイト単位で同一であることを確認した。既存の `tests/test_native.py tests/test_binary.py tests/test_web.py` はすべて通る。

## 2. ビルド

```sh
# コマンドラインのプログラム（声の .json サイドカーから fset を読む）
.venv/bin/python -m darian_jp.native runs/smoke_local/pico_export/pico-jp.bin darian-ja

# 静的ライブラリ（darian/darian_c.h の API）
.venv/bin/python -m darian_jp.native runs/smoke_local/pico_export/pico-jp.bin libdarian-ja.a
```

| オプション | 意味 |
|---|---|
| `--fset phone\|accent\|mora\|full` | サイドカーの `fset` を上書きする |
| `--seed N` | 既定の雑音シード（既定 73 = `JapaneseVoice.synthesize` の既定） |
| `--credit TEXT` | `--license` で表示する文 |

- 英語と同じく `CXX`（既定 `c++`）と `CXXFLAGS` が効く。フラグは `-std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti`。
- 対応する声は英語版と同じく plain / fold の reader と、cycle でないボコーダ（pico・nano・clear の構成）。
- サイドカーの `lang` が `ja` 以外なら拒否する。
- 日本語のバイナリには英語の辞書・発音モデル・単語規則を入れない（`--license` も辞書のライセンスを含まない）。

## 3. コマンドライン

```
darian-ja [-o file.wav | --raw | --bench | --dump | --dump-frames] [--speed 0.5..2] [--pause 0..4]
          [--seed N] [--fset phone|accent|mora|full] [--phonemes SYMBOLS | SYMBOLS]
```

| フラグ | 動作 |
|---|---|
| `--phonemes S` / `S` | 記号列（空白を含むので引用符で囲む）。無ければ標準入力の 1 行が 1 発話 |
| `-o FILE` | 16 bit / 24 kHz の WAV。既存のファイルは上書きしない |
| `--raw` | ヘッダ無しの s16le を標準出力へ。標準入力の各行を続けて処理 |
| `--bench` | 英語版と同じ列（`startup_ms`、`audio_s render_ms realtime_x cpu_ms peak_KiB`） |
| `--dump` | 1 行 1 JSON: `tokens`, `stress`, `features`（n×36）, `durations`, `frames` |
| `--dump-frames` | `--dump` に `reader`（f×85、正規化済みの reader 出力 = ボコーダ入力）を加える |
| `--speed X` | 0.5..2（`Reader.lengths` の `speed`） |
| `--pause X` | 0..4（`Reader.lengths` の `pause`。ポーズと境界の長さだけを伸縮） |
| `--seed N` | ボコーダ雑音のシード |
| `--fset` | 特徴セットの上書き（デバッグ用。学習時と違う値にすると音は崩れる） |

```sh
# テキストから記号列を作り（Python）、C++ で合成する
SYM=$(.venv/bin/python -m darian_jp.g2p --text "今日はいい天気ですね。" --json | jq -r .symbols)
./darian-ja -o out.wav --phonemes "$SYM"

# まとめて計測（先頭行はウォームアップ）
{ head -n 1 symbols.txt; cat symbols.txt; } | ./darian-ja --bench
```

終了コード: 0 成功、1 入力エラー（未知の記号、640 トークン超、2400 フレーム超）、2 引数エラー。

## 4. 日本語モードで外した英語の処理

`darian_jp.inference.voice.JapaneseVoice.synthesize` は `reader.inference(tok, s, feat, style, turns, speed, pause, variation=0.0, seed)` を呼び、ボコーダは `suppress=True`。C++ の日本語モードはこれに合わせ、英語ビルドが既定でかける次の処理をすべて外した（調査メモ `docs/_research_native.md` §4・§8）。

| 英語ビルドの処理 | 日本語モード |
|---|---|
| 36 次元記述子（ID 範囲・強勢・単語境界から作る） | `japanese.h` の日本語特徴に置き換え |
| auto スタイル／プロファイル（文末記号・wh 疑問・短文・前フレーズ） | 常に `neutral` のスタイルとプロファイル |
| takes（プロファイル・長さ・ピッチ・エネルギーのばらつき） | なし（`variation=0`） |
| 継続長の英語規則（文末伸長、強勢別の伸縮、機能語の短縮、境界 3 の除去、句読点 ×0.78、語頭保持） | なし。`Reader.lengths` と同じ式で、float32 と偶数丸め（`torch.round`）で計算 |
| 文末の抑揚（ending / cadence）、強調（expression / emphasize）、平滑化 6 | なし。ピッチは半径 3（7 フレーム）の平滑化だけ（`Reader.expand` と同じ） |
| 文末鼻音の高域処理（nasal） | なし |
| 文・句での分割（27 語 / 24 語）と吸気音 | なし。1 つの記号列を 1 回の reader で処理する（Python と同じ） |
| 無声の静かな区間の抑制（quiet） | あり（`suppress=True` と同じ） |

## 5. Python との一致度

`python -m darian_jp.native_parity <voice.bin> <darian-ja>` で測定。M4 Max (arm64)、未学習に近いスモーク重み（`runs/smoke_local/*`）、5 文（g2p で記号列化、計 209 トークン）、シード 73。

| 項目 | pico | nano | clear |
|---|---|---|---|
| トークン・強勢 | 一致 | 一致 | 一致 |
| 36 次元特徴の最大差 | 0（ビット一致） | 0 | 0 |
| 継続長（トークン数） | 209/209 一致 | 209/209 | 209/209 |
| reader 出力 85 次元の最大絶対差（正規化尺度） | 1.1e-6 | 1.3e-6 | 1.7e-6 |
| 同じ雑音（C++ の xorshift+Box-Muller、位相 0.31）での波形相関 | ≥ 0.999996 | ≥ 0.999999 | ≥ 0.999996 |
| 対 Python 推論の log-mel 平均絶対差 | 2.61–2.78 dB | 2.93–2.95 dB | 2.43–2.69 dB |
| 参考: Python 同士（シード違い）の log-mel 差 | 2.61–2.82 dB | 2.92–2.95 dB | 2.43–2.68 dB |
| 音声長 | 一致 | 一致 | 一致 |

- 特徴量は 4 つの特徴セットすべてで、ランダム生成の約 3000 記号列と境界例（空入力、ピッチ記号だけの句、子音で終わる句、句をまたぐ子音、`ty/dy/fy/vy/kw/gw`、`sil`/`pau`、全角空白など）について Python とビット一致した。不正な記号列（未知の記号、途中の `^`）は両方とも拒否する。
- 継続長は 1 フレーム単位で一致した。原理的には reader の数値差（1e-6 程度）で丸めの境界（x.5）をまたぐと 1 フレームずれうる。テストは「ずれは丸め境界から 1e-3 以内の位置だけ」を許す。
- 波形は乱数が違うので Python の `synthesize` とは一致しない（Python は `torch.randn` の雑音と `torch.rand` の初期位相、C++ は xorshift32 + Box-Muller と固定位相 0.31）。Python 推論は変更せず、測定側で C++ と同じ雑音を作って Python のボコーダに入れ、決定的な部分を比べた（相関 0.99999 以上）。Python 推論そのものとの log-mel 差は、Python をシード違いで 2 回回したときの差と同じ大きさで、雑音の違い以上の差は無い。

## 6. 速度とメモリ

**注意: 重みは未学習に近いスモーク学習のもの（音質は評価できない）。計算量はモデルの大きさだけで決まるので、速度は学習済みの同じ構成の声でも同じと見てよい。**

M4 Max、arm64、1 スレッド。8 文（25–79 記号）を先頭 1 行のウォームアップの後に処理した合計。`--bench` を 2 回に分けて測り、範囲で示す（他の処理との競合で 15% 程度ぶれる）。ピーク RSS は `/usr/bin/time -l` の maximum resident set size。

| 声 | パラメータ（reader 幅 C / ボコーダ幅 V） | 実時間倍率 realtime_x | 起動 | ピーク RSS | バイナリ |
|---|---|---|---|---|---|
| pico-jp | C=32 / V=16（.bin 48 KB） | 730–850 倍 | 0.3–0.5 ms | 4.2 MB | 154 KB |
| nano-jp | C=48 / V=32（.bin 97 KB） | 610–700 倍 | 0.5–0.8 ms | 4.8 MB | 204 KB |
| clear-jp | C=96 / V=64（.bin 502 KB） | 360–390 倍 | 0.8–1.3 ms | 7.6 MB | 616 KB |

- 参考: 同じ記号列を Python（`JapaneseVoice.synthesize`、torch 1 スレッド）で処理すると pico 416 倍、nano 403 倍、clear 310 倍（12 スレッドでは 55–138 倍に落ちる）。C++ は 1.2–2 倍速く、起動は 1 ms 前後で、Python・torch・辞書の読み込み（数秒）が無い。
- 参考: 英語 pico のデスクトップ版バイナリは 270 KB（発音モデルと 1 万語の辞書を含む）。日本語 pico は辞書が無い分 154 KB。
- 静的ライブラリ `libdarian-ja.a`（pico）は 137 KB。

## 7. C ABI（`darian/darian_c.h`）

```c
#include "darian_c.h"

darian_engine* e = darian_create();
darian_options o;
darian_default_options(&o);          /* speed 1, pause 1, 埋め込みシード, 声の fset */
darian_audio a;
int s = darian_synthesize_phonemes(e, "^ k o [ N n i ch i w a $", &o, &a);
if (s == DARIAN_OK) {
    /* a.samples: float, モノラル, DARIAN_SAMPLE_RATE (24000) Hz, a.count サンプル */
    darian_free_audio(&a);
} else {
    fprintf(stderr, "%s\n", darian_error_message(s));
}
darian_destroy(e);
```

```sh
.venv/bin/python -m darian_jp.native voice.bin libdarian-ja.a
cc -I darian -c app.c -o app.o
c++ app.o libdarian-ja.a -o app      # C++ ランタイムと libm のため c++ でリンクする
```

- 1 つのライブラリに 1 つの声を埋め込む（重みは `voice.h` からコンパイル時に入る）。実行時に読むファイルは無い。
- 作業領域は静的に確保しているので、**再入不可・1 プロセス 1 声**。複数スレッドから使うときはロックをかける。
- 音声バッファだけ `malloc` で返す（`darian_free_audio` で解放）。
- 出力は CLI の `--raw` と同じ値（int16 に丸めるとバイト一致することをテストで確認）。
- エラーコード: `-1` 未知の記号、`-2` 640 トークン超、`-3` fset 範囲外、`-4` 2400 フレーム（25.6 秒）超、`-5` speed/pause 範囲外、`-7` メモリ不足、`-8` 引数不正。

## 8. ARM64 / x86_64

- arm64（Apple Silicon）: 上の表。SIMD 幅は `fast.h` の `tile=8`（NEON）。
- x86_64: `CXXFLAGS="-arch x86_64"` で同じ Mac 上でクロスビルドでき、Rosetta 2 で pico が約 475 倍で動いた（参考値。ネイティブの x86 ではない）。既定の x86_64 は SSE2 だけなので `tile=4` になり、加算順の違いで arm64 版とは波形がビット一致しない（相関 0.99999995、最大差 1.5e-4）。トークン・特徴・継続長は一致する。AVX/AVX-512 機では英語版と同じく `CXXFLAGS="-march=x86-64-v3"`（`tile=8`）や `-march=x86-64-v4 -mprefer-vector-width=512`（`tile=16`）で速くなる。
- Linux では `/usr/bin/time -v` の Maximum resident set size が同じ指標（`peak_KiB` は `getrusage`）。

## 9. WASM と ESP32 への影響

- **辞書が要らない。** テキスト入力に必要な Open JTalk の辞書（この環境の `pyopenjtalk` で 114 MB）をエンジンに入れずに済む。記号列はサーバや別の前処理で作って渡せばよく、エンジン本体は声の重み（48–502 KB）と 150–620 KB 程度のコードだけになる。
- `japanese.h` はヒープを使わず C ライブラリ（`strcmp` 等と `exp/log1p/tanh`）だけに依存し、状態は約 100 KB の静的構造体 1 つ（`DARIAN_JP_TOKENS` で上限を下げれば縮む）。そのままマイコンや wasm32 に載る。
- **未対応:** 日本語の WebAssembly 出力（`embed.cc` 相当の `speak_phonemes`）と、ストリーミング／窓分割の device ビルド（`--frames`/`--window`、`stream.h`）。英語の device ビルドは `stream()` がテキスト入力の `phrases()` を前提にしているため、日本語では `#error` で止めている。対応するには `stream.h` に `plan_phonemes` を使う入口を足し、`device.py` の `storage()` を英語レイアウト無しで動くようにする必要がある（どちらも数十行規模）。ESP32 のように RAM が数百 KB の機器ではこの device ビルド（重みを実行時に展開しない）が前提になる。
- 長い入力は呼び出し側で文に分ける（C++ は 640 トークン、2400 フレームを超えるとエラー。Python は分割しないので同じ動作）。

## 10. 制約と未解決の点

- テキスト → 記号列（Open JTalk、辞書、読みの正規化）は C++ に無い。将来移植するなら辞書のサイズが課題になる。
- `japanese.h` の音素表は `darian_jp/frontend/phonemes.py` の写し。開発中に `fy`/`vy` の分割が追加されたので表に反映した。フロントエンドの記号を変えたら `japanese.h` も変える（回帰テストが全記号を照合するので、ずれると落ちる）。
- Python の `encode` は `group.index(p)`（f28 = 群内の位置）で辞書の `==` 比較を使うため、同じ群に内容が同じアクセント句（モーラ数と記号の位置が同じ）が複数あると、2 つ目以降も最初の句の位置になる（例: `a # a $` では両方 0.25）。C++ はこの挙動もそのまま再現している。意図した仕様かどうかはフロントエンド側で確認が必要（変えるなら学習データの特徴も変わる）。
- 1 発話 640 トークン・2400 フレーム（25.6 秒）まで。
- speed は 0.5..2、pause は 0..4 に制限した（Python は正の値なら何でも受ける）。
- `--dump` は reader を実行するので、2400 フレームを超える入力では特徴も出力せずにエラーになる。

## 11. テスト

```sh
.venv/bin/python -m pytest -q tests/regression/test_japanese_native.py      # 日本語ネイティブ（11 件）
.venv/bin/python -m pytest -q tests/test_native.py tests/test_binary.py tests/test_web.py  # 英語（既存）
```

回帰テストは乱数初期化の小さな声（fold, C=32, ボコーダ nano）を作ってコンパイルし、次を確かめる: 全記号を含む行・境界例・ランダム 300 行で 4 特徴セットのトークン・強勢・特徴が一致（1e-6 以内）、不正な記号の拒否、3 通りの speed/pause で継続長が一致し reader 出力が 1e-4 以内、音声長が `frames×256`・有限・ピーク 0.85 以下、同じ雑音での Python ボコーダとの相関 > 0.999、`-o` と `--raw` の一致、`--bench` の列、英語の規則文字列や辞書がバイナリに含まれないこと、静的ライブラリを C からリンクして CLI と同じ出力になること。C++ コンパイラが無ければスキップする。
