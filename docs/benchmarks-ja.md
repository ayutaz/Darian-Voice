# 日本語の声の推論速度（Mac の実測）

学習済みの本線の日本語の声 3 本（Clear-JP / Nano-JP / Pico-JP、人手ラベル版）について、Python 推論と C++ ネイティブエンジンの CPU 推論速度を測った。**この文書の数値はすべて下記の Mac 1 台での実測値**で、推定値は含まない。別の機械では変わる。

## 1. 環境

| 項目 | 値 |
|---|---|
| 機械 | Mac16,6（MacBook Pro）、Apple M4 Max（16 コア: 性能 12 + 効率 4）、メモリ 64 GB |
| OS | macOS 26.2（25C56）、arm64 |
| Python / torch / numpy | 3.12.12 / 2.15.0 / 2.5.5（`.venv`） |
| G2P | Mecari（pymecari 0.1.0）。声のサイドカーの `g2p: mecari`、`devoice: false` に従う |
| C++ | Apple clang 17.0.0、`-std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti`（`darian_jp.native` の既定） |
| コード | コミット `c9bebcf` ＋ この文書と同じコミットでの `darian_jp/benchmark.py` の修正（§6） |
| 測定日 | 2026-12-17 |
| 他の負荷 | 測定中は他の重い処理を動かしていない。各条件は 1 つずつ順に実行した |

## 2. 声と入力

| 声 | ファイル（5 bit） | パラメータ（reader / ボコーダ） | SHA-256 先頭 |
|---|---|---|---|
| Pico-JP | `artifacts/vast/artifacts/pico_label/models/pico-jp.bin`（48,144 B） | 44,103 / 16,498 | `f0da5664a5ba19aa` |
| Nano-JP | `artifacts/vast/artifacts/nano_label/models/nano-jp.bin`（96,983 B） | 89,535 / 39,522 | `a07ea2180b7ee64a` |
| Clear-JP | `artifacts/vast/artifacts/clear_label/models/clear-jp.bin`（501,590 B） | 616,839 / 107,074 | `7433c98c057c0005` |

- 文: `configs/ja/eval_sentences.jsonl` の固定 21 文。Mecari で記号列にすると計 1025 記号（3 声とも同じ記号列）。
- 1 巡の音声の長さ: Pico 70.29 秒、Nano 71.05 秒、Clear 68.76 秒（声ごとに継続長の予測が違う。Python と C++ で同じ長さ）。
- JSUT で学習した重みは非商用の研究用。このリポジトリでも外部でも公開していない（`docs/licenses.md`）。

指標:

- **RTF**（real-time factor）= 合成時間 ÷ 音声の長さ。小さいほど速い。**実時間倍率** = 1 ÷ RTF。
- **ms/文** = 21 文の合成時間の平均。
- Python の合成時間は `JapaneseVoice.synthesize` の中（フロントエンド＋reader＋ボコーダ＋正規化）。WAV 書き出し（約 0.25 ms/文）は含まない。21 文を 1 巡ウォームアップしたあと 3 巡（63 回）の集計。
- C++ の合成時間は `--bench` の `render_ms`（記号列の解析から波形まで）。先頭 1 行のウォームアップの後の 21 文の合計。

## 3. 結果の要約（1 スレッド）

| 声 | Python・記号列入力 | Python・テキスト入力（Mecari 込み） | C++・記号列入力 | C++ / Python（記号列） |
|---|---|---|---|---|
| Pico-JP | RTF 0.0023（432–436 倍）、7.7 ms/文 | RTF 0.0026（387–390 倍）、8.6–8.7 ms/文 | RTF 0.0012（845–850 倍）、3.9–4.0 ms/文 | 1.9–2.0 倍速い |
| Nano-JP | RTF 0.0026（381–387 倍）、8.7–8.9 ms/文 | RTF 0.0029（349–351 倍）、9.7 ms/文 | RTF 0.0014（697–698 倍）、4.8–4.9 ms/文 | 1.8 倍 |
| Clear-JP | RTF 0.0033（301–302 倍）、10.9 ms/文 | RTF 0.0036（275–276 倍）、11.9 ms/文 | RTF 0.0025（402 倍）、8.1 ms/文 | 1.3 倍 |

範囲は 2 回（Python）または 3 回のうちウォームな 2 回（C++、§5）の測定の最小〜最大。どの声も 1 文（平均 3.3 秒の音声）を 12 ms 以内に合成する。

## 4. Python

コマンド（各条件を 2 回ずつ、順に実行）:

```sh
for v in pico nano clear; do
  M=artifacts/vast/artifacts/${v}_label/models/${v}-jp.bin
  for t in 1 12; do
    /usr/bin/time -l .venv/bin/python -m darian_jp.benchmark --model $M --phonemes --threads $t --repeats 3 --out bench/py-$v-phonemes-t$t.json
    /usr/bin/time -l .venv/bin/python -m darian_jp.benchmark --model $M            --threads $t --repeats 3 --out bench/py-$v-text-t$t.json
  done
done
```

`--threads 12` は torch の既定値（`torch.get_num_threads()` がこの機械で 12 を返す）と同じ。

### 4.1 速度

| 声 | 入力 | スレッド | 実時間倍率 | RTF | 平均 ms/文 | p50 ms | p95 ms | reader ms | ボコーダ ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pico | 記号列 | 1 | 432–436 | 0.00229–0.00231 | 7.67–7.74 | 6.80–6.83 | 9.26–9.33 | 2.2 | 5.4–5.5 |
| Pico | テキスト | 1 | 387–390 | 0.00256–0.00259 | 8.58–8.66 | 7.57–7.58 | 10.44–10.54 | 2.2 | 5.5 |
| Pico | 記号列 | 12 | 133–134 | 0.00747–0.00753 | 25.0–25.2 | 24.5–24.8 | 26.3–26.8 | 17.5–17.6 | 7.2–7.3 |
| Pico | テキスト | 12 | 129 | 0.00777 | 26.0 | 25.3–25.5 | 27.5–27.9 | 17.5 | 7.2–7.3 |
| Nano | 記号列 | 1 | 381–387 | 0.00258–0.00262 | 8.74–8.87 | 7.93–8.00 | 10.52–10.56 | 2.9 | 5.8–5.9 |
| Nano | テキスト | 1 | 349–351 | 0.00285–0.00287 | 9.65–9.70 | 8.62–8.65 | 11.55–11.67 | 2.9 | 5.8–5.9 |
| Nano | 記号列 | 12 | 97–98 | 0.01025–0.01027 | 34.7 | 34.0–34.1 | 36.3–36.5 | 25.3 | 9.1 |
| Nano | テキスト | 12 | 94 | 0.01060–0.01064 | 35.9–36.0 | 35.1 | 37.7–46.0 | 25.4–25.5 | 9.1–9.2 |
| Clear | 記号列 | 1 | 301–302 | 0.00331–0.00332 | 10.85–10.87 | 9.88–9.92 | 12.73–12.91 | 4.7 | 6.1 |
| Clear | テキスト | 1 | 275–276 | 0.00362–0.00364 | 11.85–11.91 | 10.69–10.81 | 13.87–13.97 | 4.7 | 6.2 |
| Clear | 記号列 | 12 | 53 | 0.01874–0.01881 | 61.3–61.6 | 60.6–60.8 | 64.3–65.1 | 48.3–48.5 | 12.7–12.8 |
| Clear | テキスト | 12 | 52 | 0.01907–0.01920 | 62.5–62.9 | 61.3–61.8 | 66.4–67.3 | 48.4–48.7 | 12.7–12.9 |

- **1 スレッドの方が 3.3–5.6 倍速い。** この大きさのモデルでは torch のスレッド分割の費用が計算量を上回り、特に reader（短い系列の逐次的な計算）が 12 スレッドで 8–10 倍遅くなる。Python で使うときは `torch.set_num_threads(1)` を勧める（`darian_jp.benchmark` の既定も 1）。
- 1 スレッドでは時間の半分以上がボコーダ（Pico 71%、Nano 66%、Clear 56%）。reader は Clear で Pico の約 2 倍。

### 4.2 G2P（Mecari）と起動

| 項目 | 実測値 | 測り方 |
|---|---|---|
| G2P（Mecari）1 文あたり | 平均 0.56–0.59 ms、中央値 0.47–0.49 ms、最大 2.0–2.2 ms | `g2p(text, backend="mecari")` を 21 文×3 巡、3 回 |
| テキスト入力のフロントエンド全体 | 0.83–0.90 ms/文（1 スレッド）、0.93–1.00 ms/文（12 スレッド） | `benchmark` の `frontend_ms`。Mecari ＋ 無声化記号の除去（`voiced`） |
| G2P の初回呼び出し（Mecari の読み込み） | 556–557 ms | 上と同じ測定の 1 文目 |
| `torch` と `darian_jp.inference.voice` の import | 368–381 ms | §4.4 のスクリプト |
| 声の読み込み（`JapaneseVoice.open`） | Pico 4.0 ms、Nano 4.4–4.6 ms、Clear 7.5–7.6 ms | `benchmark` の `cold_start_ms`（1 スレッド） |
| 最初の合成（記号列入力） | Pico 8 ms、Nano 9 ms、Clear 11 ms | `benchmark` の `first_ms`（1 スレッド） |
| 最初の合成（テキスト入力。Mecari の読み込みを含む） | Pico 547–553 ms、Nano 555–562 ms、Clear 570–575 ms | 同上 |

- テキスト入力の速度低下（1 スレッドで 10% 前後）は G2P の約 0.9 ms/文 だけで説明できる。
- 起動の大半は import（約 0.37 秒）と Mecari の読み込み（約 0.56 秒）で、声の読み込みは 10 ms 未満。

### 4.3 ピーク RSS（Python）

`/usr/bin/time -l` の maximum resident set size。

| 声 | Mecari を読み込んだプロセス（`benchmark`、1 スレッド、記号列／テキスト） | 記号列だけ（G2P を読み込まない、1 スレッド、2 回） |
|---|---:|---:|
| Pico | 455 / 456 MiB | 271 MiB |
| Nano | 456 / 458 MiB | 271–272 MiB |
| Clear | 460 / 474 MiB | 275 MiB |

- `benchmark --phonemes` も記号列を作るために Mecari を読むので、Mecari 込みの値になる。12 スレッドでは 470–482 MiB。`benchmark` の各条件の RSS は 1 回目の実行だけで測った。
- Mecari が約 185 MiB、残りの大半は torch と Python 本体。記号列だけのときの声の大きさによる差は 4 MiB 程度。

### 4.4 記号列だけのプロセス（RSS と import 時間）

```sh
cat > /tmp/rss_nog2p.py <<'EOF'
import sys, time
t = time.perf_counter()
import torch
from darian_jp.inference.voice import JapaneseVoice
imp = (time.perf_counter() - t) * 1000
torch.set_num_threads(1)
v = JapaneseVoice.open(sys.argv[1])
for line in open(sys.argv[2]):
    v.synthesize(phonemes=line.strip())
print(f"import_ms={imp:.0f}")
EOF
/usr/bin/time -l .venv/bin/python /tmp/rss_nog2p.py artifacts/vast/artifacts/pico_label/models/pico-jp.bin bench/symbols.txt
```

（`bench/symbols.txt` の作り方は §5。）プロセス全体の経過時間は 21 文で 0.64–0.71 秒。

## 5. C++ ネイティブエンジン

コマンド（`docs/native-japanese.md` の手順どおり）:

```sh
mkdir -p bench
# 1) 声ごとにビルド（サイドカーから fset=full を読む）
for v in pico nano clear; do
  .venv/bin/python -m darian_jp.native artifacts/vast/artifacts/${v}_label/models/${v}-jp.bin bench/darian-ja-$v
done
# 2) 21 文を声と同じ前処理（Mecari、devoice: false）で記号列にする
.venv/bin/python -c '
import json
from darian_jp.inference.voice import JapaneseVoice
v = JapaneseVoice.open("artifacts/vast/artifacts/clear_label/models/clear-jp.bin")
for line in open("configs/ja/eval_sentences.jsonl"):
    print(v.symbols(text=json.loads(line)["text"])[0])
' > bench/symbols.txt
# 3) 計測（先頭 1 行はウォームアップ）。声ごとに 3 回
for v in pico nano clear; do for r in 1 2 3; do
  { head -n 1 bench/symbols.txt; cat bench/symbols.txt; } | /usr/bin/time -l bench/darian-ja-$v --bench
done; done
```

ビルドは 1 声 1.1–1.2 秒。エラーは無く、3 声とも読み込み・合成できた。エンジンは 1 スレッド。

| 声 | 実時間倍率 | RTF | ms/文 | 起動 `startup_ms` | ピーク RSS（`time -l`） | `peak_KiB` | バイナリ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pico-JP | 845–850（初回 680） | 0.00118（初回 0.00147） | 3.94–3.96（初回 4.92） | 0.35–0.36 ms（初回 1.27） | 5.52 MiB | 5648 | 153,984 B |
| Nano-JP | 697–698（初回 588） | 0.00143–0.00144（初回 0.00170） | 4.85–4.86（初回 5.76） | 0.54–0.57 ms（初回 1.73） | 6.16 MiB | 6304 | 203,520 B |
| Clear-JP | 402（初回 368） | 0.00249（初回 0.00272） | 8.15（初回 8.89） | 0.82–0.84 ms（初回 2.93） | 9.42–9.44 MiB | 9648–9664 | 616,320 B |

- 「初回」はビルド直後の 1 回目の実行。2・3 回目はほぼ同じ値になったので、それを本値とした。初回が遅いのはバイナリのページ読み込みなどで、ウォームアップ 1 行では消えない分と見られる（原因は未確認）。
- 音声の長さは Python と一致した（21 文で Pico 70.293 秒、Nano 71.051 秒、Clear 68.757 秒）。
- ピーク RSS は `docs/native-japanese.md` §6 の値（スモーク重み、8 文で 4.2–7.6 MB）より大きい。今回は最長 10 秒の文があり、音声バッファと作業領域が大きくなるため。
- 声の重み（48–502 KB）はバイナリに埋め込まれていて、実行時に読むファイルは無い。G2P はエンジンに入っていないので、テキストから使うときは §4.2 の Mecari の時間（約 0.6 ms/文と初回 0.56 秒）が前処理側に加わる。

## 6. 測定ツールの修正

`darian_jp/benchmark.py --phonemes` は記号列を `g2p(text)`（既定の Open JTalk、無声化記号あり）で作っていた。本線の声はサイドカーで `g2p: mecari`、`devoice: false` を指定しているので、学習時と違う記号列で測ることになる。記号列を声自身の前処理（`voice.symbols(text=...)`、サイドカーに従う）で作るように直した。合成部分の計時は変わらない。

## 7. 英語の声との比較（同じ M4 Max、1 スレッド）

`docs/baseline/english/report.md` の英語の値（実測。入力と文は違う）:

| 声 | 英語 Python | 日本語 Python（記号列） | 英語 C++ | 日本語 C++ |
|---|---:|---:|---:|---:|
| Pico | 393 倍 | 432–436 倍 | 588 倍 | 845–850 倍 |
| Nano | 354 倍 | 381–387 倍 | 580 倍 | 697–698 倍 |
| Clear | 312 倍 | 301–302 倍 | 331 倍 | 402 倍 |

日本語の C++ は英語の前処理（辞書・発音モデル・文末規則・文分割）を通らないので、英語より速い。英語と日本語では文も入力（テキスト／記号列）も違うので、厳密な比較ではない。
