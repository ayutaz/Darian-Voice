# 英語版 Darian (Pico / Nano / Clear) 再現ベースライン

生成日時: 2026-12-16T19:28:58+0900  
生成スクリプト: `benchmarks/english/run_baseline.py`

## 計測環境

| 項目 | 値 |
| --- | --- |
| CPU | Apple M4 Max |
| macOS | 26.2 |
| プラットフォーム | macOS-26.2-arm64-arm-64bit |
| C++ コンパイラ | Apple clang version 17.0.0 (clang-1700.3.19.1) |
| Python | 3.12.12 |
| PyTorch | 2.15.0 |
| NumPy | 2.5.5 |
| torch スレッド数 | 1 |
| commit | bdfb550 |

Python は `torch.set_num_threads(1)`（OMP/MKL/vecLib も 1）、seed=73、warm は 5 回の中央値。ネイティブは 1 スレッド（実装がシングルスレッド）、seed=376（ビルド既定値）、`--bench` を 5 回走らせた中央値。

## モデルの大きさ

| モデル | .bin | .lex | reader | vocoder | 発音モデル | 合計（README 定義） | ネイティブ実行ファイル |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pico | 49,922 B | 81,592 B | 45,009 | 16,498 | 31,580 | 93,087 | 554.0 KiB |
| nano | 98,761 B | 368,502 B | 90,441 | 39,522 | 31,580 | 161,543 | 973.3 KiB |
| clear | 503,368 B | 368,502 B | 617,745 | 107,074 | 31,580 | 756,399 | 1.55 MiB |

合計は README と同じく reader + vocoder + 発音モデル（.lex 内の 31,580 パラメータ）。これとは別に、スタイル profile（11 スタイル×5 次元=55 値）が .bin に入っている。重みは 5 bit のブロック量子化。Pico は `compact.lex`、Nano/Clear は `english.lex` を使う。

## 速度とメモリ（全 5 文の合計）

| モデル | 音声長 | Python 初回 1 文目 | Python warm 合計 | Python RTF | Python 実時間倍率 | ネイティブ render 合計 | ネイティブ RTF | ネイティブ実時間倍率 | ネイティブ起動 | ネイティブ peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pico | 22.50 s | 23 ms | 57 ms | 0.0025 | 392.8× | 39.4 ms | 0.00170 | 588× | 0.001 ms | 1.92 MiB |
| nano | 22.83 s | 17 ms | 65 ms | 0.0028 | 353.6× | 40.5 ms | 0.00172 | 580× | 0.001 ms | 2.56 MiB |
| clear | 22.91 s | 20 ms | 74 ms | 0.0032 | 311.7× | 71.6 ms | 0.00302 | 331× | 0.001 ms | 3.45 MiB |

- RTF = 処理時間 / 音声長（小さいほど速い）。実時間倍率 = 音声長 / 処理時間（README の `realtime_x`）。
- Python の warm はモデル読み込み後、同じ文を繰り返した中央値。初回 1 文目はモデル読み込み直後の最初の呼び出し（読み込み時間は含まない。読み込みは別欄）。
- ネイティブの render は `--bench` の `render_ms`（起動・ファイル出力を除く）。peak RSS は `/usr/bin/time -l` の最大常駐メモリ（`-o` 実行と `--bench` 実行の最大）。

### モデル読み込みとプロセス時間

| モデル | Python 読み込み | ネイティブ build 時間 | ネイティブ初回プロセス（`-o`, 1 文目） | ネイティブ warm プロセス（中央値） | `--bench` peak RSS | 内部 ru_maxrss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pico | 7 ms | 1.6 s | 315.5 ms | 27.9 ms | 1.95 MiB | 2,000 KiB |
| nano | 24 ms | 2.1 s | 159.9 ms | 27.5 ms | 2.64 MiB | 2,704 KiB |
| clear | 27 ms | 2.0 s | 167.2 ms | 33.6 ms | 3.53 MiB | 3,616 KiB |

プロセス時間は `/usr/bin/time` を含む外側の壁時計（起動・WAV 書き出し込み）。

## 文ごとの結果

### pico

| 文 | Py 音声長 | Py cold | Py warm | Py 実時間倍率 | Py peak | Py RMS | C++ 音声長 | C++ render | C++ 実時間倍率 | C++ peak | C++ RMS | 長さの差 | DTW log-mel L1 | 同（音量合わせ） | 相関 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 4.43 s | 23 ms | 12 ms | 384.4× | 0.850 | 0.138 | 4.73 s | 7.83 ms | 603× | 0.423 | 0.067 | +0.30 s | 5.77 dB | 4.79 dB | 0.959 |
| 02 | 2.67 s | 10 ms | 8 ms | 349.1× | 0.850 | 0.147 | 2.63 s | 4.25 ms | 619× | 0.367 | 0.069 | -0.03 s | 5.99 dB | 4.82 dB | 0.953 |
| 03 | 6.63 s | 23 ms | 16 ms | 418.3× | 0.850 | 0.122 | 6.98 s | 12.50 ms | 558× | 0.398 | 0.060 | +0.34 s | 6.50 dB | 6.08 dB | 0.930 |
| 04 | 4.77 s | 15 ms | 12 ms | 401.7× | 0.850 | 0.171 | 4.82 s | 8.06 ms | 598× | 0.307 | 0.058 | +0.05 s | 8.29 dB | 3.74 dB | 0.965 |
| 05 | 4.00 s | 14 ms | 10 ms | 385.1× | 0.850 | 0.131 | 4.00 s | 6.70 ms | 597× | 0.448 | 0.063 | +0.00 s | 5.22 dB | 4.86 dB | 0.968 |

### nano

| 文 | Py 音声長 | Py cold | Py warm | Py 実時間倍率 | Py peak | Py RMS | C++ 音声長 | C++ render | C++ 実時間倍率 | C++ peak | C++ RMS | 長さの差 | DTW log-mel L1 | 同（音量合わせ） | 相関 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 4.49 s | 17 ms | 12 ms | 375.1× | 0.850 | 0.137 | 4.75 s | 8.16 ms | 582× | 0.333 | 0.061 | +0.26 s | 6.03 dB | 5.00 dB | 0.958 |
| 02 | 2.63 s | 10 ms | 8 ms | 331.7× | 0.850 | 0.143 | 2.63 s | 4.33 ms | 609× | 0.378 | 0.064 | +0.00 s | 5.82 dB | 5.01 dB | 0.952 |
| 03 | 6.74 s | 23 ms | 17 ms | 398.9× | 0.850 | 0.134 | 7.03 s | 12.57 ms | 559× | 0.350 | 0.057 | +0.29 s | 7.09 dB | 6.47 dB | 0.919 |
| 04 | 4.86 s | 19 ms | 15 ms | 324.6× | 0.850 | 0.148 | 4.92 s | 8.24 ms | 597× | 0.306 | 0.053 | +0.05 s | 7.87 dB | 3.69 dB | 0.965 |
| 05 | 4.10 s | 16 ms | 13 ms | 321.2× | 0.850 | 0.130 | 4.19 s | 7.24 ms | 579× | 0.361 | 0.061 | +0.10 s | 5.50 dB | 5.04 dB | 0.960 |

### clear

| 文 | Py 音声長 | Py cold | Py warm | Py 実時間倍率 | Py peak | Py RMS | C++ 音声長 | C++ render | C++ 実時間倍率 | C++ peak | C++ RMS | 長さの差 | DTW log-mel L1 | 同（音量合わせ） | 相関 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 4.54 s | 20 ms | 15 ms | 310.3× | 0.850 | 0.140 | 4.82 s | 14.58 ms | 331× | 0.476 | 0.077 | +0.28 s | 5.89 dB | 4.34 dB | 0.958 |
| 02 | 2.67 s | 12 ms | 10 ms | 265.5× | 0.850 | 0.159 | 2.66 s | 7.63 ms | 348× | 0.452 | 0.074 | -0.01 s | 5.74 dB | 4.83 dB | 0.953 |
| 03 | 6.79 s | 26 ms | 20 ms | 337.9× | 0.850 | 0.105 | 7.09 s | 22.15 ms | 320× | 0.524 | 0.071 | +0.30 s | 5.25 dB | 5.80 dB | 0.927 |
| 04 | 4.87 s | 19 ms | 15 ms | 315.8× | 0.850 | 0.150 | 4.98 s | 14.41 ms | 346× | 0.411 | 0.072 | +0.11 s | 6.16 dB | 3.62 dB | 0.966 |
| 05 | 4.03 s | 16 ms | 13 ms | 303.7× | 0.850 | 0.131 | 4.16 s | 12.82 ms | 325× | 0.464 | 0.075 | +0.13 s | 5.51 dB | 4.93 dB | 0.959 |

## 異常値の確認

| モデル | Python NaN/Inf | Python クリップ数 | ネイティブ NaN/Inf | ネイティブ クリップ数 | Python 決定性 |
| --- | ---: | ---: | ---: | ---: | --- |
| pico | 0/0 | 0 | 0/0 | 0 | 同じ seed で同一波形 |
| nano | 0/0 | 0 | 0/0 | 0 | 同じ seed で同一波形 |
| clear | 0/0 | 0 | 0/0 | 0 | 同じ seed で同一波形 |

クリップは |x| ≥ 0.999。Python は `Voice.__call__` が最後に peak 0.85 へ正規化するのでクリップしない。

## Python と C++ の違いについて

波形の一致（ビット一致）は求めていない。理由は次のとおり（詳細は `docs/_research_native.md` §8）。

- 乱数: Python はボコーダ雑音を `torch.randn`（seed 73）、調波初期位相を `torch.rand` で作る。C++ は xorshift32 + Box-Muller（ビルド時 seed 376）、初期位相は固定 0.31。
- 既定の制御: C++ は常に強調（expression）、文末の抑揚、スタイル自動選択、takes、鼻音処理、吸気を適用し、長い文は句で分割する。`python -m darian` の既定（`Voice.__call__`）はこれらを使わない。このため長さと抑揚が異なる。
- 名前付きでビルドするとデバイス向けビルド（`--frames/--window`、ストリーミング出力）になる。
- 比較指標: `darian.features.mel`（80 帯域、自然対数振幅）を DTW で揃え、有音フレームでの平均絶対差を dB に換算（`dtw_logmel_l1_db`）、両者を RMS で正規化してから同じ計算をしたもの（音量合わせ, `dtw_logmel_l1_db_level_matched`。C++ は出力を 0.85 に正規化しないため音量差が距離の大半を占める）、揃えた log-mel の相関（`dtw_logmel_corr`）。時間平均スペクトル包絡の差と相関、RMS 比は metrics.json にある。

### 差の大きさの目安（5 文の平均）

| モデル | 比較 | 長さの差の絶対値 | DTW log-mel L1 | 同（音量合わせ） | 相関 | RMS 比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pico | Python seed 73 vs C++ seed 376 | 0.15 s | 6.35 dB | 4.86 dB | 0.955 | 0.45 |
| pico | Python seed 73 vs Python seed 74 | 0.12 s | 2.89 dB | 2.85 dB | 0.979 | 1.02 |
| nano | Python seed 73 vs C++ seed 376 | 0.14 s | 6.46 dB | 5.04 dB | 0.951 | 0.43 |
| nano | Python seed 73 vs Python seed 74 | 0.14 s | 2.98 dB | 2.89 dB | 0.978 | 1.05 |
| clear | Python seed 73 vs C++ seed 376 | 0.16 s | 5.71 dB | 4.70 dB | 0.953 | 0.55 |
| clear | Python seed 73 vs Python seed 74 | 0.13 s | 3.10 dB | 3.03 dB | 0.978 | 1.02 |

Python 同士で seed だけ変えた差が、サンプリング由来の揺らぎの目安になる。C++ との差がこれより大きい分は、既定の制御（強調・抑揚・takes・句分割）と出力レベルの違いによる。

## ビルド設定

- pico: `python -m darian.native pico artifacts/baseline/english/native/bin/pico` → `c++ -std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti`（frames=512, window=144, `CXXFLAGS`=未設定）
- nano: `python -m darian.native nano artifacts/baseline/english/native/bin/nano` → `c++ -std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti`（frames=384, window=384, `CXXFLAGS`=未設定）
- clear: `python -m darian.native clear artifacts/baseline/english/native/bin/clear` → `c++ -std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti`（frames=512, window=512, `CXXFLAGS`=未設定）

名前付きビルドはデバイス向け（`DARIAN_DEVICE`、ストリーミング出力）なので、起動時の重み展開が無く`startup_ms` はほぼ 0。ネイティブの初回プロセスが数百 ms かかるのは、新しくリンクした実行ファイルを macOS が初回起動時に検査するためと考えられる（2 回目以降は 20〜40 ms）。

## 文

01. Good morning! I made some coffee. Would you like a cup before we leave?
02. Did you really think I would forget your birthday?
03. As the sun slipped behind the mountains, the last train crossed the river and disappeared into the evening mist.
04. She sells seashells by the seashore. The shells she sells are surely seashells.
05. Wow! That was amazing! I never thought we could win the race.
