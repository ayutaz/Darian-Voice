# 上流 Darian の解析

英語 TTS「Darian」（Pico / Nano / Clear）が、テキストから 24 kHz の波形をどう作り、どう学習し、どう配布形式に詰めるかをまとめる。日本語化（Darian-Voice-jp）で変えた点と、そのまま使った点も扱う。日本語側の設計判断の詳細は [japanese-design.md](japanese-design.md) に、全体図とサイズ表は [architecture.md](architecture.md) にある。

## 表記と根拠の扱い

- **[事実]** は、コードを読んで確かめた内容。`file:line` を添える。数値の一部は `.venv/bin/python` で実際に計算して確かめた（末尾の「検証に使ったコード」を参照）。
- **[推測]** は、コードからは確定できない解釈や、意図の推定。
- 行番号の基準は次のとおり。
  - Python（`darian/*.py`）: 2026-12-16 時点の作業ツリー。
  - `darian/trainer.py`: 別の担当が `--device` などを追加している途中で、行番号が動く。このため **HEAD（bdfb550）の行番号** を使い、作業ツリーでの変更は「作業ツリーでは〜」と書き分ける。
  - C++ / JS と `native.py`、`web.py`（`speech.h`, `signal.cpp`, `engine.mjs` など）: **HEAD の行番号**。これらは 757bff9 から HEAD まで変更がない（`git diff --stat 757bff9 HEAD` に現れない）ので、旧調査メモ（`docs/_research_native.md`）の行番号と一致する。
  - 作業ツリーでは、別の担当が日本語の C++ 移植を追加している途中で、`speech.h`、`native.py`、`native.cc` が変更され、`japanese.h`、`japanese_cli.h`、`darian_c.cc`、`darian_c.h` が新しく加わっている（未コミット）。本書が解析するのは上流の C++ であり、この移植は対象外とする。作業ツリーの C++ ファイルでは、行番号がずれている場合がある。
- 記号: `B` はバッチ、`P` はトークン数（パディング込み）、`T` はフレーム数（1 フレーム = 256 サンプル = 10.67 ms）、`C` は reader の幅、`V` は vocoder の幅。

---

## 0. 全体像

```mermaid
flowchart LR
  A[テキスト] --> B[正規化<br/>normalize.py / words.h]
  B --> C[G2P<br/>辞書 + Letters モデル]
  C --> D["トークン t, 強勢 s<br/>[P]"]
  D --> E["36 次元記述子<br/>rhythm.descriptors [P,36]"]
  D --> F
  E --> F[Reader.tokens<br/>encode + duration]
  F -->|"長さ [P]"| G[Reader.expand<br/>フレーム展開 + prosody]
  G -->|"韻律 [T,5]"| H[Reader.spectrum<br/>80 mel]
  H -->|"特徴 x [T,85]"| I["Filters vocoder<br/>制御量 [2T,642]"]
  I --> J["波形 [256T]<br/>24 kHz"]
```

- [事実] 3 声とも 24 kHz、mono。1 フレームは 256 サンプル（`features.py:8-10`、TRAINING.md:3-6）。
- [事実] reader の出力 85 次元は「80 log-mel + 5 韻律（log f0, voicing, harmonicity×2, energy）」（`features.py:94-101`、`reader.py:117-133`）。
- [事実] vocoder はニューラルの波形生成器ではない。小さなネットワークが STFT 領域の制御量（振幅補正・位相補正・調波率・雑音量）を出し、固定の信号処理（パルス列 + 雑音 → 最小位相フィルタ → OLA）が波形を作る（`vocoder.py:113-185`）。

### 3 声の構成（実測）

| 声 | reader | C | vocoder | V | reader 重み数 | vocoder 重み数 | 発音モデル | 合計 | `.bin` バイト数 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| Pico | `fold` | 32 | `nano` | 16 | 45,009 | 16,498 | 31,580 | **93,087** | 49,922 |
| Nano | `fold` | 48 | `micro` | 32 | 90,441 | 39,522 | 31,580 | **161,543** | 98,761 |
| Clear | `plain` | 96 | `base` | 64 | 617,745 | 107,074 | 31,580 | **756,399** | 503,368 |

- [事実] 合計は README.md:8-14 の数値と一致する。reader の数には `takes`（26×16 = 416）と `breath`（7×70 = 490）が含まれる。
- [事実] 日本語 Pico-JP の reader 44,103 は、45,009 − 416 − 490 = 44,103 と一致する。つまり、smoke 実行の Pico-JP は `takes` と `breath` を含まない。`configs/ja/*.yaml` にも takes や breath の段は無い。
- [事実] `.bin` のヘッダ（実測）:
  - pico: `bits=5`, `{"method":"fold","c":32,"takes":1,"breath":1}`, `nano`
  - nano: `bits=5`, `{"method":"fold","c":48,"takes":1,"breath":1}`, `micro`
  - clear: `bits=5`, `{"method":"plain","c":96,"layers":5,"before":3,"after":5,"depth":6,"bridge":0,"takes":1,"breath":1}`, `base`
- [事実] 発音モデル `Letters(c=32, depth=5)` の重み数は 31,580（実測）。`english.lex` は 57,598 語、`compact.lex` は 10,093 語（実測）。

---

## 学習手順（TRAINING.md）と trainer の仕様

### 手順表

TRAINING.md:8-12 の表を転載する。

| Model | Reader | Channels | Vocoder | Final checkpoint |
| --- | --- | ---: | --- | --- |
| Clear | `plain` | 96 | `base` | Reader mix and vocoder step 3600 |
| Nano | `fold` | 48 | `micro` | Step 25000 |
| Pico | `fold` | 32 | `nano` | Step 35000 |

段ごとの命令（TRAINING.md:47-216）を、`--steps`（スケジュール長）と `--until`（停止位置）に分けて整理する。

| 段 | 命令 | `--steps` | `--until` | 主な追加オプション |
|---|---|---:|---:|---|
| 特徴抽出 | `darian.prepare work english.lex` | — | — | — |
| aligner | `darian.train_aligner` | 14000 | （無し = 14000） | — |
| 境界 | `darian.align ... --sharpen` | — | — | — |
| Clear r1 | `train_reader --edges` | 66000 | 12000 | crop 152, drop 0.085 |
| Clear r2 | `train_reader --start r1/ema-12000` | 50000 | 20000 | lr 0.00102 |
| Clear r3 | `train_reader --start r2/ema-20000` | 6220 | 1000 | `--dynamics 0.37` |
| mix | r2 と r3 を層ごとに線形補間 | — | — | duration 0.65, prosody 0.55, before 0.19, pcond 0.15, 他 0.05 |
| Clear v1 | `train_vocoder --model base` | 34000 | （無し） | aug 0.93 |
| Clear v2 | `--start v1/ema-34000 --critic 0.32` | 21600 | 3600 | `--stream`（波形 critic） |
| Clear v3 | `--start v2/ema-3600 --critic 0.54 --phase` | 13800 | 3600 | 位相 critic |
| Nano nr | `train_reader --method fold --c 48` | 65250 | 3750 | `--dynamics 0.15 --articulation 0.23` |
| Nano nv1 | `train_vocoder --model micro` | 30200 | 12000 | — |
| Nano nv2 | `--start nv1/ema-12000 --critic 0.34 --phase` | 39750 | 1000 | — |
| Nano 蒸留 | `train_echo --start nr --decoder nv2` | 62250 | 25000 | 先生 = r3/reader.pt + v3/ema-3600 |
| Pico 蒸留 | `train_echo --model nano --c 32`（ランダム初期値） | 83500 | 35000 | 同上 |
| takes / breath | `darian.takes`, `darian.breath` | — | — | 任意 |
| 書き出し | `pack --bits 5 [--calibrate work]` → `balance` → `pack` | — | — | Nano は balance 無し |

### `--steps` と `--until` の違い

- [事実] 学習率は `lr × min(1, k/warm) × (0.08 + 0.92 × (cos(kπ/steps)+1)/2)`（HEAD `trainer.py:113-114`）。cosine の分母は常に `--steps` である。
- [事実] ループは `stop = args.steps if args.until is None else args.until` まで回る（HEAD `trainer.py:48-50, 112`）。`--until` のヘルプは "Stop at this step. Keep the full learning rate schedule."（HEAD `trainer.py:166`）。
- つまり **`--steps` はスケジュールの形を決め、`--until` は途中で打ち切るだけ**。例えば r1 は 66000 ステップのスケジュールのうち 12000 で止まるので、学習率はまだ高い。この値を変えると学習結果が変わるため、再現したいときは両方を元の値のままにする。
- [事実] `--resume` は `args.json` と設定が一致しないと拒否する（HEAD `trainer.py:78-79`）。`until` は比較から外されている（HEAD `trainer.py:57`）。
- [事実] checkpoint は EMA の重み `ema-{k}.pt` で、`k ∈ {250, 500, 1000, stop}` または `k % every == 0` のとき保存する（HEAD `trainer.py:130-140`）。EMA の係数は `max(ema, 2/(k+2))`（HEAD `trainer.py:121-124`）。

### 実行環境（CPU 専用、`--threads` 既定 1）

- [事実] HEAD の trainer は CPU 専用。`torch.set_num_threads(args.threads)`（HEAD `trainer.py:51`）、`--threads` の既定値は 1（HEAD `trainer.py:169`）。`.to(device)` の呼び出しはどこにも無い。
- [事実] `align.py:132`、`prepare.py:63`、`balance.py:83`、`takes.py:115`、`breath.py:107`、`__main__.py:22` も `torch.set_num_threads(1)` に固定している。
- [事実] **作業ツリーでは** `--device`（既定 `cpu`）、`--amp none|bf16|fp16`、`--tensorboard`、`--keep`、`--milestones` が追加されている（作業ツリー `trainer.py` の `parser()` 内）。あわせて、`fetch()`（CPU でバッチを作ってから device に移す）、`place()`、`scope()`（autocast）、`darian/precision.py`（FFT・損失を float32 で計算する `@exact`）も加わった。`--threads` の既定は作業ツリーでも 1 のまま。これらは「装置の指定」として `args.json` の比較から外されている（作業ツリー `trainer.py` の `MACHINE`）。
- [事実] 日本語パイプラインは `--threads` を設定ファイルから渡す（`darian_jp/training/pipeline.py:41, 175-176`）。例えば `configs/ja/pico.yaml` は `threads: 4` と `device: ${DARIAN_DEVICE:-cuda}` を使う。

---

## (1) テキスト → 波形のデータフロー

### Python（`python -m darian`）

1. **CLI**: `__main__.py:11-36`。声の名前から `VOICES`（`__init__.py:4-8`）を引き、`Voice.packed(model, lex)` で `.bin` と `.lex` を読む（`say.py:31-38`）。
2. **正規化 + G2P**: `English.__call__`（`english.py:131-152`）。
   - `normalize.words(text)` で単語と句読点に分ける。
   - 単語ごとに `pronounce()`（`english.py:113-129`）で発音を決める。順に、全大文字の略語、"read"、同形異義語（VERBS/NOUNS）、辞書引き、弱形。
   - 辞書に無い語は、`Letters` G2P → 接尾辞ルール → 複合語分割 → 1 文字ずつ、の順に試す（`english.py:65-111`）。
   - 出力は `ids = [1, …, 2]` と `stress`。単語の間には境界 `3` を入れる。ただし "in the" のように前置詞の後の "the" では入れない（`english.py:142-148`）。句読点は `5 + ",.?!;:".index`（`english.py:6`）。
3. **記述子**: `rhythm.descriptors(t, s)` → `[P,36]`（`rhythm.py:19-62`）。
4. **Reader**: `Reader.inference`（`reader.py:164-237`）。
   1. `tokens()`: 埋め込みの和 → encode stack → `h [1,P,C]` と duration `d [1,P,2]`（`reader.py:84-91`）。
   2. `lengths()`: 各トークンのフレーム数を決める（`reader.py:152-162`）。
   3. 英語用の任意の規則: ending / phrases / expression / takes（`reader.py:188-205`）。
   4. フレームへの展開 `ix, loc`（`reader.py:206-207`）→ `expand()` → `z [1,T,C]` と韻律 `p [1,T,5]`（`reader.py:93-115`）。
   5. 韻律の後処理（ending / inflect / emphasize / takes）（`reader.py:209-230`）。
   6. `spectrum()` → 80 mel（`reader.py:117-120`）。
   7. `restored()` で正規化を戻す（`features.py:116-125`）。
5. **Vocoder**: `Filters.forward(x, noise, phase, suppress=True)`（`say.py:135-140`、`vocoder.py:146-185`）。
6. **後処理**: 文ごとに分割した場合は連結し、吸気音を挿入できる（`say.py:100-128`）。最後にピーク正規化 `y / max(|y|, 0.1) × 0.85`（`say.py:133`）。

### C++（`./pico`）

```mermaid
flowchart LR
  T[UTF-8 テキスト] --> W["Text::parse<br/>words.h:145-185"]
  W --> R["Phrase::read<br/>speech.h:247-265<br/>文・27 語で分割"]
  R --> K["Phrase::tokens<br/>speech.h:210-245<br/>辞書 / G2P / 英語規則"]
  K --> P["Phrase::plan<br/>speech.h:516-530"]
  P --> C1["context: 記述子 + encode"]
  C1 --> C2["timing: 長さ + 英語規則"]
  C2 --> C3["expand + prosody"]
  C3 --> C4["phrase: 抑揚・強勢"]
  C4 --> C5["decode: 80 mel"]
  C5 --> V["controls + synth<br/>speech.h:533-551, signal.cpp"]
  V --> O["正規化・吸気・WAV<br/>speech.h:646-672"]
```

詳しくは付録 A にある。

---

## (2) テンソルの形

### 学習時の reader バッチ（`dataset.collate`, `dataset.py:242-277`）

| キー | 形 | 内容 |
|---|---|---|
| `tok`, `s`, `lens` | `[B,P]` long | トークン ID、強勢、フレーム数（`dur`） |
| `feat` | `[B,P,36]` | 記述子（`languages.features` → 英語では `rhythm.descriptors`） |
| `curve` | `[B,P,15]` | トークンごとの輪郭: 5 本（pitch 平均・傾き、level 平均・傾き、harmonicity）+ mel の DCT 10 係数（`dataset.py:53-70`） |
| `trust` | `[B,P]` | duration 損失の重み（端の切れを 0.1 か 0 にする） |
| `turns` | `[B,5]` | 発話プロファイル `[pitch, span, energy, rate, tone]`（`dataset.py:103-109`） |
| `style` | `[B]` | `STYLES` の index |
| `ix`, `loc` | `[B,T]` | 各フレームがどのトークンに属するかと、トークン内の相対位置 0..1 |
| `y` | `[B,T,85]` | 正規化済みの目標特徴（`features.normalized`） |
| `weight` | `[B,T]` | フレームの重み（端は 0.1 か 0.28） |

- [事実] `T = min(crop, 最長フレーム数)`。crop の既定は 148（`train_reader.py:152`）。Clear の各段は 151〜152。バッチの既定は 9（`train_reader.py:151`）。
- [事実] `--edges`（`bookends`, `dataset.py:148-172`）は、先頭の無音を 16 フレーム、末尾を 20 フレームに揃える。推論時の `lengths()` も BOS=16、EOS=20 に固定するので（`reader.py:160-161`）、学習と推論の条件がそろう。

### Reader 内部

| 段 | 形 | 根拠 |
|---|---|---|
| 入力の埋め込み和 `h0` | `[B,P,C]` | `reader.py:86-87` |
| encode 後の `h` | `[B,P,C]` | `reader.py:88` |
| duration `d` | `[B,P,2]` | `reader.py:89-90` |
| 時間位置の特徴 | `[B,T,8]` → `[B,T,C]` | `reader.py:98-111` |
| `z`（before の後） | `[B,T,C]` | `reader.py:112` |
| 韻律 `p` | `[B,T,5]` | `reader.py:113-115` |
| f0 の符号 | `[B,T,26]` | `reader.py:118-119` |
| spectrum | `[B,T,80]` | `reader.py:120` |
| 出力 | `[B,T,85]` | `reader.py:133` |

### Vocoder

| 段 | 形 | 根拠 |
|---|---|---|
| 条件 `cond` | `[B,T,85]`（`--reader` の組では学習時に `[B,T,170]`） | `vocoder.py:147`, `train_vocoder.py:91-97` |
| `pre` → `temporal` | `[B,T,V]` | `vocoder.py:138-143` |
| `expand` → reshape | `[B,2T,V]` | `vocoder.py:123, 144` |
| 制御量 `controls` | `[B,2T,642]` = 257 + 257 + 64 + 64 | `vocoder.py:125, 157` |
| 雑音・波形 | `[B,256T]` | `vocoder.py:177-184` |

- [事実] vocoder の学習では、`frames` フレーム（既定 36、Clear v2 は 42、v3 は 45）を切り出し、`[B,frames,85]` と `[B,frames×256]` の組を作る（`dataset.py:306-326`）。バッチの既定は 5（`train_vocoder.py:139`）。

### 推論（実測、Pico、"The light is on."）

- トークン 15 個。`lens = [16,4,6,0,7,13,7,0,5,7,0,15,14,0,20]`。境界 `3` の長さが 0 になっている。
- reader 出力は `[1,114,85]`、制御量は `[1,228,642]`、波形は `[1, 29184]`（= 114 × 256）。

### アライナ

- [事実] 入力 `[B,T,85]` → `normalized` → `Linear(85,96)` → `Conv1d(stride 2)` → `[B,⌈T/2⌉,96]` → Mixer×6 → `Linear(96,60)` → log-softmax（`train_aligner.py:36-61`）。CTC の時間分解能は 2 フレーム（21.3 ms）。

### C++ のテンソルの形

[事実] C++ はバッチ 1 で、Python と同じ形を使う（`speech.h:267-551`）。tokens `[n]`、記述子 `[n,36]`、ctx `[n,C]`、duration `[n,2]`、時間の特徴 `[f,8]→[f,C]`、prosody `[f,5]`、f0 の符号 `[f,26]`、特徴 `[f,85]`、vocoder の hidden `[f,V]→[2f,V]`、制御量 `[2f,642]`、音声 `[256f]`。C は pico 32 / nano 48 / clear 96、V は 16 / 32 / 64、G2P の幅 G は 32。

### C++ の上限

- [事実] 非 device ビルドは `T=640` トークン、`F=2400` フレーム（25.6 秒）（`speech.h:17`）。device ビルドは `F=frames`、`T=min(frames/4,176,window)`（`device.py:19, 74`）。
- [事実] 名前付きの声は `VOICES` の frames/window で device ビルドになる: pico 512/144、nano 384/384、clear 512/512（`__init__.py:4-8`）。
- [事実] 1 フレーズは 174 トークン以下（`speech.h:264`）。

---

## (3) 音素 ID の定義

- [事実] reader の音素埋め込みは `Embedding(76, C, padding_idx=0)`（`reader.py:61`）。
- [事実] CMUdict → ID の対応は `lexicon.py:7-45`。子音 24 個を 17..40 に順に置く（`lexicon.py:8, 10`）。母音は `MAP`（`lexicon.py:9`）、R 音化母音は `RHOTIC`（`lexicon.py:11`）、無強勢の弱母音は `WEAK`（`lexicon.py:12`）で割り当てる。

| id | 意味 | id | 意味 |
|---|---|---|---|
| 0 | pad / CTC blank | 43 | AH0（シュワー） |
| 1 | BOS `^` | 44 | 語頭の AH0（"a" など） |
| 2 | EOS `$` | 45 | ER0 |
| 3 | 単語境界 | 46 | 未使用 |
| 4 | 未使用（学習時に「音のある端」として使う。`dataset.py:120-123`） | 47 IH, 48 IY0, 49 IY, 50 EH, 51 AE, 52 AH, 53 AA |
| 5..10 | `, . ? ! ; :` | 54 | AO（G の前） |
| 11..14 | 未使用 | 55 AO, 56 UH, 57 UW, 58 ER, 59 EY, 60 AY, 61 OY, 62 OW, 63 AW |
| 15, 16 | 句境界の予約（生成されない） | 64, 65 | 未使用 |
| 17..40 | P B T D K G F V TH DH S Z SH ZH HH M N NG L R Y W CH JH | 66 AAR, 67 AOR, 68（参照のみ）, 69 IHR, 70 EHR, 71 UHR |
| 41 | 弾音化した T（flap）（`lexicon.py:34-35`） | 72, 73 | 未使用 |
| 42 | 未使用 | 74 | 成節 L（AH0 L）（`lexicon.py:31-33`） |
| | | 75 | 未使用 |

コードには、ID の範囲で音の種類を判定する箇所が埋め込まれている。

- [事実] `id < 17` は非音素（境界と句読点）、`id >= 17` は音素（`reader.py:156`、`rhythm.py:21`、`speech.h:281` など）。
- [事実] `id >= 43` は母音。強勢とアクセントの対象になる（`rhythm.py:22, 72, 100, 147`）。
- [事実] 無声子音は `{17,19,21,23,25,27,29,31,39}` = P T K F TH S SH HH CH（`rhythm.py:50`、`speech.h:282`）。
- [事実] 共鳴音は `32..38`（M N NG L R Y W）（`rhythm.py:51`）。鼻音は `32..34`（`rhythm.py:163`）。
- [事実] 破裂音は `<= 22`。`articulation` 損失で重みを 1.6 倍にする（`dynamics.py:47, 61`）。`consonant = (id < 43) & (id != 36)` は英語の R（36）を子音から除く（`dynamics.py:48`）。
- [事実] 辞書と G2P の符号は `id + 80 × stress`（1 バイト）。`stress ∈ {0,1,2}`、`id ≤ 75`（`english.py:150-151`、`native.py:34`）。G2P の出力ラベルは `CODES = [0, 17..75, 123..155, 203..235]` の 126 クラス（`letters.py:14`）。強勢が付くのは 43..75 だけ。

---

## (4) 強勢の使い方

1. **reader の入力**: `Embedding(3, C)`。重み 0.31 で加える（`reader.py:62, 87`）。
2. **記述子**: dim 2「強勢のある母音」と、dim 28..31「前後の強勢母音までの距離」（`rhythm.py:23, 35, 60`）。
3. **継続長の規則**（推論時、`expression` を指定したときだけ。`rhythm.py:93-118`）:
   - 強勢 1 の母音は ×1.09。文末の句では ×1.14。
   - 強勢 2 は ×1。強勢 0 は ×0.92。
   - `connected` のとき、強勢を一つも含まない単語（機能語）を短くする。母音 ×0.86、子音 ×0.9132。
4. **ピッチアクセント**（`emphasize`, `rhythm.py:139-158`）: 強勢母音に `bell(u) − 0.72·bell(u−1.6)` の山を加える。強さは強勢 1 で `accent`、強勢 2 で `0.38·accent`。energy にも `0.16 × marks` を加える。
5. **C++**: 同じ規則が `speech.h:342-347`（継続長）と `speech.h:402-411`（アクセント）にある。C++ では、この 2 つは**常に有効**（`expr={1.19,.55,.15,.043}`、`native.py:87`）。
6. **英語の弱形**: 辞書の発音から強勢を落とす。`q % 80`（`english.py:126-128`）。

---

## (5) 36 次元の言語記述子

`rhythm.descriptors`（`rhythm.py:19-62`）。C++（`speech.h:267-296`）と JS（`engine.mjs:170-194`）にも同じ実装がある。

| dim | 意味 |
|---|---|
| 0 | 音素か（id ≥ 17） |
| 1 | 母音か（id ≥ 43） |
| 2 | 強勢のある母音（id ≥ 43 かつ s > 0） |
| 3 | 単語境界（id == 3） |
| 4 | `,`（id == 5） |
| 5 | `?`（id == 7） |
| 6 | `!`（id == 8） |
| 7 | 次の句境界が `?` |
| 8 | 次の句境界が `!` |
| 9 | 次の句境界が `,` |
| 10 | 前の句境界が `,` |
| 11 | 無声子音（17,19,21,23,25,27,29,31,39） |
| 12 | 共鳴音（32..38） |
| 13, 14 | 単語内の相対位置（前から、後ろから） |
| 15, 16 | 句内の相対位置（句境界 = 1,2,5..10,15,16） |
| 17 | 発話内での音素の順位 `(rank+.5)/(音素数+1)` |
| 18 | `log1p(単語長)/3` |
| 19 | `log1p(句長)/4` |
| 20..35 | 8 種の距離 d（単語頭、単語末、句頭、句末、前の強勢母音、次の強勢母音、発話頭、発話末）。それぞれ `exp(-0.45d)` と `exp(-0.08d)` |

- [事実] 「単語」は `id < 17` で区切られた区間。そのため、境界 3 と句読点の置き方、強勢の付け方が、記述子を通してモデル入力に効く。
- [事実] reader では `Linear(36, C)` で加える（`reader.py:63, 87`）。`NFEAT = 36`（`rhythm.py:65`）。

---

## (6) 継続長予測器

- [事実] 構造は `Linear(C, C/2) → SiLU → Linear(C/2, 2)`。encode 後の `h` に掛ける（`reader.py:72, 89`）。
- [事実] 出力は 2 つ（`reader.py:90`）。
  - `d0 = 0.65·raw0 + 2.1`: `log1p(フレーム数)` を予測する。
  - `d1 = 2·raw1`: 非音素トークン（境界・句読点）に「ポーズが有るか」を示す logit。
- [事実] 損失（`reader.py:251-255, 276-277`）:
  - `length = |d0 − log1p(lens)|`。重みは `lens > 0` かつ trust。
  - `pause = BCE(d1, lens > 0)`。非音素だけが対象。
  - 係数は 0.46 と 0.13。
- [事実] 推論時の長さ（`reader.py:152-162`）:
  - `n = expm1(clamp(d0, 0, 5)) / speed`。
  - 音素は `round(n)` を [2, 60] に収める。
  - 非音素は、`d1 > 0` なら `round(n × pause)` を [1, 90] に収め、それ以外は 0。
  - BOS は 16、EOS は 20 に固定。
- [事実] 目標の `dur` は aligner が作る（(9) を参照）。

---

## (7) F0・エネルギー・スペクトルの予測

### 目標特徴の作り方（`features.extract`, `features.py:94-101`）

| 列 | 内容 | 根拠 |
|---|---|---|
| 0..79 | log-mel。n_fft 1024、hop 256、Hann、80 帯、fmin 25 Hz、fmax 11600 Hz、Slaney 型（1 kHz 未満は線形、以上は対数。`m1=15`、`logstep=ln(6.4)/27`）。三角フィルタの行を和 1 に正規化し、`1/sqrt(0.375n)` を掛け、`log(clamp 1e-5)` を取る | `features.py:13-27, 35-43` |
| 80 | log f0。WORLD の DIO + StoneMask で、57〜490 Hz、半 hop 周期で求めて 1 つおきに取る。無声区間は対数で補間 | `features.py:46-68` |
| 81 | voicing（0/1） | 同上 |
| 82, 83 | harmonicity。±半周期ずらした波形どうしの正規化相互相関。原波形と差分の 2 種 | `features.py:71-91` |
| 84 | log RMS（hop ごと、`0.5·log(mean square)`） | `features.py:98` |

- [事実] `dataset.prepare` がさらに平滑化する（`dataset.py:83-117`）。f0 は、信頼できる点だけで補間し、中央値 ±0.94 に収め、median 3、gauss σ 1.25 をかける。energy は σ 1.1、voicing は σ 1.0、harmonicity は σ 0.75。
- [事実] 学習の目標は `normalized()` で正規化する（`features.py:104-113`）。mel は `(x+6)/2.3`、f0 は `(x−log150)·2.4`、voicing と harmonicity は `2x−1`、energy は `(x+4)/2`。

### 予測

- [事実] **韻律ヘッド**: `prosody = LayerNorm → Linear(C, 5)` を before stack の後の `z` に掛ける（`reader.py:75, 113`）。pitch だけは幅 7 の移動平均で滑らかにする（`reader.py:114`）。
- [事実] **スペクトル**:
  - `u = partial × pitch`（partial は 1..26 の対数等間隔 13 点、`reader.py:80-82`）。
  - `h = z + pcond(pros) + f0code([cos u, sin u])`。`pcond` は `Linear(5, C)`、`f0code` は `26→C→C` の MLP（`reader.py:76-77, 118-119`）。
  - `after` Mixer stack → `LayerNorm → Linear(C, 80)` に、`0.54 × energy` を加える（`reader.py:78-79, 120`）。
  - つまり、スペクトルは**予測した（または与えた）韻律を条件として**作られる。このため、推論時に韻律を書き換えても（強勢・抑揚の規則、蒸留時の摂動）スペクトルが追随する。
- [事実] **教師強制**: 学習中、確率 `teach` で正解の韻律にノイズ（0.028）を足したものを spectrum に渡す（`reader.py:128-131`）。`teach = 0.73 × max(0.23, 1 − k/(0.72·steps))`（`train_reader.py:83`）。ただし `--ear`、critic、`--decoder` を使う場合は 0 になる（`train_reader.py:87-89`）。
- [事実] **reader の損失**（`reader.py:244-285`）:

  | 項 | 係数 | 内容 |
  |---|---:|---|
  | length | 0.46 | (6) を参照 |
  | pause | 0.13 | (6) を参照 |
  | pitch | 0.44 | L1。重みは `0.14 + ((harm+1)/2)²` |
  | quality | 0.39 | voicing と harmonicity の L1 |
  | energy | 0.56 | L1 |
  | shape | 2.5 | 80 mel の L1 |
  | texture | 0.22 | 周波数方向の差分の L1 |
  | delta | 0.55 | 1 フレーム差と 6 フレーム差の L1 |

- [事実] **追加の損失**（`train_reader.py`）:
  - `--dynamics`: 分布を合わせる。スペクトルと動きのランダム射影を sort して比べる（sliced Wasserstein 型）（`dynamics.py:21-39`）。
  - `--articulation`: トークン区間ごとに 5 帯レベルの最大・最小・変化量を比べる。破裂音の重みは ×2.6（`dynamics.py:42-62`）。
  - `--ear`: aligner の Recognizer で、出力の KL を比べる（`train_aligner.py:63-69`）。
  - `--critic`: 軌跡 critic（`critic.py:25-33`）。
  - TRAINING.md の手順で使うのは `--dynamics` と `--articulation` だけ。

---

## (8) Vocoder の信号処理

`Filters`（`vocoder.py:113-185`）。Pico は `nano`（c=16, depth=2, sub=1）、Nano は `micro`（c=32）、Clear は `base`（c=64）。3 声とも `cycle=False`（`vocoder.py:188-197`）。

```mermaid
flowchart TB
  X["特徴 x [T,85]"] --> N[normalized]
  N --> PRE["pre: Linear 85→V"]
  PRE --> TM["temporal: Mixer×depth<br/>dilation 1,2,4,1 + LN"]
  TM --> EX["expand: Linear V→2V<br/>→ [2T,V]（hop 128）"]
  EX --> FI["fine: Mixer×sub + LN"]
  FI --> PJ["proj: Linear V→642"]
  PJ --> MAG["mag 257"]
  PJ --> ANG["angle 257"]
  PJ --> RAT["ratio 64→257"]
  PJ --> AIR["air 64→257"]
  X --> RS["resize → 2T"]
  RS --> ENV["env = mel80 @ base(80×257) + 0.12 + mag<br/>clamp(-12, 1)"]
  MAG --> ENV
  ENV --> CEP["cepstrum: irfft → lifter → rfft.imag<br/>= 最小位相"]
  CEP --> PSI["ψ = 最小位相 + 1.5·angle"]
  ANG --> PSI
  ENV --> RESP["response = e^env · e^{iψ}"]
  PSI --> RESP
  F0["f0 = exp(clamp(x80, 4, 6.25))"] --> CAR["carriers: 帯域制限パルス列<br/>sinc(0.936·dx)·窓·sqrt(0.96/f)"]
  CAR --> STFT1["STFT n=512 hop=128"]
  NOI["ガウス雑音"] --> STFT2["STFT n=512 hop=128"]
  RAT --> TON["tonal = σ(ratio + 5·harm − 2.35 − 2·freq)"]
  STFT1 --> MIX["Z = carrier·tonal + noise·σ(−r+0.25)·e^{clamp(air,±3)}"]
  STFT2 --> MIX
  TON --> MIX
  AIR --> MIX
  MIX --> MUL["response · Z"]
  RESP --> MUL
  MUL --> OLA["irfft · Hann → OLA(hop 128) / 1.5"]
  OLA --> WAV["波形 [256T]"]
```

### 2 つの FFT 設定

| 用途 | n_fft | hop | 窓 | 根拠 |
|---|---:|---:|---|---|
| 特徴抽出（mel の目標） | 1024 | 256 | Hann | `features.py:35-43` |
| vocoder 内部の合成 | 512 | 128（1 フレームに 2 サブフレーム） | Hann（解析と合成の両方） | `vocoder.py:114, 129, 160-161, 184` |
| C++ | `N=512`（実 IFFT は 256 点の複素 FFT で計算するので `H=256`）、サブフレーム hop 128、窓原点 `u·128−192` | | periodic Hann | `signal.cpp:10, 59, 77-84, 290` |

- [事実] mel の 80 帯（1024 点 FFT の 513 ビン上で定義）を、512 点 FFT の 257 ビンへ写す。`expand_bins` が各帯の重心ビン `peaks` を求め、257 ビンを 0..512 の格子（1024 点のビン番号）に並べる。そのうえで、帯の番号方向に σ = 1.15 の Gauss で softmax 補間する（`vocoder.py:85-93`）。基底行列は実測で `[80, 257]`。
- [事実] **最小位相**: `lifter = [1, 2, …, 2, 1, 0, …]`。log 振幅の実ケプストラムを因果側へ折り返し、rfft の虚部を位相にする（`vocoder.py:130-134, 165-166`）。学習で得る `angle × 1.5` を位相補正として加える。
- [事実] **調波の音源**: f0 をサンプル単位に線形補間し、位相を double で累積する（`vocoder.py:34-43`）。`dx = 位相/f`（周期内のサンプル位置）を使い、`sinc(0.936·dx) × (0.5+0.5cos(π·clamp(dx,±11)/11)) × sqrt(0.96/f)`。帯域を制限したパルス列になる。
- [事実] **雑音**: 入力の `noise`（学習時は `randn`、`say.py` では seed 付きの torch RNG）を STFT する（`vocoder.py:177`）。
- [事実] **混合**:
  - `r = ratio + 5·harm − 2.35 − 2·freq`。`freq` は 0..1 で、高域ほど雑音寄りになる（`vocoder.py:172-173`）。
  - 調波の重みは `σ(r)`、雑音の重みは `σ(−r+0.25)·e^{clamp(air,−3,3)}`（`vocoder.py:176-183`）。
- [事実] **OLA**: `F.fold` で重ね合わせ、`3n/(8·hop) = 1.5` で割る（`vocoder.py:96-101, 184`）。Hann² の重なり和の補正である。
- [事実] **静かな区間の抑制**（`suppress=True`）: energy が低く無声のフレームでは、mel を下げ、harmonicity を下げる（`vocoder.py:104-110`）。推論でだけ使う（`say.py:140`）。
- [事実] `cycle=True`（`pulses`, `vocoder.py:46-82`）はピッチ同期のパルスを生成する方式。同梱の 3 声と C++ では使わない（`native.py:90-91` が拒否する）。
- [事実] **vocoder の損失**（`train_vocoder.py:18-55`）:

  | 項 | 係数 | 内容 |
  |---|---:|---|
  | logs | 0.24（4 解像度の和） | 多解像度 STFT（256/64, 512/128, 1024/256, 2048/512）の log 振幅 L1 |
  | amp | 0.36 | 振幅^0.45 のスペクトル収束 |
  | merr | 1.6 | 1024 点 mel の L1 |
  | dif | 0.38 | mel の時間差分 |
  | energy | 0.25 | 96 または 64 サンプル単位の log 電力 |
  | fine | 0.95 | f0 の倍音位置で cos 重みの正規化相関を 4 帯で比べる。有声区間だけ |

  - 条件特徴は `distort`（mel の平滑化 + 雑音）で劣化させる（`train_vocoder.py:58-70, 91-97`）。`--reader` を付けると、reader が予測した特徴と正解特徴を混ぜて学習する（`train_vocoder.py:73-88`）。
- [事実] **敵対的学習**（`critic.py:84-126`）:
  - LSGAN。critic は 2 種類ある。
    - `Wave`: log スペクトル（512/96）の 2D パッチと、周期 5・11 の波形パッチ（`critic.py:43-56`）。
    - `Phase`: 256 点と 1024 点で、位相の時間進み・周波数遅れを見るパッチと、周期 7（`critic.py:59-81`）。
  - 生成器の損失は `base + amount·min(1, k/600)·(g + 1.4·feature matching)`（`critic.py:125`）。

---

## (9) アライナの学習

```mermaid
flowchart LR
  F["cond/*.npy [T,85]"] --> R["Recognizer<br/>stride 2 + Mixer×6<br/>60 クラス"]
  L["tokens → coarse<br/>(id ≥ 17) − 16"] --> CTC[CTC 損失]
  R --> CTC
  R -->|log-prob| PK["peaks: 単調ビタビ<br/>各音素の中心"]
  PK --> DU["durations: 中心の中点で区切る<br/>無音の谷をポーズに"]
  DU --> SH["--sharpen: boundaries.refine<br/>音素ごとの Gauss モデルで ±6 フレーム"]
  SH --> IT["items.json の dur"]
  SH -.->|"--guide"| RT["retime: 学習済み reader で register"]
```

- [事実] **ラベル**: `coarse(ids)` は、英語では似た音素をまとめ（41→20, 42→19, 46/44→43, 49→48, 65→62, 66→53, 67/68→54, 69→47, 70→50, 71→56, 72→60）、`id − 16` を取る（`train_aligner.py:15-33`）。クラス数は blank 0 を含めて 60（`train_aligner.py:42`）。非音素（境界・句読点）はラベルに入れない。
- [事実] **モデル**: `Linear(85,96)` → `Conv1d(k5, stride 2)` → Mixer×6（dilation 1,1,2,1,2,1） → `LN → Linear(96,60)`（`train_aligner.py:36-61`）。学習時は、ガウス雑音と、ランダムな 5 帯幅のマスク（SpecAugment 風）をかける（`train_aligner.py:46-51`）。
- [事実] **学習**: `F.ctc_loss`。入力長は `(lens+1)//2`（`train_aligner.py:103-109`）。フレームが足りない発話は除く（`(len+1)//2 >= ラベル数 + 連続重複数`、`train_aligner.py:80-82`）。検証では貪欲デコードの音素誤り率（Levenshtein）を見る（`train_aligner.py:123-134`）。既定値は steps 14000、lr 0.0016、batch 8、warm 260、clip 3.0（`train_aligner.py:140`）。
- [事実] **単調ピーク**（`align.peaks`, `align.py:13-37`）: CTC の状態列（blank と音素を交互に並べる）を単調ビタビでたどる。各音素状態の滞在区間の中点を、その音素の中心フレームとする（2 フレーム単位なので、`mid//2` で事後確率を引く）。確信度は中心での log-prob の平均。
- [事実] **継続長の割り付け**（`align.durations`, `align.py:40-71`）:
  - 隣り合う音素の境界は、中心どうしの中点にする。
  - 先頭と末尾は、エネルギーが活動している範囲で決める。
  - 音素の間に非音素があり、中心が 14 フレーム以上離れているときは、エネルギーの谷（85% 分位 − 3.65 未満）のうち最も長い区間（7 フレーム以上）をポーズとして非音素に割り当てる。
  - 合計がフレーム数と一致しなければ例外。
- [事実] **境界の補正 `--sharpen`**（`boundaries.refine`, `boundaries.py:74-86`）:
  - train から 2048 発話を選び、音素ごとに 24 次元特徴（20 帯 + voicing/harm/energy）の平均と分散を推定する。音素区間の中央 27〜73% だけを使う（`boundaries.py:21-39`）。
  - 各境界を ±6 フレームの範囲で動かす。左右の音素モデルの尤度差の累積、移動の罰則、スペクトルの変化量からコストを作り、最小の位置を選ぶ（`boundaries.py:42-71`）。動かすのは、両側が音素で、どちらも 24 回より多く出現する場合に限る。
- [事実] **`--guide`**（任意、`align.py:74-91`）: 学習済み reader の予測と実測を比べ、動的計画法で境界を合わせ直す（`boundaries.register`, `boundaries.py:89-136`）。TRAINING.md の手順では使わない。
- [事実] **出力**: `items.json`。各レコードに `dur`、`frames`、`confidence` を加え、seed 9481 でシャッフルする（`align.py:110-122`）。

---

## (10) 知識蒸留（`train_echo.py`）

Nano と Pico は、Clear の reader（`r3/reader.pt`）と vocoder（`v3/ema-3600.pt`）を固定した「先生」にして学習する。

```mermaid
flowchart TB
  TXT["items.json の tokens / stress / 記述子<br/>（音声は読まない）"] --> IN["inputs: style をランダムに選ぶ<br/>(54% neutral) + profiles + 揺らぎ"]
  IN --> TT["先生 reader.tokens → d"]
  IN --> ST["生徒 reader.tokens → ds"]
  TT --> FR["frames(): 先生の d に<br/>対数正規の揺らぎを加えて crop"]
  FR --> TE["先生 expand → z, p"]
  FR --> SE["生徒 expand → zs, ps"]
  TE --> Q["q = change(lerp(p, p+clip(ps−p), g))<br/>ピッチと energy に滑らかな摂動"]
  SE --> Q
  Q --> TS["先生 spectrum(z, q) = target"]
  Q --> SS["生徒 spectrum(zs, q) = y"]
  TS --> L["損失"]
  SS --> L
  TS --> VF["filters(): 先生 vocoder.project と<br/>生徒 vocoder.project の制御量を比べる"]
  VF --> L
```

### 損失の項（`train_echo.py:125-157`）

| 項 | 係数 | 内容 | 根拠 |
|---|---:|---|---|
| `shape` | 2.26 | 同じ韻律 `q` を与えたときの、生徒と先生の 80 mel の L1 | `:142` |
| `detail` | 0.59 | mel の時間差分の L1 | `:145` |
| `tracks` | 1.0 | 韻律の L1: `0.87·pitch + 0.64·mean(voicing, harm×2) + 0.82·energy` | `:143-144` |
| `duration` | 1.08 | 音素の `|ds0 − d0|`（log 長） | `:139` |
| `occupancy` | 0.096 | 非音素の `|ds1 − d1|`（ポーズの有無の logit） | `:140` |
| `pause` | 0.32 | 非音素で先生の `d1 > −2` の箇所の `|ds0 − d0|` | `:141` |
| `decoder` | 0.56 | vocoder の制御量の L1: `|Δmag| + 0.32|Δangle| + 0.21|Δratio| + 0.55|Δair|`。入力は `lerp(target, y.detach(), rand)` と `q` | `:87-93, 146-147` |

- [事実] README の説明（TRAINING.md:127-130「timing, pitch and energy をランダムに変え、duration・pauses・spectrum・filter response を比べる」）は、`frames()` の長さの揺らぎ（`train_echo.py:54-55`）、`change()` の pitch と energy の摂動（`train_echo.py:76-84`）、そして上の表の項に対応する。
- [事実] 蒸留に**音声は不要**。`prompts()` は `items.json` の tokens と stress だけを読む（`train_echo.py:17-32`）。音声ではなく先生の出力が目標になる。`--mix` で別のテキスト集合を加えられる（`train_echo.py:114-115, 196`）。
- [事実] 生徒の初期値: Nano は reader を `--start run/nr/ema-3750.pt`、vocoder を `--decoder run/nv2/ema-1000.pt` から始める。Pico はどちらもランダム（TRAINING.md:148-158、`train_echo.py:117-118`）。
- [事実] 先生の vocoder と生徒の vocoder は、`cycle` が一致していなければならない（`train_echo.py:119-122`）。
- [事実] 別経路として、`train_reader --teacher` の `imitate()` もある（`train_reader.py:15-27, 90-94`）。reader 単体を蒸留するもので、TRAINING.md の手順では使わない。

---

## (11) 量子化と逆量子化

- [事実] **対象**: `ndim == 2` のテンソル（Linear の重みと Embedding）はブロック量子化する。それ以外（bias、LayerNorm、depthwise conv の `(c,1,5)`）は fp16 にする（`pack.py:69-79`）。
- [事実] **ブロック量子化**（`pack.grid`, `pack.py:23-37`）:
  - ブロック長は 64（`pack.py:12`）。要素数を 64 の倍数までゼロで埋める。
  - ブロックごとに、符号付きの fp16 スケールを 1 個持つ。正の側の振幅が大きいときは符号を反転し、非対称な範囲 `[−2^(b−1), 2^(b−1)−1]`（5 bit なら [−16, 15]）の広い側を使う。
  - スケールは最小二乗で 4 回反復して決める。
- [事実] **誤差補償**（`--calibrate`, `pack.py:40-57, 111-153`）:
  - 学習データ 16 発話で推論し、各 Linear の入力の共分散 `ZᵀZ` を集める。
  - GPTQ に似た方法で、出力誤差 `(Wq − W)H` を減らすように、列ごとに符号を 2 回更新する。
  - Nano と Pico の書き出しに使う（TRAINING.md:183-192）。
- [事実] **ビット列**: `[groups × fp16 スケール][groups × 64 × bits/8 バイト]`。符号 `code = q + 2^(b−1)` を LSB first のリトルエンディアンで連続して詰める（`pack.py:64-66`）。
- [事実] **逆量子化**: `w = (code − 2^(b−1)) × scale[k/64]`。3 つの実装は同じ式を使う。
  - Python: `pack.py:82-108`
  - C++: `speech.h:55-76`（`half()` は非正規化数にも対応。`unpack(p,w,n,b)` は n<0 なら fp16 を −n 個、n>0 なら量子化として読む。2 バイトを読んで `a[0]+a[1]*256 >> (k*b%8)`）
  - JS: `engine.mjs:2, 225-247`（読み終わりの位置が `data.length` と一致しなければ例外。`engine.mjs:243`）
- [事実] **学習中の量子化（QAT）**: `--bits` を指定すると、`rounded()` が順伝播の間だけ重みを量子化値に置き換える。強さは warm の間に 0 から 1 へ上げる（HEAD `trainer.py:18-44, 116`）。既定は 0 で、TRAINING.md の手順では使わない。
- [事実] **balance**（`balance.py:44-74`）:
  - 一度量子化した声（`*-temp.bin`）を `unpack` で戻す。その reader で、学習発話 512 個について、予測 mel と実測 mel の同時モーメントを、ラグ 0, 1, 3, 10（重み 1, 0.55, 0.32, 0.13）で集める。
  - 共分散を合わせる線形写像（optimal transport の形）を作り、tanh で強さを抑える（`balance.py:11-41`）。それを最終層 `out.1` の重みと bias に掛ける（強さ 0.89）。
  - 量子化による誤差も含めて、スペクトルの平均と共分散を補正する。Clear と Pico に使う（TRAINING.md:195-201）。

---

## (12) 直列化の形式

### `.bin`（声）

書き込みは `pack.py:156-189`、読み込みは `pack.py:192-211`。

| オフセット | 内容 |
|---|---|
| `[0:32]` | `sha256(data[32:])`（`pack.py:189`。検証は `pack.py:193`） |
| `[32:36]` | u32 LE: JSON ヘッダの長さ `L`（`pack.py:188`） |
| `[36:36+L]` | JSON 配列 `[version=1, bits, params, vocoder_name, profiles]`（`pack.py:187`） |
| `[36+L:]` | 重み本体。テンソルの表は**無い**。順序と形はモデルの構造から復元する |

- [事実] `profiles` は 11 スタイル（`rhythm.py:4-16`）それぞれの 5 次元ベクトル `[pitch, span, energy, rate, tone]`。
- [事実] テンソルの並びは `parts = [reader.state_dict, (takes), (breath), vocoder.state_dict]`（`pack.py:176-184`。`insert(-1)` なので takes → breath → vocoder の順）。各部分の中は state_dict の順。
- [事実] web.py の `layout()`（`web.py:24-31`）は `[name or "", n]` の表を作る。n>0 は量子化（ndim==2）、n<0 は fp16。名前は `.weight` にだけ付き、直後の bias は無名。
- [事実] pico の実際の並び（抜粋）:
  - reader: `r.phone 2432 (=76×32)`, `r.stress 96 (=3×32)`, `r.info 1152 (=36×32)+bias`, `r.style 352 (=11×32)`, `r.profile 160 (=5×32)+bias`, `r.encode.{0..6}`, `r.post`, `r.duration.0/2`, `r.time.0/2`, `r.before.*`, `r.prosody.0/1`, `r.pcond`, `r.f0code.0/2`, `r.after.*`, `r.out.0/1`, `r.takes 416 (=26×16)`, `r.breath 490 (=7×70)`
  - `r.encode` の中身: Mixer は norm γβ、local conv(c,1,5)+bias（fp16）、up(2c×c)+bias、down+bias。`encode.2` は Attn で、qkv(3c×c)+bias、out(c×c)+bias。
  - vocoder: `v.pre 1360 (=16×85)`, `v.temporal.*`, `v.expand`, `v.fine.*`, `v.proj 10272 (=642×16)`
- [事実] `method: "fold"` の声は、`encode/before/after` の後段のブロックが前段の up/down（Mixer は 2 つおき）と qkv/out（Attn は 1 つおき）を共有する。該当するテンソルは本体から消える（`reader.py:41-55`）。共有表は `web.py:53-60` の `cfg["shared"]`（例: `r.encode.3 → r.encode.0`）。
- [事実] `unpack` は寸法を検証する。`c`、`width`、`bridge` は 256 以下、それ以外は 24 以下（`pack.py:199-204`）。

### extras: takes と breath

- [事実] **takes** `r.takes` は `Embedding(26,16)`（`reader.py:292`、生成は `takes.py:7-60`）。
  - 16 個の潜在因子から 26 次元を作る。`[0:5]` プロファイルの補正、`[5:12]` ピッチ輪郭 7 点、`[12:19]` エネルギー輪郭 7 点、`[19:26]` 音素長の輪郭 7 点。
  - 乱数は xorshift のガウス 16 個を `clamp(±1.9) × 0.62` で使う（`takes.py:63-85`。C++ は `speech.h:297-303`、JS は `engine.mjs:85-89`）。
  - 適用箇所: プロファイルは `speech.h:311`、長さは `speech.h:366-371`、ピッチとエネルギーは `speech.h:440-448`（Python は `takes.py:88-104`）。
  - 作るには「長さと話し方が似たクリップが 2 つ以上」必要（`takes.py:52-54`）。
- [事実] **breath** `r.breath` は `Embedding(7,70)`（平均 + 主成分 6 個）。
  - 70 次元の内訳: エネルギー包絡 9 点 `[0:9]`、3 段階 × 20 帯のスペクトル形 `[9:69]`、log 長 `[69]`。
  - 文と文の間の無音（10 フレーム以上）に吸気音を合成する（`breath.py:64-97`。C++ は `speech.h:606-644`、JS は `engine.mjs:15-57`）。vocoder を雑音だけのモード（`noise_only`、C++ では `air=true` で voicing=−9）で回す。
  - 作るには「無声のポーズが 7 個以上」必要（`breath.py:53-56`）。

### `.lex`（辞書 + 発音モデル）

書き込みは `spelling.py:29-51`、読み込みは `spelling.py:14-27`。

| オフセット | 内容 |
|---|---|
| `[0:4]` | `b"LEX1"` |
| `[4]` | u8 `c`（G2P の幅。実測 32） |
| `[5]` | u8 `depth`（実測 5） |
| `[6]` | u8 `bits`（実測 5） |
| `[7:11]` | u32 LE `n` = G2P 重みのバイト数（実測 23,514） |
| `[11:11+n]` | G2P モデル `Letters` の重み（`.bin` と同じ量子化形式） |
| `[11+n:]` | zlib で圧縮した、前方一致圧縮の辞書 + ライセンス文 |

- [事実] LEX1 で始まらないファイルは、Python では「辞書だけ（zlib 部分だけ）」として読める（`spelling.py:21-27`）。native と web は LEX1 を必須とする（`web.py:80-81`）。
- [事実] zlib の中身（`lexicon.py:62-98`）:

  ```
  <III  entries, chars_bytes, sounds_bytes
  2*entries bytes : (単語の共通接頭辞長, 残り長)
  chars_bytes     : 単語の残りの文字（ASCII）
  2*entries bytes : (音素列の共通接頭辞長, 残り長)
  sounds_bytes    : 音素バイトの残り
  残り             : ライセンス文（CMUdict）
  ```

  単語はソート済みで、直前のエントリとの差分で持つ。`compact.lex` は、G2P が正しく当てられない語と 1 文字の語だけを残す（`spelling.py:37-48`）。G2P の重みは両方のファイルで同じ大きさ。
- [事実] 発音モデル `Letters`（`letters.py:25-37`）:
  - 入力は `spell(w) = [1(^), ALPHABET.index(c)…, 2($)]`。`ALPHABET="_^$'a..z"`（30 記号）。
  - `Embedding(30,c)` → `Mixer(exp=2,k=5)` ×5（dilation は 3 番目だけ 2）→ `LN` → `Linear(c, 2·126)` → `(len, 2·len, 126)`。入力 1 文字につき出力スロットが 2 つある。
  - 貪欲な CTC デコードで復号する（argmax、連続重複をまとめ、blank を落とす。`letters.py:21-22`）。
  - C++ は `speech.h:160-194` の `lookup()`。入力の記号は `!i?1 : i==n-1?2 : w[i-1]=='\''?3 : w[i-1]-'a'+4` にハードコードされている（`speech.h:164`）。出力が空なら `spell()`（1 文字ずつ読む）。JS は `language.mjs:91-117`（4096 語のキャッシュ付き）。
- [事実] **C++ 内の辞書**（`native.py:24-76` → `lexicon.h`）:
  - `.lex` の zlib 辞書を一度展開し、**6 本の Huffman 符号**（単語の接頭辞長、単語の残り長、単語の文字、音素の接頭辞長、音素の残り長、音素バイト）でビット列 `dict[]` に符号化し直す。
  - 32 エントリごとに `links[]`（ビットオフセット）を持つ。`lex()` は links の先頭語で二分探索し、ブロック内を線形に探す（`lexicon.h:18-37`）。`Lexicon::get` は Huffman 木 `branch[][2]` をたどる（`lexicon.h:3-10`）。
  - JS は zlib を展開して `Map` に入れるだけ（`language.mjs:64-78`）。

### C++ への埋め込み（`voice.h`）

- [事実] **C++ は実行時にファイルを読まない**。`python -m darian.native` が `.bin` と `.lex` を torch で解釈し、定数・重み・辞書を生成ヘッダ `voice.h` に書き出す。それを `native.cc`（wasm なら `embed.cc`）と一緒にコンパイルする（`native.py:198-239`、`speech.h:9`）。
- [事実] 制約（`native.py:86-107`）:
  - `cycle`、`depth`（flow 系）、`detail`、`contours` は拒否する。
  - `16 ≤ vc ≤ c ≤ 256` かつ `c % 4 == 0`。
  - G2P のアルファベットは `_^$'a..z` に固定。
  - `r.bridge`、`r.guide`、`r.tint`、`r.origin` は拒否する。
  - つまり、C++ が扱えるのは plain/fold の reader と、cycle でない vocoder だけ。
- [事実] 生成される主な定数:
  - `G, C, V, D`（G2P 幅、reader 幅、vocoder 幅、duration 中間幅 = C/2）、`Seed`、`eb, wb`（`native.py:108-110`）。
  - 非 device ビルド: `float weights[offset]`、`int sizes[]`、`english_count`、`char packed[]`（G2P の重み + 声の重みの生バイトを 8 進エスケープの文字列で埋め込む）（`native.py:114-117`）。起動時に `setup()`（`speech.h:79-87`）が、全テンソルを float に展開し、`bank()` で mel→線形のフィルタバンクを作り、`fold()` で最小位相の変換を `v.proj` に畳み込む。
  - device ビルド（`--frames` を指定した場合。名前付きの声では自動）: `device.py:12-102` がビルド時に float 配列を生成する。ただし Mixer の `.up` と Attn の `.qkv` から始まる 4 エントリは量子化のまま `packed[]` に残し、実行時にブロックごとに `unpack` する（`speech.h:118-127`）。フィルタバンクと Hilbert カーネルもビルド時に計算する（`device.py:59-98`）。`--compact`（device.py の CLI だけ）は fp16 の重みと SparseBank を使う。
  - テンソルへのポインタ: `g_emb, g_proj, r_phone, r_stress, r_info, r_profile, r_style, r_post, r_duration, r_time, r_prosody, r_pcond, r_f0code, r_out, r_takes, r_breath, v_pre, v_proj`（`native.py:123-150`）。
  - ブロック表: `g_body, r_encode, r_before, r_after, v_temporal, v_fine` = `{norm のオフセット, up/qkv のオフセット, dilation（0 は attention）}`（`native.py:151-173`）。dilation は g.body `[1,1,2]`(+1,1)、r.before `[1,2,4,8,1]`、r.after `[1,2,4,2,1,4,1,1]`、v.temporal `[1,2,4,1]`。
  - `neutral[], excited[]`（プロファイル。excited が無ければ neutral で代用。`native.py:174-176`）、`expr[]={1.19,0.55,0.15,0.043}`（spread, contrast, accent, rise）、`partial[]`（13 個）、`peaks[]`（80 帯の中心ビン）、`labels[]`（G2P の 126 ラベル）、`styles[]`（neutral, excited, curious, amused, relieved の index）（`native.py:177-184`）。
  - **英語のルール表** `initials, weak, helpers, objects`（空白区切りの文字列）と、`reduce, verbs, nouns`（`Rule{word, phones}`）（`native.py:185-192`。元は `english.py:6-51`）。
  - 辞書と `notice`（credit + CMUdict のライセンス）（`native.py:193-194`）。

### JS（ブラウザ）への埋め込み

- [事実] `web.py` の `studio()`（`web.py:118-186`）は、`voice(data)` の `meta`（cfg）と本体を zlib で圧縮し、base64 で HTML に埋め込む。長さが同じ声が複数あるときは、XOR の差分を圧縮する（`web.py:104-115`。復元は `worker.mjs:110-115`）。
- [事実] worker は `Engine.weights(body,bits,layout)`（`engine.mjs:225`）で Float32 に展開する。`v.proj` は `fn.fold` で最小位相を畳み込む（`engine.mjs:244-245`）。

### 学習の中間ファイル

| ファイル | 内容 | 根拠 |
|---|---|---|
| `work/manifest.jsonl` | `i`, `text`, `split`（任意で `tokens`, `stress`, `style`, 日本語では `lang`, `symbols`, `fset`） | TRAINING.md:31-41, `prepare.py:15-31` |
| `work/texts.json` | 上に tokens と stress を加えたもの | `prepare.py:38` |
| `work/cond/<i>.npy` | fp16 の `[T,85]` 特徴（正規化前） | `prepare.py:43-50` |
| `work/items.json` | 上に `dur`, `frames`, `confidence` を加えたもの（train と dev） | `align.py:110-122` |
| `run/*/args.json` | 学習の引数（resume の照合、`say.load` での構築に使う） | HEAD `trainer.py:56-81`, `say.py:17-21` |
| `run/*/profiles.json` | スタイルごとのプロファイル | `train_reader.py:37`, `train_echo.py:108-109` |
| `run/*/ema-{k}.pt`, `audio-{k}.pt` | EMA の state_dict（蒸留では reader と vocoder を別々に保存） | HEAD `trainer.py:135-140` |
| `run/*/state.pt` | resume 用（model, ema, opt, rng） | HEAD `trainer.py:141-155` |

---

## (13) 英語に固有の C++ / JS / Python 処理

### C++: words.h（全体が英語のテキスト正規化）

| 行 | 内容 | 他の言語で必要なこと |
|---|---|---|
| 16 | 句読点 `,.?!;:` → mark 5..10 | 全角の句読点「、。？！」などの対応 |
| 17-18 | `digit`、`letter` は ASCII の a-z だけ | ラテン文字以外は単語として認識されない |
| 19-22, 41-58 | 英語の数詞（zero..nineteen, twenty.., hundred/thousand/million/billion/trillion） | 言語ごとの数詞展開 |
| 60-69 | 序数（first, second, -th, -ieth） | 同上 |
| 71-116 | `$` の金額（dollar/cent/and）、時刻（o'clock/oh）、年号読み（1100-1999 と 2010-2099）、序数の接尾辞 st/nd/rd/th、"point" | 同上（円、時、分など） |
| 119-120 | 敬称の略語 dr/mr/mrs/ms/prof/sr/jr/st | 削除または置換 |
| 121-127 | `U.S.A.` 形式を 1 文字ずつ読む。`a` → "ay" | 削除 |
| 131-136 | 小文字化。全部大文字なら caps フラグ | 大文字の無い言語では意味がない |
| 152-162 | UTF-8: Latin-1 を ASCII に畳み、`‘’`→`'`、`–—`→`,`、`…`→`.`、`−`→`-`。その他の非 ASCII は**捨てる**（`“”` も捨てる） | かな・漢字はすべて消える。前段に別の処理が必須 |
| 171-173 | 数字の後の am/pm → "ay m" / "p m" | 削除 |
| 175-179 | `&`→and, `%`→percent, `+`→plus, `-`→minus | 言語ごとの読み |
| 183 | 文末に `.` を補う | 句読点 ID の表に依存 |

その他の処理（`words.h:145-185`）:

- 入力の容量は 8192 バイト。
- 数値（`numeric()`, `words.h:71-116`）: 千の位のカンマを扱う。先頭が 0 の数や 16 桁以上の数は 1 桁ずつ読む。小数は "point" の後を 1 桁ずつ読む。`cardinal()`（`words.h:41-58`）は trillion まで。
- 単語（`word()`, `words.h:118-143`）は 128 字まで。

### C++: speech.h

| 行 | 内容 | 他の言語で必要なこと |
|---|---|---|
| 8-9 | `Rule` と voice.h（英語のルール表 initials/weak/helpers/objects/reduce/verbs/nouns） | 表を空にするか、言語ごとに生成する |
| 151-158 | `spell()`: 1 文字ずつ辞書を引く。`'a'` → `"\213"`（=139 = EY1）に固定 | 文字の読み方の表 |
| 160-194 | `lookup()`: G2P の入力 `w[i-1]-'a'+4`（a-z と `'` だけ）、`labels` 126 クラス | 別のアルファベットや別の G2P。音素が 59 個を超えるなら `%80` の符号化から変える |
| 199 | `t[0]=1`（BOS） | ID の表に依存 |
| 203-209 | `add`: `q%80`=id、`q/80`=stress、`phones += id>=17` | 符号化と「音素」判定の閾値 |
| 212 | wh 疑問詞 `where when how why what who which` | 疑問詞のリスト（日本語なら「か」で終わる文など） |
| 213 | `brief = 語数<=5` | 単語の概念 |
| 216-217 | 句読点マーク（重複を抑える） | — |
| 222 | "the" の前の前置詞（in of to on at for with from and）では単語境界 3 を入れない | 削除 |
| 223 | 単語の間に境界 ID 3 を入れる | 単語分割の無い言語では、アクセント句境界などに置き換える |
| 227-230 | 2〜5 文字の全大文字で、母音 `aeiouy` を含まない語、または initials の語 → 1 文字ずつ読む | 削除 |
| 231 | "read" の過去形の判定（had/has/have/already/just）。音素 `\044\201\024`（R IY1 D） | 削除 |
| 232-234 | 同形異義語（helpers/objects で動詞と名詞を区別） | 削除 |
| 235-240 | 弱形: weak の語、母音の前の `the`/`to`（`%80>=43`）を `DH IH`(26,47) / `T UH`(19,56) に、reduce の表、`soft` = 強勢を外す | 削除 |
| 244 | 文の途中で切ったときは `,`(5) を加え、EOS 2 | ID の表に依存 |
| 247-265 | `read()`: 文末 `.?!`（mark 6..8）で切る。27 語を超えたら 24 語、または 9〜26 語目の直近の句読点で切る。`n<=174` | 単語数が前提 |
| 274 | 境界の種類: `q<17` は単語境界、`5..10,15,16` は句境界、`s && q>=43` は強勢母音 | ID の範囲に依存 |
| 281-282 | 記述子のビット（(5) の dim 0..12） | **ID → 音の種類のハードコード**。別の音素集合では対応表を差し替え、モデルも学習し直す |
| 304-311 | 文末の記号（`t[n-2]==8` は `!`、`==7` は `?`）、wh、brief、前のフレーズの有無から、スタイルとプロファイルを自動で決める（JS の "auto" スタイル `worker.mjs:45-55` と同じ） | 規則の調整 |
| 331-332 | 音素の長さ: `id>=17` は [2,60]、その他はポーズ | 閾値 |
| 334-340 | 文末: 最後の母音（`>=43`）を ×1.09、最後の音素を最低 8 フレーム（その手前は 4） | 母音の判定 |
| 342-347 | 句読点 5..10 の前の「最後」の判定。境界 3 が 14 未満なら 0。**母音の強勢による伸縮** s==1: ×1.09（文末 1.14）/ s==2: ×1 / s==0: ×0.92 | 強勢の概念（日本語ではモーラの等時性があるため不要か、別の規則にする） |
| 350-363 | 強勢を含まない単語（機能語）を短くする（母音 ×0.86 / その他 ×0.9132）、句読点のポーズ ×0.78 | 削除、または言語ごとに作る |
| 366 | takes の長さ輪郭を音素（`>=17`）に適用 | — |
| 372-379 | 語頭を保つ: `t[1]==18 (B)` + `t[2]∈{35 L,36 R}`、`t[1]∈{31 HH, 26 DH}`、`35..38 (L R Y W)`、`子音+母音+境界`、単独の `44`（"a"） | **英語の音素 ID を直接参照している**。削除する |
| 398 | 文末のピッチ目標: mark 6/7/8 と wh | 言語ごとのイントネーション |
| 402, 407-408 | アクセント: 母音（`>=43`）かつ強勢あり。s==1 は 1.0、s==2 は 0.38 | 日本語では高低アクセントに置き換える |
| 441 | takes のピッチ輪郭を音素（`>=17`）に適用 | — |
| 499-500 | 最後の音素が `32..34`（M N NG）なら高域を下げる | 鼻音 ID の表 |
| 514 | `ends()`: `t[n-2]` が 6..8 | 句読点 ID に依存 |

### C++: その他

| 場所 | 内容 |
|---|---|
| `lexicon.h:18-37` | 辞書のキーは `strcmp` の ASCII 順で、128 字まで。UTF-8 のキー自体は扱えるが、words.h が非 ASCII を捨てるので届かない |
| `native.cc:123` | エラー文 "Enter a shorter line of English text." |
| `native.py:34` | 辞書の音素バイトで `q%80>=76 or q>=240` を拒否する → **id ≤ 75、stress ≤ 2 が上限** |
| `native.py:96-97` | G2P のアルファベットが `_^$'a-z` 以外なら拒否 |
| `native.py:181-182` | `styles[]` には neutral/excited/curious/amused/relieved が STYLES に含まれている必要がある |
| `letters.py:13-14` | G2P のアルファベットとラベル CODES（強勢は 43..75 だけ） |

### JS: language.mjs

| 行 | 内容 |
|---|---|
| 1-3 | 句読点の文字列、英語の数詞 |
| 5-41 | `number`, `numeric`（$、時刻、小数、序数、0 始まり、年号） |
| 43-57 | `words()`: 記号の置換、`.5`→`0.5`、minus、NFKD + **非 ASCII の削除**（47-48）、敬称、略語、am/pm、数値、トークン化 `[a-z]+('[a-z]+)*|[,.;:?!]`、文末の `.` |
| 64-78 | 辞書の展開（形式は言語に依存しない） |
| 91-117 | G2P: `"^"+w+"$"` を alphabet で引く。無い文字は "Unsupported letter." |
| 119 | `letters`: `'a'`→139 |
| 121-136 | `say()`: 全大文字の略語、"read"→[36,129,20]、verbs/nouns/helpers/objects、weak/reduce、母音の前の `the`/`to` → `[26,47]`/`[19,56]`、`q%80` で強勢を外す |
| 138-152 | `tokens()`: BOS 1、句読点 `p+5`、"the" の前置詞の結合、境界 3、`q%80`/`q/80`、EOS 2 |

### JS: worker.mjs

| 行 | 内容 |
|---|---|
| 20 | 文の途中で切ったときに `,` を加える |
| 25-34 | `.?!` で文に分け、27/24/9..26 語の規則 |
| 36 | トークン 174 の上限 |
| 44 | wh 疑問詞の正規表現 |
| 45-55 | auto スタイル（mark 7/8、wh、6 語以下の短文、profile の補正、文末の目標） |
| 56-64 | phrases: 句読点ごとのピッチ目標 `.:-.54 ?:.7(wh:-.51) !:-.25 else .23` |
| 65-75 | cadence: 文末の目標と、expression による profile の補正（6 語以下の短文） |
| 85 | `finished = .?!` |

### JS: engine.mjs

| 行 | 内容 |
|---|---|
| 69-83 | `nasal()`: 最後の音素が 32..34 |
| 92, 100 | `shape()`: 音素 `>=17` |
| 116-140 | `timing()`: C++ の `speech.h:342-363` と同じ英語の強勢規則 |
| 152-153 | `emphasize()`: 母音 `>=43` かつ強勢あり。s==1 は 1、それ以外は .38 |
| 170-194 | `describe()`: 36 次元の記述子（ID の範囲、186 行目に無声子音のリスト、共鳴音 32..38） |
| 305-309 | 音素の長さ: `id>=17` |
| 310-319 | ending: `>=43`, `>=17` |
| 320-322 | phrases: `<17` のポーズを短くする |
| 325-332 | 語頭を保つ（18+35/36, 31/26, 35..38, 44） |
| 366 | `ending()`: `>=43` |
| 385-386 | `inflect()`: `>=43`, 句読点 5..10 |
| 544 | contours: `>=17` |

その他: `studio.html` は `lang="en"`（2 行目）、placeholder "Type a sentence in English"（77 行目）、CMUdict の表記（94-95 行目）。`compare.html` は WAV を埋め込んだブラインド比較のページで、推論はしない。

### Python

| 場所 | 内容 |
|---|---|
| `normalize.py:70-123` | 英語の正規化（JS と同じ正規表現系） |
| `english.py` 全体 | 辞書、G2P、接尾辞、複合語、弱形、同形異義語 |
| `rhythm.py:19-62` | 記述子（dim 11/12 は英語の音素クラス） |
| `rhythm.py:93-171` | `timing`, `onset`, `emphasize`, `nasal`（ID 18/26/31/35..38/44 などを直接参照） |
| `say.py:57-87` | wh 疑問詞、句読点ごとのピッチ目標、cadence |
| `train_aligner.py:18-32` | 英語の音素をまとめる表 |
| `dynamics.py:48` | `id != 36`（英語の R）を子音から除く |

### 別の音素集合を使う言語に必要なこと（まとめ）

1. **ID の空間**: 音素は `17..75`（59 個）、うち母音（強勢・アクセントの対象）は `43..75`（33 個）に割り当てる。そうすれば、`>=17` / `>=43` の閾値と、`id+80*stress` の符号化（3 段階）はそのまま使える。超える場合は、`r.phone` の行数（76）、`%80` と `/80`、`native.py:34`、`letters.CODES` をすべて変える必要がある。
2. **音の種類の表**（無声子音、共鳴音、鼻音、語頭を保つ対象）は、C++ の `speech.h:282, 374-378, 500`、JS の `engine.mjs:186, 72, 326-331`、Python の `rhythm.py:50-51, 129-140, 163` にハードコードされている。新しい言語では「ID → 種類」の表を voice.h に生成するのが、最小の変更になる。記述子のビット 11/12 はモデルの入力なので、**学習時と推論時で一致させる必要がある**（学習し直しが前提）。
3. **強勢の規則**（`speech.h:342-363, 402-411`）は英語の強勢が前提。日本語では、強勢 1/2 を「高い拍/低い拍」に流用するか、規則自体を無効にする。
4. **句読点 ID 5..10** は 6 種類（`,.?!;:`）に固定されている。日本語の「、。？！」は 5..8 に写せば足りる。
5. **テキストの前処理**（words.h 全体、`speech.h:210-245`、G2P）は、丸ごと外に出す（例: pyopenjtalk で音素列を作る）。付録 B の「音素 ID の入口」から入れるのが現実的。

---

## (14) Python と C++（と JS）の違い

### 乱数（最も大きな差）

| 用途 | Python（say.py / reader） | C++ | JS |
|---|---|---|---|
| vocoder の雑音 | `torch.randn(generator=manual_seed(seed))`（`say.py:137-138`） | xorshift32 `seed^0x39a79` + Box-Muller（`speech.h:584-590, 651`。device は `stream.h:18-21`） | xorshift32 `seed^0x39a79` + Box-Muller（`engine.mjs:610-612`） |
| 調波の初期位相 | `torch.rand(1)`（`say.py:139`） | 0.31 に固定（`speech.h:591`, `stream.h:9`） | 0.31 に固定（`engine.mjs:613`） |
| takes / breath | xorshift のガウス（`takes.py:63-77`）。C++/JS と同じ系列 | 同じ | 同じ |

C++ と JS は同じ雑音系列を使う（違いは float と double だけ）。**Python の say.py は torch の RNG を使うので、波形は一致しない**（統計的に同等なだけ）。テストでも、vocoder には同じ noise と phase を与えたうえで、相対誤差 1e-3 未満を確かめている（`tests/test_native.py:59-109`）。

### 既定の制御パラメータ

- [事実] C++ は常に次を適用する: `expr={1.19,.55,.15,.043}`（emphasize）、文末の `ending`、auto のスタイルとプロファイル、takes（variation 0.62）、鼻音の処理、吸気 0.011（`speech.h:304-311, 398, 497-510`、`native.py:87`）。
- [事実] Python の `Voice.__call__` の既定は、expression・cadence・ending なし、`breath=0.018`、文の分割なし（`say.py:100-133`）。つまり、**同じ .bin でも、Python の既定と C++ ではイントネーションと継続長の規則が違う**。
- [事実] JS は `meta.sampling` 次第（`web.py:137-148`。既定は steps と temperature だけ）。`auto` スタイルのときだけ C++ と同じ規則になる。
- [事実] C++ のフレーズ分割（27 語 / 24 語）は JS の worker と同じだが、Python には無い。
- [事実] C++ の前処理（words.h の手書きパーサ）と、Python/JS の正規表現（`normalize.py:70-123`、`language.mjs:43-57`）は、だいたい同じ結果になるように作られている（`tests/test_binary.py:58-61` で数の読みの一致を確かめている）。ただし Unicode の扱いは違う。C++ は Latin-1 の表だけ、Python と JS は NFKD を使う。
- [事実] Python の `English.lookup` は、G2P が失敗したときに接尾辞の規則と複合語の分割を試す（`english.py:72-111`）。C++ と JS は、直接 1 文字ずつ読む方に落ちる。LEX1 の場合は G2P がほぼ常に何かを返すので、この差は実際にはほとんど出ない。

### 入口の違い

- [事実] **JS には音素 ID を直接受ける入口がある**: `Engine.render(t,s,options)` と `Engine.plan(t,s,…)`（`engine.mjs:288, 608-614`）。
- [事実] **Python にもある**: `Reader.inference(tok, s, feat, style, turns, …)`（`reader.py:164`）に `descriptors(t, s)` を渡す（`say.py:88-97` が手本）。
- [事実] **C++ には無い**。入口は `phrases(text,…)`（`speech.h:553`）→ `Phrase::read` → `Phrase::tokens` だけ。追加する方法は付録 B にある。

### 丸めと数値精度

- [事実] 長さの丸め: Python の `Reader.lengths` は `torch.round`（偶数への丸め、`reader.py:154-158`）。C++ は `int(x+.5)`（`speech.h:13`）、JS は `Math.round`。ちょうど .5 のときだけ差が出る。
- [事実] C++ は `-ffast-math`（再結合、FMA）と、タイル単位の SIMD 内積（`layers.cpp:43-112`）を使う。
- [事実] 近似関数（`fast.h`, `signal.cpp`）:
  - `exponential()`（`fast.h:19-28`）: ±48 でクリップし、6 次多項式と 2^q で計算する。Mixer の SiLU（`layers.cpp:138`）、包絡の `exp`（`signal.cpp:187`）、harmonic/breath の odds（`signal.cpp:305-307`）に使う。
  - `polar()`（`signal.cpp:23-32`）: sin/cos の多項式近似。雑音の Box-Muller と、応答の複素化に使う。
  - それ以外は libm の `expf/sinf/cosf/logf`。wasm の studio では、JS の double の Math.* を float にして使う。
- [事実] 最小位相の計算: Python はケプストラム（irfft → rfft、`vocoder.py:165-166`）。C++ は等価な線形の離散 Hilbert カーネル `kernel[j] = -cot(πj/512)/256`（j が奇数）を、`phase` 行列と `v_proj` の位相の行に畳み込み済み（`signal.cpp:155-163, 230-234`）。`clamp(-12,1)` で切れた分だけ、実行時に位相を補正する（`signal.cpp:176-197`）。数学的には同じだが、丸め誤差は違う。
- [事実] 調波の位相の累積: 非 device は double、device は uint32 の固定小数（`signal.cpp:99-111`）。Python は double の cumsum（`vocoder.py:36`）。
- [事実] C++ の f0 は `exp(clamp(x80, 4, 6.25))`（約 55〜518 Hz）。パルスは `sinc(0.936·dx)·(0.5+0.5cos(πdx/11))·sqrt(0.96/f)` で、|dx| ≥ 11 なら 0（`signal.cpp:87-118`）。Python と同じ式。
- [事実] C++ は調波と雑音を 1 回の複素 FFT（実部 = carrier、虚部 = noise）で同時に変換し、あとで分ける（`signal.cpp:292-316`）。voicing は x[82] を frac 0.25/0.75 で補間する（`signal.cpp:287-288`）。
- [事実] Attention: Python は padding を −1e4 でマスクする（`reader.py:36`）。C++ と JS は padding を持たない（バッチ 1 なので実害はない）。
- [事実] 量子化した重みの復元は 3 つの実装で同じ式なので、差は出ない。
- [事実] テストで測った一致度:
  - layers: 1e-5（`test_native.py:55`）
  - JS の plan と Python の reader: 1e-4。JS の波形と Python: 相対 0.4%（`test_web.py:90-93`）
  - C++ device の窓あり/窓なし: ビット一致（`test_binary.py:203-208`）
  - wasm の非 device と device のストリーム: 相関 0.999 超（`test_binary.py:121-122`）
  - compact（fp16）: 相関 0.95 超（`test_binary.py:214`）

---

## (15) 感情スタイル: STYLES とプロファイルの学習

```mermaid
flowchart LR
  M["manifest の style 欄<br/>（省略時は neutral）"] --> P["dataset.prepare<br/>STYLES.index(style)"]
  A["音声"] --> C["controls（5 次元）<br/>pitch, span, energy, rate, tone"]
  P --> E["r.style Embedding(11,C) ×0.21"]
  C --> T["turns → r.profile Linear(5,C) ×0.47"]
  C --> PR["TextClips.profiles()<br/>スタイルごとの中央値"]
  PR --> J["profiles.json"]
  J --> H[".bin ヘッダ"]
  H --> I["推論: profiles[style] を turns に"]
```

- [事実] `STYLES` は 11 個: neutral, worried, curious, disappointed, amused, relieved, sad, angry, excited, surprised, annoyed（`rhythm.py:4-16`）。
- [事実] 学習レコードの `style` 欄は任意で、既定は `"neutral"`（`dataset.py:110`）。値は STYLES の文字列と完全に一致する必要がある。一致しないと `STYLES.index` が ValueError を出す。
- [事実] スタイルは 2 つの経路で reader に入る（`reader.py:86`）。
  1. `r.style = Embedding(11, C)`。スタイルの index で引き、重み 0.21 で加える（`reader.py:64`）。
  2. `r.profile = Linear(5, C)`。5 次元の発話プロファイル `turns` を重み 0.47 で加える（`reader.py:65`）。
- [事実] 学習時の `turns` は、その発話の音声から計算する（`dataset.py:103-109`）。
  - pitch: f0 の中央値
  - span: f0 の 12〜88% 幅
  - energy: エネルギーの 85% 分位
  - rate: 1 秒あたりの音素数
  - tone: 大きい区間の harmonicity

  それぞれ標準化して ±2.8 に収める。学習中は、さらにガウスの揺らぎ 0.06 を加える（`train_reader.py:82`）。
- [事実] **プロファイル表**: `TextClips.profiles()` は、学習データに現れたスタイルごとに `turns` の中央値を取る（`dataset.py:211-217`）。`train_reader` がこれを `profiles.json` に書き（`train_reader.py:37`）、`pack` がヘッダに入れる（`pack.py:164, 187`）。推論では `profiles[style]` を `turns` として使う（`say.py:56`）。
- [事実] 学習データに無いスタイルは profiles.json に入らない。英語の `Voice.plan` でそのスタイルを指定すると KeyError になる（`say.py:56`）。日本語の `darian_jp/inference/voice.py:102` は neutral に置き換えて続行する。
- [事実] 蒸留（`train_echo`）は、先生の `profiles.json` に neutral があることを求める。無いスタイルは neutral のプロファイルで代用する（`train_echo.py:111-113`）。生徒には、54% の確率で neutral を、残りでは 11 スタイルから一様に選んだものを与える（`train_echo.py:45-48`）。
- [事実] C++ の auto スタイルが使うのは neutral, excited, curious, amused, relieved（`native.py:181-182`、`speech.h:304-311`）。excited のプロファイルが無ければ neutral で代用する（`native.py:174-176`）。web の studio は、この 5 つがそろっているときだけ "auto" を出す（`web.py:142-147`）。
- [事実] 同梱の英語の 3 声は、11 スタイルすべてのプロファイルを持っている（実測）。つまり英語の学習データには、11 種類のラベルがすべて付いていた。
- **必要なデータ**:
  - [事実] プロファイルを作るには、各スタイルに最低 1 クリップ。
  - [推測] 埋め込みとプロファイルの差を学ぶには、スタイルごとに相当数のクリップ（同じ話者・同じ録音条件で、話し方だけを変えたもの）が要る。英語で使ったデータセットとその量は、リポジトリからは分からない。
- [推測] **注意（日本語）**: JSUT は neutral だけなので、Clear-JP の `r.style` の neutral 以外の行は勾配を受けない。初期値のまま、AdamW の weight decay で縮むだけになる。一方で蒸留では、生徒にその行がランダムに与えられる（`train_echo.py:45-46`）。そのため、neutral 以外を指定したときの効果は不定になる。JSUT で学習した声では neutral だけを使うべきである。

---

## (16) 日本語化で変える必要があったこと

詳しくは [japanese-design.md](japanese-design.md) にある。ここではコード上の事実だけを挙げる。

### 上流コア（`darian/`）の変更

コミット eee57b4 と b3a1bc2 で、次の 7 ファイルに手が入っている（`git diff --stat 757bff9 HEAD -- darian/`）。

| ファイル | 変更 |
|---|---|
| `darian/languages.py`（新規） | `features(record)` は、`lang` が無ければ英語の `rhythm.descriptors`、`ja` なら `darian_jp.frontend.features.record_descriptors` を使う。`text_key(record)` は、英語は `[^a-z0-9]` を削除、それ以外は `[\W_]` を削除して Unicode の単語文字を残す（`languages.py:1-42`） |
| `darian/dataset.py` | `descriptors(ids, stress)` → `features(d)`（`dataset.py:12, 111`） |
| `darian/prepare.py` | 分割の重複チェックのキーを `text_key(d)` に（`prepare.py:11, 25`） |
| `darian/train_aligner.py` | `coarse(ids, lang)`。英語以外は、まとめずに `id − 16`（`train_aligner.py:15-17, 79`） |
| `darian/align.py` | `coarse(..., d.get("lang","en"))`（`align.py:108`） |
| `darian/train_echo.py` | `prompts()` の記述子を `features(r)` に（`train_echo.py:10, 27`） |
| `darian/pack.py` | キャリブレーションの記述子を `features(d)` に（`pack.py:114, 145`） |

- [事実] `reader.py`、`vocoder.py` のモデル定義、`rhythm.py`、C++ と JS は、日本語化のコミットでは**変更されていない**。
- [事実] 作業ツリーでは、これとは別に、GPU 学習のための変更（`trainer.py`、`precision.py`、`monitor.py`、各 train_* の `fetch()` と `.to(device)`、`vocoder.render` の `@exact`）が入っている。日本語化とは独立した変更。

### 日本語側（`darian_jp/`）で置き換えたもの

- [事実] **フロントエンド**: 正規化（`frontend/normalize.py`）→ Open JTalk のフルコンテキストラベル（`frontend/g2p.py:74`）→ ESPnet 互換の韻律記号列（`frontend/g2p.py:28-63`）→ パーサ（`frontend/prosody.py:82`）→ `tokens`, `stress`, `[P,36]`（`frontend/prosody.py:203-285`）。
- [事実] **ID の配置**: 範囲の約束（0-16 / 17-42 / 43-75）を守る（`frontend/phonemes.py:20-97`）。
  - 破裂音 p b t d k g は 17-22（英語と同じ位置）。r は 41（英語の flap の位置）。
  - 拗音 ky gy ny hy ry by py my に専用の ID を割り当てる。
  - ty, dy, fy, vy, kw, gw は 2 つの音素に分ける。
  - y と w（55, 56）、N（53）、cl（54）は母音側の範囲に置く。
- [事実] **強勢の意味**: 1 = 高い拍、2 = 低い拍、0 = 非音素（`frontend/prosody.py:246`）。H/L は `[` `]` から東京方言の規則で決める（`frontend/prosody.py:171-192`）。
- [事実] **記述子**: 36 次元のまま中身を変えた。`phone`（0-9）、`accent`（10-15）、`mora`（16-21）、`full`（22-35）の 4 段階のアブレーションがあり、使わない群は 0 にする（`frontend/prosody.py:40-42, 278-283`）。
- [事実] **推論**: `darian_jp/inference/voice.py:77-125` は、`reader.inference` を `ending`、`phrases`、`expression` なしで呼ぶ。英語の規則（`timing`, `onset`, `emphasize`, `inflect`, `nasal`）と `say.py` の cadence は通らない。`variation` の既定は 0（takes を使わない）。

### 残っている英語依存（日本語では未対応、または注意が要る点）

- [事実] **`dynamics.articulation` の `id != 36`**（`dynamics.py:48`）: 英語の R を子音の重みから外す処理だが、日本語の 36 は `ry` なので、`ry` が子音扱いされない。日本語の設定で `--articulation` を使うときだけ影響する。
- [事実] **HEAD の C++ と JS の記述子は英語の 36 次元に固定されている**（`speech.h:267-296`、`engine.mjs:170-194`）。日本語の記述子は中身が違うので、モデルの形は同じでも、**上流の C++/JS でそのまま推論すると入力特徴が食い違う**。C++ で日本語を動かすには、`prosody.encode` の移植と、音素 ID の入口（付録 B）が要る。作業ツリーでは、別の担当がこの移植（`darian/japanese.h` が `prosody.encode` を移植し、`speech.h` の `DARIAN_JAPANESE` で英語の規則を外す）を進めている。未コミットなので、本書では検証していない。
- [事実] **C++ の強勢規則は常に有効**（`speech.h:342-347, 402-411`）。日本語ではすべての拍に stress 1 か 2 が付くので、C++ のままでは、高い拍を ×1.09、強勢 0 の扱いの違い、全拍へのアクセントの山の付与、といった英語向けの補正がかかる。無効にする必要がある。
- [事実] C++ の鼻音処理（`speech.h:499-500`）は 32..34 を対象にする。日本語では m, n, ny が該当し、撥音 N（53）は該当しない。
- [事実] C++ の語頭保持（`speech.h:372-379`）は 18 + 35/36 などを参照する。日本語では b + hy/ry などに誤って反応しうる。
- [事実] takes と breath は言語に依存しない作りになっている（`takes.py:7-60` は `t[-2]` とスタイルで群を作る。`breath.py:20` は ID 3, 5..10 の長いギャップを使う）。ただし、日本語の設定（`configs/ja/*.yaml`）では、まだ生成も同梱もしていない。

---

## (17) そのまま再利用しているもの

| 部品 | 再利用の形 | 根拠 |
|---|---|---|
| Reader（plain/fold、埋め込み 76×C、stress 3×C、info 36→C、style 11×C、profile 5→C） | コードも形も変えない | `reader.py:57-82` |
| Filters vocoder と信号処理 | 変えない | `vocoder.py:113-197` |
| 特徴抽出（24 kHz、mel 80、WORLD f0、harmonicity、energy） | 変えない | `features.py`、`darian/prepare.py` の `extract` |
| aligner（Recognizer、60 クラス、CTC） | ラベルの写し方だけ言語で分ける | `train_aligner.py:15-17` |
| align / boundaries（単調ピーク、sharpen） | 変えない | `align.py`, `boundaries.py` |
| train_reader / train_vocoder / critic / dynamics | 変えない（GPU 対応は別の変更） | — |
| train_echo（蒸留） | 記述子の取得だけ dispatch | `train_echo.py:27` |
| mix（r2 と r3 の補間） | 同じ係数を日本語のパイプラインで再実装 | `darian_jp/training/stages.py:9, 26-41` |
| pack / balance / `.bin` 形式 | 変えない（記述子の取得だけ dispatch） | `pack.py:114, 145` |
| STYLES / profiles の仕組み | 変えない（JSUT では neutral だけ） | `rhythm.py:4-16` |
| trainer（AdamW、warmup + cosine、EMA、`--steps` / `--until`、resume） | 変えない | HEAD `trainer.py` |

**使わないもの**: `english.py`、`letters.py`、`.lex`（発音モデル 31,580 重みは不要）、`rhythm.timing/onset/emphasize/inflect/nasal`、`say.py` の cadence と wh 疑問詞、C++ の `words.h` と speech.h の英語規則。

---

## 付録 A: C++ の推論パイプライン（非 device ビルドを基準にする）

定数: `T=640` トークン、`F=2400` フレーム、`W=F`（`speech.h:17`）。24 kHz、フレームの hop は 256（10.67 ms、93.75 fps）。device ビルドでは `F=frames`、`T=min(frames/4,176,window)`、`W=window`（`device.py:19, 74`）。

1. **テキストの正規化**（`words.h` の `Text::parse`, `words.h:145-185`）: (13) の表を参照。文末にマークが無ければ `.`(6) を加える。
2. **フレーズ分割**（`speech.h:553-576`）: 速度は 0.5〜2 だけ受け付ける。`Phrase::read` で 1 フレーズを切り出し、`plan` → `emit` と進む。フレーム数が F を超えたら、単語数を半分にしてやり直す（`speech.h:571-574`）。フレーズごとに seed を `seed + 17*part` にする。
3. **トークン化**（`speech.h:198-245`）: BOS は `t[0]=1`。単語ごとに、直前が音素なら境界 3 を入れる。発音は、全大文字の略語 → spell、"read"、同形異義語、弱形、辞書/G2P の順に決める。最後に（文の途中で切った場合は `,`(5) と）EOS 2 を加える。`add(q)` は `t=q%80, s=q/80`（`speech.h:203-209`）。
4. **Reader**（`Phrase::plan`, `speech.h:516-530`）:
   1. **context**（`speech.h:267-318`）: `z[n,C] = r_info(x) + r_phone[t] + 0.31·r_stress[s] + 0.21·r_style[style] + 0.47·r_profile(profile)` → `r_encode`（Mixer×N + Attention 4 heads、ALiBi 風の距離バイアス、slope `{.015,.06,.18,.45}`、`layers.cpp:148-176`）→ `LayerNorm(r_post)`。
   2. **timing**（`speech.h:326-383`）: `len = round(expm1(clamp(0.65·d0+2.1,0,5))/speed)`。音素は [2,60]、非音素は `d1>0` なら [1,90]、それ以外は 0。BOS 16、EOS 20。その後に英語の規則を適用する（(13) を参照）。
   3. **expand**（`speech.h:451-472`）: 位置の特徴 8 次元 `[u, u², 0.4·log1p(len), e^{-(j+.5)/2}, e^{-(len-j-.5)/2}, |u-.5|, sin πu, cos πu]` → `r_time` + `ctx[音素]` → `r_before`。
   4. **prosody**: `r_prosody` → `pros[f,5]`。
   5. **phrase**（`speech.h:385-449`）: f0 を半径 3 で平滑化する。文末の抑揚（`aim`、tanh で圧縮）、強勢母音のアクセントの波形、`expr` による強調、takes の輪郭を加える。
   6. **decode**（`speech.h:474-512`）: `x[f,26]` の f0 符号 → `r_f0code`、`r_pcond`、`r_after`、`r_out` → `x[f,85]`。文末が鼻音なら高域を削る（`speech.h:497-510`）。
5. **Vocoder の制御量**（`controls`, `speech.h:533-551`）: `v_pre` → `v_temporal` → LN + `v_expand`（`(2f,V)`）→ `v_fine` → LN。特徴の正規化を戻す（mel は `×2.3-6`、`log f0 = x/2.4+log150`、voicing/harm は `(x+1)/2`、energy は `×2-4`）。静かな無声区間を抑える（`speech.h:546-549` は `vocoder.py:104-110` と同じ処理）。
6. **信号処理**（`signal.cpp`）: 基数 2 の反復 FFT（`signal.cpp:65-76`）。64 → 257 は線形補間（`signal.cpp:42-46`）。80 mel → 257 ビンは Gauss 補間の行列 `level`（σ = 1.15 ビン、`signal.cpp:236-256`）。混合は `harmonic = σ(ratio + 5·voicing − 2.35 − 2k/256)`、`breath = exp(clamp(air,−3,3))/(1+e^{−0.25}·odds)`、`Y = H(k)·(tone·harmonic + noise·breath)`（`signal.cpp:304-316`）。OLA の係数は 2/3（`signal.cpp:323-324`）。
7. **出力**: ピーク正規化 `0.85/max(peak,0.1)`（`speech.h:668-670`）。フレーズの間で先頭 1280 サンプルが無音なら削る（`speech.h:654-658`）。条件を満たせば吸気音を入れる（`speech.h:660`）。WAV は 16 bit PCM、24 kHz、mono（`native.cc:22-41`）。
8. **device とストリーミング**（`stream.h`）: リングバッファは 512。128 サンプル単位で `sink` に出す。`W<F` のときは、reader と vocoder を窓 `W` ごとに、受容野ぶんの `margin` を付けて計算する（`speech.h:30-42`、`stream.h:51-61`）。窓あり/窓なしの出力がビット単位で一致することをテストで確かめている（`tests/test_binary.py:203-208`）。

## 付録 B: 音素 ID を直接受ける入口（C++ に追加する場合）

`Phrase` は、トークン列 `t[], s[], n` が埋まれば、`plan(speed)` 以降は言語に依存しない。そのため、`tokens()` を迂回するだけでよい。

1. `speech.h:245` の直後（`Phrase` の中）に追加する。

   ```cpp
   bool ids(const uint8_t* q,int len){        // q[i] = id + 80*stress（BOS/EOS は含めない）
       for(int i=0;i<len;i++) if(!add(q[i])) return false;
       return add(2);                          // EOS
   }
   ```

   `wh`, `brief`, `more`, `prev`, `seed` は呼び出し側で設定する（`brief` は境界 ID 3 の数 + 1 で代用できる）。
2. `speech.h:576` の後（`phrases` と並べて）に、ID 列を受ける版を追加する。

   ```cpp
   template<class Emit>
   bool phoneme_phrases(const uint8_t* q,int len,double speed,uint32_t seed,bool wh,Emit emit){
       if(!(speed>=.5&&speed<=2))return false;
       Phrase a; a.seed=seed; a.wh=wh;
       a.brief=...; a.more=false; a.prev=false;
       if(!a.ids(q,len)||a.n>174)return false;
       int f=a.plan(speed);
       return f&&emit(a,f,a.t[a.n-2]);
   }
   ```

   複数のフレーズに分けたいときは、呼び出し側で句読点 ID（6..8）で区切り、`phrases()` と同じように `prev=part>0`, `more`, `seed+17*part` を設定する。
3. 非 device: `render()`（`speech.h:646-672`）の emit ラムダを関数に切り出し、`render_phonemes(q,len,out,cap,speed,seed)` を追加する（`speech.h:580-673` の `#ifndef DARIAN_DEVICE` 側）。device: `stream()`（`stream.h:46-63`）のラムダに名前を付け、`stream_phonemes()` を追加する。
4. 公開する: `embed.cc` に `speak_ids(unsigned bytes, double speed, uint32_t seed)`（`input[]` を ID のバッファとして流用）、`native.cc:53-74` に `--ids "1 3 17 ..."` 形式のフラグ。web.py の JS 版にはすでに `Engine.render(t,s)` があるので、追加は要らない。
5. 制約:
   - トークン数 n ≤ T（非 device は 640、device は `min(frames/4,176,window)` = pico と clear で 128、nano で 96）。
   - フレーム数 ≤ F（非 device は 2400 = 25.6 秒、device は 512 か 384 フレーム）。
   - `phrases()` の「F を超えたら半分にする」に当たる自動分割は無いので、呼び出し側で分ける。
6. 日本語の場合はさらに、(16) で挙げた記述子の移植と、英語規則の無効化が要る。

## 付録 C: native のビルド、CLI、web

### ビルド（`native.py:198-264`）

```
python -m darian.native <pico|nano|clear|model.bin> [english.lex] <out> [--seed 376] [--credit TEXT] [--frames N] [--window N]
```

- 名前を指定すると、`VOICES` から model, lex, frames, window を補い、device ビルドになる。model ファイルを指定して `--frames` を付けなければ、非 device ビルドになる（F=2400、起動時の setup で展開）。
- 出力先がすでにあれば拒否する（`native.py:252-253`）。
- 一時ディレクトリに `voice.h` を書き、`$CXX`（既定は `c++`、wasm なら `zig c++`）で `-std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti $CXXFLAGS -I <tmp> native.cc -o out` を実行する。
- `.wasm` を出力する場合は `-target wasm32-wasi -msimd128 -mexec-model=reactor -nostdlib++ -Wl,-z,stack-size=196608(device)/524288 -Wl,--strip-all` を付け、`start line limit credit speak (audio)` を export する。ソースは `embed.cc`。
- SIMD の幅は `fast.h:3-9` の `tile` で、AVX-512 なら 16、AVX・aarch64・wasm simd なら 8、それ以外は 4。

### CLI（`native.cc:43-146`）

```
darian [-o file.wav | --raw | --bench] [--speed 0.5..2] [--seed N] [text]
```

| フラグ | 動作 |
|---|---|
| `--license` | `notice`（credit + CMUdict のライセンス）を表示して終わる（55 行目） |
| `-o FILE` | WAV に書く。`"wbx"` で開くので、既存のファイルは上書きしない（58, 106, 135 行目） |
| `--raw` | ヘッダなしの s16le を stdout に出す。stdin の各行を順に処理する（57, 143 行目） |
| `--bench` | 計測だけ（音声は出さない） |
| `--speed X` | 数字と `.` だけ。0.5〜2（59-64 行目） |
| `--seed N` | 10 桁以下の 10 進数、uint32（65-70 行目） |
| `-- TEXT` / `TEXT` | テキスト。無ければ stdin（1 行 8191 バイト以下） |

- `-o`、`--raw`、`--bench` は同時に使えない（75 行目）。WAV を TTY に出そうとすると usage を表示する（76 行目）。device ビルドでは、このうちどれかが必須（78 行目）。raw でも bench でもないときは、最初の 1 行だけ処理する（143 行目）。
- `--bench`（`native.cc:85-88, 124-132`）は、起動直後に `startup_ms` を出す（非 device では setup の重み展開を含む）。続いて TSV のヘッダ `audio_s render_ms realtime_x cpu_ms peak_KiB [first_audio_ms]` を出し、1 行ごとに 1 行を出力する。`first_audio_ms` は device ビルドだけで、最初に |x|>0.002 のサンプルが出るまでの時間。

### web.py（ブラウザのデモ）

- **emscripten は不要**。`compile_wasm()`（`web.py:16-21`）は `clang++ --target=wasm32 -O3 -flto -msimd128 -ffreestanding -nostdlib -Wl,--no-entry,--export-all,--strip-all,--allow-undefined` で、`signal.cpp` と `layers.cpp` だけをビルドする。`expf/sinf/cosf` は JS の `Math.*` を注入する（`engine.mjs:199-201`）。
- wasm が提供するのは `project, norm, mix, attend, bank, bank_size, fold, synth, projection_size`。メモリは 768 ページ（48 MiB）を bump allocator で使う（`engine.mjs:202-217`）。
- 前処理、reader の制御、韻律の規則、吸気音はすべて JS（`engine.mjs` / `language.mjs` / `worker.mjs`）。3 つの .mjs を連結して HTML に埋め込み、Blob URL の Web Worker として起動する（`web.py:164-167`、`studio.html:226`）。
- 生成: `python -m darian.web voice.bin english.lex out.html --source ... [--steps 8 --temperature 0.58 --seed 73]`（`web.py:189-213`）。
- 別の系統として、`python -m darian.native pico out.wasm` で C++ のパイプライン全体を wasm32-wasi にできる（zig が必須）。`speak()` は、非 device なら `audio()` のバッファに書き、device なら `env.emit(ptr,n)` のコールバックでストリーム出力する（`embed.cc:9-26`）。

---

## 検証に使ったコード

`.venv/bin/python` で次を実行し、本文の数値を確かめた。

- `darian.pack.unpack` で 3 声のヘッダ、重み数、`profiles` のキー（11 スタイル）を確認した。
- `Letters(c=32, depth=5)` の重み数（31,580）と、`english.lex` / `compact.lex` の語数を確認した。
- `melmap()` の形 `[80,513]`、`expand_bins()` の形 `[80,257]`、`extract()` の出力 `[94,85]`（24,064 サンプル）を確認した。
- Pico の `Voice.plan("The light is on.")` で、トークン、長さ、`[1,114,85]`、制御量 `[1,·,642]`、波形 29,184 サンプルを確認した。
- 日本語 Pico-JP の reader 44,103 = 英語 Pico の reader 45,009 − takes 416 − breath 490 であることを、算術で確認した。
