# Darian ネイティブ (C++) / ブラウザ (JS+WASM) 推論実装の調査

対象: `darian/` 以下の speech.h, stream.h, lexicon.h, words.h, fast.h, signal.cpp, layers.cpp, native.cc, embed.cc, native.py, engine.mjs, language.mjs, worker.mjs, web.py, studio.html, compare.html, pack.py, say.py（補足として device.py, english.py, lexicon.py, letters.py, spelling.py, reader.py, vocoder.py, rhythm.py, takes.py, normalize.py, tests/ も参照）。
ファイルは一切変更していない。行番号はすべて調査時点（commit 757bff9）のもの。

---

## 0. 全体像（要点）

- **C++ は実行時にファイルを読まない。** `python -m darian.native` (native.py) が `.bin` と `.lex` を Python (torch) で解釈し、定数・重み・辞書を **`voice.h` という生成ヘッダ** に書き出して `native.cc`（または wasm 用 `embed.cc`）と一緒にコンパイルする（native.py:198-239）。speech.h:9 の `#include "voice.h"` がそれ。
- **ブラウザ版は 2 種類ある。**
  1. web.py の studio: `signal.cpp`+`layers.cpp` だけを clang で wasm32 にした **数値カーネル**（project/norm/mix/attend/bank/fold/synth）＋ **JS 側に前処理・制御のすべて**（engine.mjs/language.mjs/worker.mjs）。emscripten は使わない。
  2. native.py の出力先を `*.wasm` にした場合: zig c++ で `embed.cc`（= speech.h の C++ パイプライン全部）を wasm32-wasi にしたもの。JS 側の前処理は使わない。
- **音素 ID を直接受ける入口は、JS には `Engine.render(t,s,options)` / `Engine.plan(t,s,…)` がある（engine.mjs:288, 608）。C++ には無い**（テキスト→`Phrase::read`→`Phrase::tokens` が唯一の入口）。追加位置は §5。
- 英語依存は「テキスト正規化・G2P・辞書」だけでなく、**reader の入力特徴（36 次元記述子）、継続長ルール、韻律ルール、鼻音処理に、音素 ID の数値範囲（`>=17` 音素, `>=43` 母音, `32..34` 鼻音 等）として焼き込まれている**。§4 に全列挙。

---

## 1. 声データ `.bin` の形式と、C++/JS での読み方

### 1.1 ファイル構造（writer: pack.py:155-188, reader: pack.py:191-210）

| オフセット | 内容 |
|---|---|
| `[0:32]` | `sha256(data[32:])`（pack.py:188, 検証 pack.py:192） |
| `[32:36]` | u32 LE: JSON ヘッダ長 `L`（pack.py:187） |
| `[36:36+L]` | JSON 配列 `[version=1, bits, params, vocoder_name, profiles]`（pack.py:186） |
| `[36+L:]` | 重み本体（テンソル表は**無い**。順序と形はモデル構造から復元） |

同梱 3 声の実ヘッダ（実測）:

| voice | size | bits | params | vocoder | 
|---|---|---|---|---|
| pico.bin | 49,922 B | **5** | `{"method":"fold","c":32,"takes":1,"breath":1}` | `nano` (V=16) |
| nano.bin | 98,761 B | **5** | `{"method":"fold","c":48,"takes":1,"breath":1}` | `micro` (V=32) |
| clear.bin | 503,368 B | **5** | `{"method":"plain","c":96,"layers":5,"before":3,"after":5,"depth":6,"bridge":0,"takes":1,"breath":1}` | `base` (V=64) |

`profiles` は 11 スタイル（rhythm.py:4-16 の STYLES）→ 5 次元ベクトル `[pitch, span, energy, rate, tone]`。

### 1.2 テンソルの並び

`bundle()` で `parts=[reader.state_dict, (takes), (breath), vocoder.state_dict]`（pack.py:175-183, `insert(-1)` なので takes→breath→vocoder の順）。各テンソルは state_dict 順に連結される。web.py `layout()`（web.py:24-31）が `[name or "", n]` のリストを作り、**n>0 = 量子化 (ndim==2)、n<0 = fp16 (それ以外)**。名前は `.weight` のときだけ付き、直後の bias は無名。

pico の実レイアウト（抜粋）: `r.phone 2432 (=76×32)`, `r.stress 96 (=3×32)`, `r.info 1152 (=36×32)+bias`, `r.style 352 (=11×32)`, `r.profile 160 (=5×32)+bias`, `r.encode.{0..6}`（Mixer: norm γβ, local conv(c,1,5)+bias=fp16, up(2c×c)+bias, down+bias; `encode.2` は Attn: qkv(3c×c)+bias, out(c×c)+bias）, `r.post`, `r.duration.0/2`, `r.time.0/2`, `r.before.*`, `r.prosody.0/1`, `r.pcond`, `r.f0code.0/2`, `r.after.*`, `r.out.0/1`, `r.takes 416 (=26×16)`, `r.breath 490 (=7×70)`, `v.pre 1360 (=16×85)`, `v.temporal.*`, `v.expand`, `v.fine.*`, `v.proj 10272 (=642×16)`。
`method:"fold"` の声は `encode/before/after` の後段ブロックが前段の up/down/qkv/out を共有し（reader.py:41-55）、該当テンソルが本体から消える。共有表は web.py:53-60 の `cfg["shared"]`（例 `r.encode.3→r.encode.0`）。

### 1.3 5-bit ブロック量子化（ndim==2 のテンソル）

writer: pack.py:23-37 (`grid`), 40-57 (`compensate`), 60-66 (`quantize`)。

- ブロック長 `BLOCK=64`（pack.py:12）。要素数 n を 64 の倍数にゼロ詰め。
- 各ブロックに **fp16 スケール 1 個**。スケールは符号付き: 正側の振幅が大きいときは符号を反転して非対称レンジ `[-2^(b-1), 2^(b-1)-1]`（5bit なら [-16,15]）の広い側を使う（pack.py:28-36）。スケールは最小二乗で 4 回反復（pack.py:31-33）。キャリブレーション共分散があれば GPTQ 風の誤差補償（pack.py:40-57）。
- バイト列 = `groups×fp16 scales` の後に `groups×64×bits/8` バイトのビット列。コード `code = q + 2^(b-1)`（unsigned）を **LSB first のリトルエンディアン連続ビットストリーム**で詰める（pack.py:64-66 `packbits(..., bitorder="little")`）。
- 復元 `w = (code - 2^(b-1)) × scale[k/64]`。
- ndim!=2（bias, LayerNorm, depthwise conv の (c,1,5), 1 次元）は **生の fp16 LE**（pack.py:78）。
- **Embedding も ndim==2 なので量子化対象**（r.phone, r.stress, r.style, r.takes, r.breath, g.emb）。

読み手は 3 実装で同一式:
- Python: pack.py:83-108 `decode`
- C++: speech.h:55-58 `half()`（fp16→float, 非正規化数対応）、speech.h:60-76 `unpack(p,w,n,b)`（n<0 なら fp16 を -n 個、n>0 なら量子化）。2 バイト読み `a[0]+a[1]*256 >> (k*b%8)`。
- JS: engine.mjs:2 `half`、engine.mjs:225-247 `Engine.weights()`。読み終わり位置が `data.length` と一致しなければ例外（engine.mjs:243）。

### 1.4 C++ への取り込み（native.py `emit`, native.py:86-195）

- `web.voice()`（web.py:34-72）で torch を使って `.bin` を検証・復元し、`cfg`（c, vc, cycle, profiles, styles, partial, peaks, bits, layout, shared）と本体バイトを得る。
- 制約チェック: `cycle`/`depth`(=flow 系)/`detail`/`contours` は拒否（native.py:90-91）、`16<=vc<=c<=256, c%4==0`（94-95）、G2P のアルファベットは `_^$'a..z` 固定（96-97）、`r.bridge/r.guide/r.tint/r.origin` は拒否（106-107）。つまり **C++ は plain/fold reader + 非 cycle ボコーダのみ対応**。
- 生成される主な定数（`voice.h`）:
  - `G,C,V,D`（G2P 幅, reader 幅, vocoder 幅, duration 中間幅=C/2）, `Seed`, `eb,wb`（G2P/voice の bit 数）（native.py:108-110）
  - 非 device ビルド: `float weights[offset]`, `int sizes[]`, `english_count`, `char packed[]`（G2P 重み + 声の重みの生バイトを `\ooo` 8 進エスケープ文字列で埋め込み）（native.py:114-117）。起動時に `setup()`（speech.h:79-87）が全テンソルを float に展開し、`bank()` で mel→線形フィルタバンクを作り、`fold()` で最小位相変換を v.proj に畳み込む。
  - device ビルド（`--frames` 指定時。**名前付き voice を指定すると `VOICES` の frames/window が自動で入るので、通常は device ビルドになる**: `__init__.py:4-8` pico=512/144, nano=384/384, clear=512/512, native.py:254-261）: device.py:12-102 がビルド時に float 配列 `static const float weights[]` を生成。ただし Mixer の `.up`/Attn の `.qkv` から始まる 4 エントリ（up W, up b, down W, down b / qkv W,b, out W,b）は**量子化のまま `packed[]` に残し、実行時にブロックごとに `unpack`**（speech.h:118-127）。フィルタバンクと Hilbert カーネル（`FilterBank basis`）もビルド時に計算済み（device.py:59-98）。`--compact`（device.py の CLI のみ）で fp16 重み + SparseBank。
  - 各テンソルへのポインタ `g_emb, g_proj, r_phone, r_stress, r_info, r_profile, r_style, r_post, r_duration, r_time, r_prosody, r_pcond, r_f0code, r_out, r_takes, r_breath, v_pre, v_proj`（native.py:123-150）。
  - ブロック表 `g_body, r_encode, r_before, r_after, v_temporal, v_fine` = `{norm オフセット, up/qkv オフセット, dilation(0=attention)}`（native.py:151-173）。dilation は g.body `[1,1,2]`(+1,1), r.before `[1,2,4,8,1]`, r.after `[1,2,4,2,1,4,1,1]`, v.temporal `[1,2,4,1]`。
  - `neutral[], excited[]`（プロファイル）, `expr[]={1.19,0.55,0.15,0.043}`（spread, contrast, accent, rise）, `partial[]`（13 個, logspace 1..26）, `peaks[]`（80 mel 帯の中心ビン）, `labels[]`（G2P 出力 126 ラベル）, `styles[]`（neutral, excited, curious, amused, relieved の index）（native.py:174-184）。
  - **英語ルール表** `initials, weak, helpers, objects`（空白区切り文字列）と `reduce, verbs, nouns`（`Rule{word, phones}`）（native.py:185-192, 元は english.py:7-50）。
  - 辞書（§2.3）と `notice`（CMUdict ライセンス）。

### 1.5 JS への取り込み

web.py `studio()`（web.py:118-186）: `voice(data)` の `meta`（cfg）と本体を zlib 圧縮・base64 で HTML に埋め込む。同じ長さの声が複数ある場合は XOR 差分を圧縮（web.py:104-115, 復元 worker.mjs:110-115）。worker が `Engine.weights(body,bits,layout)`（engine.mjs:225）で Float32 に展開。`v.proj` は `fn.fold` で最小位相を畳み込む（engine.mjs:244-245）。

### 1.6 extras: takes / breath

- **takes** `r.takes` = Embedding(26,16)（reader.py:292, 生成 takes.py:7-60）。16 個の潜在因子 → 26 次元: `[0:5]` プロファイル補正、`[5:12]` ピッチ輪郭 7 点、`[12:19]` エネルギー輪郭 7 点、`[19:26]` 音素長輪郭 7 点。xorshift ガウス 16 個 `clamp(±1.9)×0.62`（speech.h:297-303, engine.mjs:85-89, takes.py:63-84）。適用: プロファイル speech.h:311、長さ speech.h:366-371、ピッチ/エネルギー speech.h:440-448。
- **breath** `r.breath` = Embedding(7,70)（平均 + 6 主成分）。70 = エネルギー包絡 9 点 `[0:9]` + 3 段階×20 帯のスペクトル形 `[9:69]` + log 長さ `[69]`。文と文の間の無音 ≥10 フレームに吸気音を合成（speech.h:606-644, engine.mjs:15-57, breath.py:64-）。ボコーダを `air=true`（voicing=-9 で雑音のみ）で回す。

---

## 2. `.lex` 辞書形式と発音モデル

### 2.1 ファイル構造（writer: spelling.py:28-51, reader: spelling.py:14-25）

| オフセット | 内容 |
|---|---|
| `[0:4]` | `b"LEX1"` |
| `[4]` | u8 `c`（G2P 幅, 実測 32） |
| `[5]` | u8 `depth`（実測 5） |
| `[6]` | u8 `bits`（実測 5） |
| `[7:11]` | u32 LE `n` = G2P 重みのバイト数（実測 23,514） |
| `[11:11+n]` | G2P モデル `Letters` の重み（§1.3 と同じ量子化形式） |
| `[11+n:]` | zlib 圧縮された前方一致圧縮辞書 + ライセンス文 |

LEX1 で始まらないファイルは「辞書のみ（zlib 部分だけ）」として Python では読める（spelling.py:22-23）が、native/web は LEX1 必須（web.py:80-81）。

zlib 内部（lexicon.py:62-75 / 78-98）:
```
<III  entries, chars_bytes, sounds_bytes
2*entries bytes : (単語の共通接頭辞長, 残り長)
chars_bytes     : 単語の残り文字 (ASCII)
2*entries bytes : (音素列の共通接頭辞長, 残り長)
sounds_bytes    : 音素バイトの残り
残り             : ライセンス文 (CMUdict)
```
単語はソート済み、直前エントリとの差分。english.lex は 57,598 語、compact.lex は 10,093 語（G2P が正しく当てられない語と 1 文字語だけを残す: spelling.py:37-48）。G2P 重みは両者で同一サイズ。

### 2.2 音素バイト = `id + 80*stress`

- `stress ∈ {0,1,2}`（CMUdict の 0/1/2）。`id ∈ [17,75]`。encode 時に `q%80>=76 or q>=240` は不正（native.py:34）。
- CMU→ID 変換表 lexicon.py:7-44（§4.1 の表）。
- G2P の出力ラベル `CODES = [0, 17..75, 123..155, 203..235]`（letters.py:14）= 126 クラス。**ストレス付きは id 43..75（母音）のみ**。

### 2.3 発音モデル `Letters`（letters.py:25-42）

- 入力: `spell(w) = [1(^), ALPHABET.index(c)..., 2($)]`、`ALPHABET="_^$'abcdefghijklmnopqrstuvwxyz"`（30 記号, letters.py:13）。
- `Embedding(30,c)` → `Mixer(c, exp=2, k=5, dilation=[1,1,2,1,1])` ×5 → `LayerNorm` → `Linear(c, 2*126)` → `(len, 2*len, 126)`。**入力 1 文字あたり 2 出力スロット**、CTC 風の貪欲デコード（argmax、連続重複を潰し、ブランク 0 を落とす: letters.py:21-22）。
- C++: speech.h:160-194 `lookup()`。入力記号は `!i?1 : i==n-1?2 : w[i-1]=='\''?3 : w[i-1]-'a'+4`（speech.h:164）でハードコード。`blocks(z,n,G,g_body)`→`norm`→`project` を tile 単位で、argmax と CTC 折り畳み（speech.h:181-191）。出力が空なら `spell()`（1 文字ずつ読む）。
- JS: language.mjs:91-117 `English.lookup`（4096 語キャッシュ）。
- Python 版の英語前処理（english.py:65-111）は G2P の後にさらに接尾辞ルール・複合語分割があるが、LEX1 の場合 G2P がほぼ常に非空を返すので実質使われない。

### 2.4 C++ 内での辞書（native.py:24-76 → lexicon.h）

`.lex` の zlib 辞書を一旦展開し、**6 本の Huffman 符号**（単語接頭辞長 / 単語残り長 / 単語文字 / 音素接頭辞長 / 音素残り長 / 音素バイト）でビット列 `dict[]` に再符号化。32 エントリごとに `links[]`（ビットオフセット）を持ち、`lex()` は links の先頭語で二分探索 → ブロック内線形探索（lexicon.h:18-37）。`Lexicon::get` が Huffman 木 `branch[][2]` を辿る（lexicon.h:3-10）。JS は zlib を展開して `Map` に入れるだけ（language.mjs:64-78）。

---

## 3. C++ 推論パイプライン（非 device ビルド基準）

定数: `T=640` トークン, `F=2400` フレーム, `W=F`（speech.h:17）。サンプリング 24 kHz、フレーム hop 256（=10.67 ms, 93.75 fps）。device ビルドでは `F=frames, T=min(frames/4,176,window), W=window`（device.py:19, 74）。

### 3.1 テキスト正規化（words.h `Text::parse`, words.h:145-185）

1. UTF-8 処理: ASCII はそのまま、`U+00C0..U+00FF` は表で ASCII に畳む（words.h:153-155）、`‘’`(U+2018/2019)→`'`、`–—`(U+2013/2014)→`,`、`…`(U+2026)→`.`（words.h:156-161）、`−`(U+2212)→`-`（words.h:162）。`“”` は対応が無く捨てられる。他の非 ASCII は捨てる。容量 8192 バイト。
2. 走査: 英字 → `word()`、数字/`$`数字/`.`数字 → `numeric()`（+ 直後の `am/pm` → "ay m"/"p m"）、その他は `,.?!;:` をマーク（`mark = 5 + index`）、`& % +` を単語に、数字前の `-` を "minus"（words.h:165-182）。
3. 文末にマークが無ければ `.`(6) を追加（words.h:183）。
4. `word()`（words.h:118-143）: `X.Y.` 形式の略語は 1 文字ずつ（`a`→"ay"）、英字と `'` を小文字化して 128 字まで、全大文字なら `caps`、`dr. mr. mrs. ms. prof. sr. jr. st.` を展開。
5. `numeric()`（words.h:71-116）: 千区切りカンマ、`$` 金額（dollar(s)/cent(s)/and）、`h:mm`（o'clock / oh）、序数 st/nd/rd/th、先頭 0 や 16 桁以上は 1 桁ずつ、1100-1999 と 2010-2099 は年号読み（"nineteen oh five"）、小数は "point" + 1 桁ずつ。`cardinal()`（words.h:41-58）は trillion まで。

### 3.2 フレーズ分割と単語→音素（speech.h:198-265, 553-576）

- `phrases()`（speech.h:553-576）: 速度 0.5..2 のみ。`Phrase::read` で 1 フレーズ分を切り出し → `plan` → `emit`。フレームが F を超えたら単語数を半分にして再試行（speech.h:571-574）。フレーズごとに `seed + 17*part`。
- `read()`（speech.h:247-265）: 文末 `.?!`（mark 6..8）で切る。27 語超なら 24 語、または 9..26 語目の直近の句読点で切る。`n<=174` トークン制限。
- `tokens()`（speech.h:210-245）: BOS `t[0]=1`（speech.h:199）。単語ごとに、直前が音素なら単語境界 `3` を入れる（"in the" などは入れない）。発音決定順: 全大文字の略語→`spell`、"read"、heteronym（verbs/nouns）、弱形（weak/reduce、母音前の "the"/"to"）、辞書/G2P。最後に（文の途中で切った場合）`,`(5) と EOS `2`。
- `add(q)`（speech.h:203-209）: `t=q%80`, `s=q/80`。

### 3.3 Reader（音素→フレーム特徴）

`Phrase::plan`（speech.h:516-530）→ `context`, `timing`, `expand`, `phrase`, `decode`。

1. **context**（speech.h:267-318）: トークンごと 36 次元記述子 `x[n,36]`（§5.3）。`z[n,C] = r_info(x) + r_phone[t] + 0.31·r_stress[s] + 0.21·r_style[style] + 0.47·r_profile(profile)`。スタイル/プロファイルは文末記号・wh 疑問・短さ・前フレーズ有無から自動決定（speech.h:304-311 = JS の "auto" スタイル worker.mjs:45-55 と同じ）。→ `r_encode`（Mixer×N + Attention, 4 heads, ALiBi 風距離バイアス slope `{.015,.06,.18,.45}`: layers.cpp:148-176）→ `LayerNorm(r_post)` → `ctx[n,C]`。
2. **timing**（speech.h:326-383）: `r_duration` MLP `C→C/2→2`（SiLU）。`len = round(expm1(clamp(0.65·d0+2.1,0,5))/speed)`; 音素(id≥17) は [2,60]、非音素は `d1>0` のとき [1,90] それ以外 0。BOS=16, EOS=20 フレーム。その後、英語向けの文末伸長・強勢伸長・機能語短縮・takes・語頭保持（§4）。
3. **expand**（speech.h:451-472）: 各フレームの位置特徴 8 次元 `[u, u², 0.4·log1p(len), e^{-(j+.5)/2}, e^{-(len-j-.5)/2}, |u-.5|, sin πu, cos πu]`（u=(j+.5)/len）→ `r_time` MLP `8→C→C` + `ctx[音素]` → `r_before` Mixer（dilation 1,2,4,…）→ `z[f,C]`。
4. **prosody**: `r_prosody`（LN + Linear C→5）→ `pros[f,5]` = 正規化済み `[log f0, voicing, harmonicity1, harmonicity2, energy]`（features.py:95-110 の 81..85 列に対応）。
5. **phrase**（speech.h:385-449）: f0 を半径 3 で平滑、文末の抑揚（`aim`、tanh で圧縮）、強勢母音のアクセント波形 `bell(u)-0.72·bell(u-1.6)`、`expr` による強調、takes の輪郭。
6. **decode**（speech.h:474-512）: f0 符号 `x[f,26] = [cos(p0·partial_j), sin(p0·partial_j)]_{j<13}` → `r_f0code` MLP `26→C→C`、`r_pcond` Linear `5→C`、`z` と加算 → `r_after` Mixer → `r_out`（LN + Linear C→80）→ **フレーム特徴 `x[f,85]` = 80 log-mel（+0.54·energy）+ 5 韻律**。文末が鼻音のとき高域を削る処理（speech.h:497-510）。

### 3.4 Vocoder（フレーム特徴→制御量, speech.h:533-551）

`controls(f)`: `v_pre` Linear `85→V` → `v_temporal` Mixer（dilation 1,2,4,1）→ LN + `v_expand` Linear `V→2V`（= `(2f,V)`、hop 128 のサブフレームへ）→ `v_fine` Mixer → LN → `hidden[2f,V]`。特徴を逆正規化: mel `×2.3-6`、`log f0 = x/2.4+log150`、voicing/harm `(x+1)/2`、energy `×2-4`（speech.h:539-545 / features.py:103-110 の逆）。静かな無声区間の抑制（`quiet`, speech.h:546-549 = vocoder.py:103-109）。

### 3.5 信号処理（signal.cpp）

- **FFT**: `N=512`, `H=256`（signal.cpp:11）。基数 2 反復 FFT（`Spectrum::stages`, signal.cpp:65-76）、ビット反転表、実数 IFFT は 256 点複素で計算（signal.cpp:77-84）。
- **窓**: periodic Hann `0.5-0.5cos(πj/256)`（signal.cpp:59）。
- **サブフレーム**: 1 フレーム(256) に 2 サブフレーム、hop **128**、各サブフレームの窓原点 `u*128-192`（signal.cpp:290）。OLA 係数 `2/3`（signal.cpp:323-324。Python では `/(3n/(8hop))=1/1.5`）。
- **制御量**: 1 サブフレームごとに `v_proj` Linear `V→642` = 257 振幅補正 + 257 位相補正 + 64 harmonic logit + 64 noise(air) logit（signal.cpp:282, vocoder.py:124, 152）。64→257 は線形補間（signal.cpp:42-46）。
- **スペクトル包絡**: 80 mel → 257 線形ビンの Gaussian 補間行列 `level`（σ=1.15 bin, 正規化; signal.cpp:236-256）。**最小位相**: Python はケプストラム（irfft→lifter→rfft, vocoder.py:160-161）だが、C++ は等価な離散 Hilbert カーネル `kernel[j] = -cot(πj/512)/256 (j 奇数)` を線形写像として `phase` 行列と `v_proj` の位相行に畳み込み済み（signal.cpp:155-163, 230-234）。`clamp(-12,1)` で切れた分だけ実行時に位相補正（signal.cpp:176-197）。
- **音源**:
  - 調波: `excite()`（signal.cpp:87-118）。f0 = `exp(clamp(x80, 4, 6.25))` Hz（≈55–518 Hz）、フレーム中心間を線形補間、位相累積（非 device: double, device: uint32 固定小数）、帯域制限パルス = `sinc(0.936·dx)·(0.5+0.5cos(π dx/11))·sqrt(0.96/f)`、|dx|≥11 で 0。
  - 雑音: xorshift32 + Box-Muller ガウス（speech.h:581-590, stream.h:14-22）。
  - 調波と雑音を 1 回の複素 FFT（実部=carrier, 虚部=noise）で同時変換し分離（signal.cpp:292-316）。
  - 混合: `harmonic = σ(ratio + 5·voicing - 2.35 - 2k/256)`、`breath = exp(clamp(air,-3,3)) / (1 + e^{-0.25}·odds)`（= `σ(-r+0.25)·e^{air}`）、`Y = H(k)·(tone·harmonic + noise·breath)`（signal.cpp:304-316）。voicing はフレーム x[82]（harmonicity）を frac 0.25/0.75 で補間（signal.cpp:287-288）。
  - `cycle` モード（`pulses()`, signal.cpp:120-149）は ピッチ同期パルス生成だが native ビルドでは拒否される。
- **出力**: ピーク正規化 `0.85/max(peak,0.1)`（speech.h:668-670）。フレーズ間で先頭 1280 サンプルが無音なら削る（speech.h:654-658）、条件を満たせば吸気（speech.h:660）。WAV は 16bit PCM, 24 kHz mono（native.cc:22-41）。
- **device/ストリーミング**（stream.h）: リングバッファ 512、128 サンプル単位で `sink` に出す。`W<F` のときは reader/vocoder を窓 `W` で、`margin`（受容野）付きで計算（speech.h:30-42, stream.h:51-61）。テストで**窓あり/なしの出力がビット一致**することを確認済み（tests/test_binary.py:203-208）。

### 3.6 テンソル形（C=reader 幅, V=vocoder 幅, n=トークン数, f=フレーム数）

| 段 | 形 |
|---|---|
| tokens t,s | `[n]`（n≤T、≤174 推奨） |
| 記述子 | `[n,36]` |
| ctx | `[n,C]` |
| duration | `[n,2]` |
| time 特徴 | `[f,8]` → `[f,C]` |
| prosody | `[f,5]` |
| f0 code | `[f,26]` |
| 特徴 x | `[f,85]`（80 mel + 5） |
| vocoder hidden | `[f,V]` → `[2f,V]` |
| 制御 | `[2f,642]` |
| 音声 | `[256f]` |

C: pico 32 / nano 48 / clear 96。V: 16 / 32 / 64。G2P G=32。

---

## 4. 英語依存箇所の全列挙

### 4.1 音素 ID 表（lexicon.py:7-44 から復元。すべての範囲判定はこれを前提にしている）

| id | 意味 | id | 意味 |
|---|---|---|---|
| 0 | pad / CTC blank | 43 | AH0（シュワー） |
| 1 | BOS `^` | 44 | 語頭の AH0（不定冠詞 "a" 等） |
| 2 | EOS `$` | 45 | ER0 |
| 3 | 単語境界 | 46 | 未使用 |
| 4 | 未使用 | 47 IH, 48 IY0, 49 IY, 50 EH, 51 AE, 52 AH, 53 AA |
| 5..10 | `, . ? ! ; :` | 54 | AO（G の前） |
| 11..14 | 未使用 | 55 AO, 56 UH, 57 UW, 58 ER, 59 EY, 60 AY, 61 OY, 62 OW, 63 AW |
| 15,16 | 句境界として扱う予約（生成されない） | 64,65 | 未使用 |
| 17..40 | P B T D K G F V TH DH S Z SH ZH HH M N NG L R Y W CH JH | 66 AAR, 67 AOR, 68 (参照のみ), 69 IHR, 70 EHR, 71 UHR |
| 41 | 弾音化 T（flap） | 72,73 | 未使用 |
| 42 | 未使用 | 74 | 成節 L（AH0 L） |
| | | 75 | 未使用 |

暗黙の分類（コード中の数値判定）:
- `id < 17` 非音素（境界・句読点）、`id >= 17` 音素
- `id >= 43` 母音（ストレス可、アクセント対象）、`17..42` 子音
- 無声子音 `{17,19,21,23,25,27,29,31,39}` = P T K F TH S SH HH CH
- 共鳴音 `32..38` = M N NG L R Y W
- 鼻音 `32..34` = M N NG
- 埋め込み行数 `r.phone = Embedding(76, C)`（reader.py:61）、`r.stress = Embedding(3, C)`（reader.py:62）

### 4.2 C++ の英語依存箇所

**words.h（全体が英語テキスト正規化）**

| 行 | 内容 | 他言語で必要なこと |
|---|---|---|
| 16 | 句読点 `,.?!;:` → mark 5..10 | 全角句読点「、。？！」等の対応 |
| 17-18 | `digit`, `letter` = ASCII a-z のみ | 非ラテン文字は単語として認識されない |
| 19-22, 41-58 | 英語の数詞（zero..nineteen, twenty.., hundred/thousand/million/billion/trillion） | 言語別の数詞展開 |
| 60-69 | 序数（first, second, -th, -ieth） | 同上 |
| 71-116 | `$`金額（dollar/cent/and）、時刻（o'clock/oh）、年号読み 1100-1999/2010-2099、序数接尾辞 st/nd/rd/th、"point" | 同上（円、時、分 等） |
| 119-120 | 敬称略語 dr/mr/mrs/ms/prof/sr/jr/st | 削除または置換 |
| 121-127 | `U.S.A.` 形式の 1 文字読み、`a`→"ay" | 削除 |
| 131-136 | 小文字化、全大文字なら caps フラグ | 大文字の概念がない言語では無意味 |
| 152-162 | UTF-8: Latin-1 を ASCII に畳み、その他の非 ASCII を**捨てる** | かな漢字は全部消える。前段で別処理が必須 |
| 171-173 | 数字の後の am/pm → "ay m"/"p m" | 削除 |
| 175-179 | `&`→and, `%`→percent, `+`→plus, `-`→minus | 言語別の読み |
| 183 | 末尾に `.` を補う | 句読点 ID 表に依存 |

**speech.h**

| 行 | 内容 | 他言語で必要なこと |
|---|---|---|
| 8-9 | `Rule` と voice.h（英語ルール表 initials/weak/helpers/objects/reduce/verbs/nouns, native.py:185-192） | 表を空にするか言語別に生成 |
| 151-158 | `spell()`: 1 文字ずつ辞書引き、`'a'`→`"\213"`(=139=EY1) を固定 | 文字の読み方表 |
| 160-194 | `lookup()`: G2P 入力 `w[i-1]-'a'+4`（a-z と `'` のみ）、`labels` 126 クラス | 別アルファベット/別 G2P。音素数が 59 を超えるなら `%80` 符号化から変更 |
| 199 | `t[0]=1` BOS | ID 表依存 |
| 203-209 | `add`: `q%80`=id, `q/80`=stress、`phones += id>=17` | 符号化と「音素」判定の閾値 |
| 212 | wh 疑問詞 `where when how why what who which` | 疑問詞リスト（日本語なら「か」終わり等） |
| 213 | `brief = 語数<=5` | 単語の概念 |
| 216-217 | 句読点マーク（重複抑制） | — |
| 222 | "the" の前の前置詞（in of to on at for with from and）では単語境界 3 を入れない | 削除 |
| 223 | 単語間に境界 ID 3 を挿入 | 単語分割の無い言語ではアクセント句境界などに置換 |
| 227-230 | 全大文字 2-5 文字で母音 `aeiouy` を含まない／initials → 1 文字ずつ | 削除 |
| 231 | "read" の過去形判定（had/has/have/already/just）、音素 `\044\201\024` (R IY1 D) | 削除 |
| 232-234 | heteronym（helpers/objects で動詞と名詞を区別） | 削除 |
| 235-240 | 弱形: weak 語、`the`/`to` の母音前（`%80>=43`）で `DH IH`(26,47)/`T UH`(19,56)、reduce 表、`soft` = ストレス除去 | 削除 |
| 244 | 途中切りで `,`(5)、EOS 2 | ID 表依存 |
| 256 | 文で切る mark 6..8 (`.?!`) | ID 表依存 |
| 257-259 | 27 語/24 語/9..26 語で分割 | 単語数前提 |
| 264 | `n<=174` | — |
| 274 | 境界種別: `q<17` = 単語境界, `5..10,15,16` = 句境界, `s && q>=43` = 強勢母音 | ID 範囲依存 |
| 281-282 | 記述子ビット: `q>=17`, `q>=43`, 強勢母音, `q==3,5,7,8`, 次の句境界が `?`/`!`/`,`, 前の句境界が `,`, 無声子音集合 `(17..31 奇数)||39`, 共鳴音 `32..38` | **ID→音声クラスのハードコード**。別音素集合では対応表を差し替え、モデルも再学習 |
| 304-311 | 文末記号(t[n-2]==8 `!`/==7 `?`)・wh・brief・prev からスタイル/プロファイル決定 | 規則の調整 |
| 331-332 | 音素長: `id>=17` は [2,60]、その他はポーズ | 閾値 |
| 334-340 | 文末: 最終母音 (`>=43`) を ×1.09、最終音素を最低 8/4 | 母音判定 |
| 342-347 | 句読点 5..10 前の「最終」判定、境界 3 が 14 未満なら 0、**母音のストレス別伸縮** s==1:×1.09(文末 1.14) / s==2:×1 / s==0:×0.92 | ストレス概念（日本語ならモーラ等時性で不要/別規則） |
| 350-363 | 強勢を含まない単語（機能語）の短縮 ×0.86(母音)/×0.9132、句読点ポーズ ×0.78 | 削除または言語別 |
| 366 | takes 長さ輪郭を音素 (`>=17`) に | — |
| 372-379 | 語頭保持: `t[1]==18 (B)` + `t[2]∈{35 L,36 R}`、`t[1]∈{31 HH, 26 DH}`、`35..38 (L R Y W)`、`子音+母音+境界`、単独の `44`（"a"） | **英語音素 ID を直接参照**。削除 |
| 398 | 文末ピッチ目標: mark 6/7/8 と wh | 言語別イントネーション |
| 402, 407-408 | アクセント: 母音 (`>=43`) かつ stress、s==1 は 1.0、s==2 は 0.38 | 日本語なら高低アクセント核に置換 |
| 441 | takes ピッチ輪郭を音素 (`>=17`) に | — |
| 499-500 | 最終音素が `32..34`（M N NG）なら高域減衰 | 鼻音 ID の表 |
| 514 | `ends()`: t[n-2]∈6..8 | 句読点 ID 依存 |

**その他 C++**

| 場所 | 内容 |
|---|---|
| lexicon.h:18-37 | 辞書キーは `strcmp` の ASCII 順・128 字まで。UTF-8 キー自体は可能だが、words.h が非 ASCII を捨てるため届かない |
| native.cc:123 | エラー文 "Enter a shorter line of English text." |
| native.py:34 | 辞書の音素バイト `q%80>=76 or q>=240` を拒否 → **id≤75, stress≤2 が上限** |
| native.py:96-97 | G2P アルファベット `_^$'a-z` 以外を拒否 |
| native.py:181-182 | `styles[]` は neutral/excited/curious/amused/relieved が STYLES に必要 |
| letters.py:13-14 | G2P アルファベットとラベル CODES（ストレスは 43..75 のみ） |

### 4.3 JS の英語依存箇所

**language.mjs**

| 行 | 内容 |
|---|---|
| 1-3 | 句読点文字列、英語数詞 |
| 5-41 | `number`, `numeric`（$/時刻/小数/序数/0 始まり/年号） |
| 43-57 | `words()`: 記号置換、`.5`→`0.5`、minus、NFKD + **非 ASCII 削除**（47-48）、敬称、略語、am/pm、数値、トークン化 `[a-z]+('[a-z]+)*|[,.;:?!]`、文末 `.` |
| 64-78 | 辞書展開（形式は言語非依存） |
| 91-117 | G2P: `"^"+w+"$"` を alphabet で引く。無い文字は "Unsupported letter." |
| 119 | `letters`: `'a'`→139 |
| 121-136 | `say()`: 全大文字略語、"read"→[36,129,20]、verbs/nouns/helpers/objects、weak/reduce、`the`/`to` の母音前 `[26,47]`/`[19,56]`、`q%80` でストレス除去 |
| 138-152 | `tokens()`: BOS 1、句読点 `p+5`、"the" の前置詞結合、境界 3、`q%80`/`q/80`、EOS 2 |

**worker.mjs**

| 行 | 内容 |
|---|---|
| 20 | 途中切りに `,` を追加 |
| 25-34 | `.?!` で文分割、27/24/9..26 語ルール |
| 36 | トークン 174 制限 |
| 44 | wh 疑問詞正規表現 |
| 45-55 | auto スタイル（mark 7/8、wh、short≤5 語、profile 補正、ending 目標） |
| 56-64 | phrases: 句読点ごとのピッチ目標 `.:-.54 ?:.7(wh:-.51) !:-.25 else .23` |
| 65-75 | cadence: 文末目標と expression の profile 補正（短文 ≤6 語） |
| 85 | `finished = .?!` |

**engine.mjs**

| 行 | 内容 |
|---|---|
| 69-83 | `nasal()`: 最終音素 32..34 |
| 92, 100 | `shape()`: 音素 `>=17` |
| 116-140 | `timing()`: C++ speech.h:342-363 と同じ英語ストレス規則 |
| 152-153 | `emphasize()`: 母音 `>=43` かつ stress、s==1:1 / else .38 |
| 170-194 | `describe()`: 36 次元記述子（ID 範囲、無声子音リスト 186 行、共鳴音 32..38） |
| 305-309 | 音素長: `id>=17` |
| 310-319 | ending: `>=43`, `>=17` |
| 320-322 | phrases: `<17` のポーズ短縮 |
| 325-332 | 語頭保持（18+35/36, 31/26, 35..38, 44） |
| 366 | `ending()`: `>=43` |
| 385-386 | `inflect()`: `>=43`, 句読点 5..10 |
| 544 | contours: `>=17` |

**studio.html**: `lang="en"`（2）、placeholder "Type a sentence in English"（77）、CMUdict 表記（94-95）。compare.html は WAV を埋め込んだブラインド比較ページで推論はしない。

### 4.4 別音素集合の言語に必要なこと（まとめ）

1. **ID 空間**: 音素は `17..75`（59 個）、うち母音（ストレス/アクセント対象）は `43..75`（33 個）に割り当てれば、`>=17`/`>=43` の閾値と `id+80*stress` 符号化（3 段階）はそのまま使える。超える場合は `r.phone` の行数（76）、`%80`/`/80`、`native.py:34`、`letters.CODES` を全部変える。
2. **音声クラス表**（無声子音、共鳴音、鼻音、語頭保持対象）は C++ speech.h:282, 374-378, 500 と JS engine.mjs:186, 72, 326-331 と Python rhythm.py:50-51, 129-140, 148 にハードコード。新言語では「ID→クラス」表を voice.h に生成するのが最小変更。記述子ビット 11/12 はモデル入力なので**学習時と推論時で一致させる必要がある**（再学習前提）。
3. **ストレス規則**（speech.h:342-363, 402-411）は英語の強勢前提。日本語ならストレス 1/2 を「アクセント核/高」に流用するか、規則自体を無効化。
4. **句読点 ID 5..10** は 6 種類固定（`,.?!;:`）。日本語の「、。？！」は 5..8 に写像すれば済む。
5. **テキスト前処理**（words.h 全体、speech.h:210-245、G2P）は丸ごと外部化（例: pyopenjtalk で音素列を作る）し、§5 の音素 ID 入口から入れるのが現実的。

---

## 5. 音素 ID を直接受ける入口

### 5.1 現状

- **JS: ある。** `Engine.render(t, s, options)`（engine.mjs:608-614）と `Engine.plan(t, s, options)`（engine.mjs:288）は、BOS/EOS/境界/句読点を含む `t`（id 配列, ≤640）と `s`（stress 配列）を直接受ける。worker.mjs:76 から呼ばれている。ただし plan 内の英語規則（§4.3）は `expression`/`ending`/`phrases` を渡さなければ大半が無効（takes の shape と基本の長さ規則は残る）。
- **Python: ある。** `Reader.inference(tok, s, feat, style, turns, …)`（reader.py:164）に `descriptors(t, s)`（rhythm.py:19）を渡せばよい。say.py:88-97 が手本。
- **C++: 無い。** 唯一の入口は `phrases(text, …)`（speech.h:553）→ `Phrase::read`（speech.h:247）→ `Phrase::tokens`（speech.h:210）。外部 API は `render(text, …)`（speech.h:646）、`stream(text, sink, …)`（stream.h:46）、wasm の `speak(bytes, speed, seed)`（embed.cc:17）、CLI はテキスト引数/標準入力のみ。

### 5.2 `synthesize_phonemes` の最小追加位置

`Phrase` はトークン列 `t[], s[], n` さえ埋まれば `plan(speed)` 以降は言語非依存なので、`tokens()` をバイパスするだけでよい。

1. **speech.h:245 の直後（`Phrase` 内）** に:
   ```cpp
   bool ids(const uint8_t* q,int len){        // q[i] = id + 80*stress（BOS/EOS は含めない）
       for(int i=0;i<len;i++) if(!add(q[i])) return false;
       return add(2);                          // EOS
   }
   ```
   `wh`, `brief`, `more`, `prev`, `seed` は呼び出し側で設定（`brief` は境界 ID 3 の数+1 で代用可能）。
2. **speech.h:576 の後（`phrases` と並べて）** に、テキストの代わりに ID 列を受ける版:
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
   複数フレーズにしたい場合は呼び出し側で句読点 ID (6..8) で区切り、`prev=part>0`, `more`, `seed+17*part` を `phrases()` と同様に設定。
3. **非 device**: `render()`（speech.h:646-672）の emit ラムダを関数に切り出し、`render_phonemes(q,len,out,cap,speed,seed)` を追加（`#ifndef DARIAN_DEVICE` 側, speech.h:580-673 の中）。**device**: `stream()`（stream.h:46-63）のラムダを名前付きにして `stream_phonemes()` を追加。
4. 公開: `embed.cc` に `speak_ids(unsigned bytes, double speed, uint32_t seed)`（`input[]` を ID バッファとして流用）、`native.cc:53-74` に `--ids "1 3 17 ..."` 形式のフラグ。web.py の JS 版はすでに `Engine.render(t,s)` があるので不要。
5. 制約: n ≤ T（非 device 640、device は `min(frames/4,176,window)` = pico/clear 128, nano 96）、フレーム ≤ F（非 device 2400=25.6 s, device 512/384 フレーム）。`phrases()` の「F 超えなら半分に」相当の自動分割は無いので、呼び出し側で分割する。

### 5.3 reader が音素ごとに受け取る特徴

`z_i = r_info·desc_i + r_phone[t_i] + 0.31·r_stress[s_i] + 0.21·r_style[style] + 0.47·r_profile·profile`（speech.h:312-315, reader.py:93-96）

- `r_phone`: Embedding(76, C)（id 0..75、0 は padding_idx）
- `r_stress`: Embedding(3, C)
- `r_style`: Embedding(11, C)（全トークン共通）
- `r_profile`: Linear(5, C)（全トークン共通、`[pitch, span, energy, rate, tone]`）
- `desc_i`: 36 次元（speech.h:267-296 / engine.mjs:170-194 / rhythm.py:19-60、3 実装同一）

| dim | 意味 |
|---|---|
| 0 | 音素か（id≥17） |
| 1 | 母音か（id≥43） |
| 2 | 強勢母音（id≥43 かつ s>0） |
| 3 | 単語境界（id==3） |
| 4 | `,`（id==5） |
| 5 | `?`（id==7） |
| 6 | `!`（id==8） |
| 7 | 次の句境界が `?` |
| 8 | 次の句境界が `!` |
| 9 | 次の句境界が `,` |
| 10 | 前の句境界が `,` |
| 11 | 無声子音（17,19,21,23,25,27,29,31,39） |
| 12 | 共鳴音（32..38） |
| 13,14 | 単語内の相対位置（前から／後ろから）`(i-a)/(b-a+1)`, `(b-i)/(b-a+1)` |
| 15,16 | 句内の相対位置（同上、句境界 = 1,2,5..10,15,16） |
| 17 | 発話内の音素順位 `(rank+.5)/(音素数+1)` |
| 18 | `log1p(単語長)/3` |
| 19 | `log1p(句長)/4` |
| 20..35 | 8 種の距離 d（単語頭、単語末、句頭、句末、前の強勢母音、次の強勢母音、発話頭、発話末）それぞれ `exp(-0.45d)`, `exp(-0.08d)` |

「単語」は `id<17` で区切られる区間。つまり **3（単語境界）と句読点の置き方、強勢の付け方が記述子を通じてモデル入力に効く**。

---

## 6. native.py のビルド、`--bench`、native.cc の CLI

### 6.1 ビルド（native.py:198-239, 242-264）

```
python -m darian.native <pico|nano|clear|model.bin> [english.lex] <out> [--seed 376] [--credit TEXT] [--frames N] [--window N]
```
- 名前指定なら `VOICES`（__init__.py:4-8）から model/lex/frames/window を補う → device ビルド。model ファイル指定で `--frames` 無しなら非 device ビルド（F=2400, 起動時 setup で展開）。
- 出力が既存なら拒否（native.py:252-253）。
- 一時ディレクトリに `voice.h` を書き、`$CXX`（既定 `c++`、wasm なら `zig c++`）で:
  `-std=c++17 -O3 -ffast-math -fno-exceptions -fno-rtti $CXXFLAGS -I <tmp> native.cc -o out`
- `.wasm` 出力: `-target wasm32-wasi -msimd128 -mexec-model=reactor -nostdlib++ -Wl,-z,stack-size=196608(device)/524288 -Wl,--strip-all`、export `start line limit credit speak (audio)`、ソースは `embed.cc`。
- SIMD 幅は fast.h:3-9 で `tile` = 16 (AVX-512) / 8 (AVX, aarch64, wasm simd) / 4。README は `CXXFLAGS="-march=x86-64-v4 -mprefer-vector-width=512"` の例を挙げる。
- 重みの埋め込み: §1.4 参照（8 進文字列リテラル `packed[]` + 生成時 float 配列）。

### 6.2 native.cc の CLI（native.cc:43-146）

```
darian [-o file.wav | --raw | --bench] [--speed 0.5..2] [--seed N] [text]
```
| フラグ | 動作 |
|---|---|
| `--license` | `notice`（credit + CMUdict ライセンス）を表示して終了（55） |
| `-o FILE` | WAV に書く。`"wbx"`（既存ファイルは上書きしない）（58, 106, 135） |
| `--raw` | ヘッダ無し s16le を stdout。stdin の各行を順に処理（57, 143） |
| `--bench` | 計測のみ（音声は出さない） |
| `--speed X` | 数字と `.` のみ、0.5..2（59-64） |
| `--seed N` | 10 桁以下の 10 進、uint32（65-70） |
| `-- TEXT` / `TEXT` | テキスト。無ければ stdin（1 行 ≤8191 バイト） |

`-o/--raw/--bench` は排他（75）。WAV を TTY に出そうとすると usage（76）。device ビルドでは `-o`/`--raw`/`--bench` のどれかが必須（78）。非 raw/非 bench では最初の 1 行だけ処理（143）。

### 6.3 `--bench`（native.cc:85-88, 124-132）

起動直後に `startup_ms`（非 device では `setup()` の重み展開を含む）を出し、続いて TSV ヘッダ `audio_s render_ms realtime_x cpu_ms peak_KiB [first_audio_ms]`。stdin の各行（または TEXT 1 つ）を合成し、1 行ずつ: 音声秒、壁時計 ms、実時間倍率、`clock()` による CPU ms、`ru_maxrss`（KiB）、device ビルドでは最初に |x|>0.002 のサンプルが出るまでの ms。README の例: `{ head -n 1 sentences.txt && cat sentences.txt; } | ./pico-v4 --bench`（先頭行でウォームアップ）。

---

## 7. web.py のブラウザデモ

- **emscripten 不要。** `compile_wasm()`（web.py:16-21）は `clang++ -std=c++17 --target=wasm32 -ffast-math -O3 -flto -msimd128 -ffreestanding -fno-exceptions -fno-rtti -nostdlib -Wl,--no-entry,--export-all,--strip-all,--allow-undefined` で `darian/*.cpp`（signal.cpp, layers.cpp）だけをビルド。`expf/sinf/cosf` は未解決のまま JS から `Math.exp/sin/cos` を注入（engine.mjs:199-201）。テストは clang++ + wasm-ld + node を要求（tests/test_web.py:22）。
- wasm が提供するのは `project, norm, mix, attend, bank, bank_size, fold, synth, projection_size` と `memory/__heap_base`。メモリは `grow(768)` ページ（48 MiB）を bump allocator で使う（engine.mjs:202-217）。
- 前処理・reader 制御・韻律規則・吸気はすべて JS（engine.mjs / language.mjs / worker.mjs）。web.py:164-167 で 3 つの .mjs を `export ` を除いて連結し、studio.html の `{{CODE}}` に埋め込み、Blob URL の Web Worker として起動（studio.html:226）。
- バンドル `{{BUNDLE}}`: wasm（zlib+base64）、`.lex` 生バイト（base64）、`language` メタ（G2P layout、labels、英語ルール表）、声ごとの `meta`+本体（zlib+base64、同サイズ声は XOR 差分）。展開はブラウザの `DecompressionStream("deflate")`（language.mjs:59-62）。
- 生成: `python -m darian.web voice.bin english.lex out.html --source ... [--steps 8 --temperature 0.58 --seed 73]`（web.py:189-213）。
- 別系統: `python -m darian.native pico out.wasm` で C++ パイプライン全体の wasm32-wasi（zig 必須）。`speak()` が非 device なら `audio()` バッファに、device なら `env.emit(ptr,n)` コールバックでストリーム出力（embed.cc:9-26, tests/test_binary.py:84-122）。

---

## 8. Python と C++（および JS）の出力が一致しない要因

### 8.1 乱数（最大の差）

| 用途 | Python (say.py / reader) | C++ | JS |
|---|---|---|---|
| ボコーダ雑音 | `torch.randn(generator=manual_seed(seed))`（say.py:137-138） | xorshift32 `seed^0x39a79` + Box-Muller（speech.h:584-590, 651; device: stream.h:18-21） | xorshift32 `seed^0x39a79` + Box-Muller（engine.mjs:610-612） |
| 調波初期位相 | `torch.rand(1)`（say.py:139） | 固定 `0.31`（speech.h:591, stream.h:9） | 固定 `0.31`（engine.mjs:613） |
| takes / breath | xorshift ガウス（takes.py:63-77）= C++/JS と同じ系列 | 同 | 同 |

→ **C++ と JS は同じ雑音系列**（float/double の差のみ）。**Python の say.py は torch RNG なので波形は一致しない**（統計的に同等なだけ）。テストもボコーダは同じ noise/phase を与えて相対誤差 <1e-3 を確認している（tests/test_native.py:59-109）。

### 8.2 既定の制御パラメータの差

- C++ は常に `expr={1.19,.55,.15,.043}`（emphasize）、文末 `ending`、auto スタイル/プロファイル、takes（variation 0.62）、鼻音処理、吸気 0.011 を適用（speech.h:304-311, 398, 497-510; native.py:87）。
- Python `Voice.__call__` の既定は expression/cadence/ending 無し、`breath=0.018`、文分割無し（say.py:100-133）。JS は `meta.sampling` 次第（web.py:137-148、既定は steps/temperature のみ。`auto` スタイルのときだけ C++ と同じ規則）。
- C++ のフレーズ分割（27 語/24 語）は JS worker と同じだが Python には無い。
- C++ の前処理（words.h の手書きパーサ）と Python/JS の正規表現（normalize.py:70-123, language.mjs:43-57）は概ね同じ結果になるよう作られている（tests/test_binary.py:58-61 で数値読みの一致を確認）が、Unicode 処理は異なる（C++ は Latin-1 の表のみ、Python/JS は NFKD）。
- Python の `English.lookup` は G2P 失敗時に接尾辞ルール・複合語分割（english.py:72-111）を持つが C++/JS は直接 1 文字読みに落ちる。

### 8.3 丸め・数値精度

- 長さの丸め: Python `Reader.lengths` は `torch.round`（偶数丸め, reader.py:154-158）、C++ は `int(x+.5)`（speech.h:13）、JS は `Math.round`。.5 ちょうどの時だけ差が出る。
- `-ffast-math`（再結合、FMA）と tile 単位の SIMD 内積（layers.cpp:43-112）。
- 近似関数（fast.h, signal.cpp）:
  - `exponential()`（fast.h:19-28）: 範囲 ±48 にクリップ、6 次多項式 + 2^q。使用箇所: Mixer の SiLU（layers.cpp:138）、包絡 `exp`（signal.cpp:187）、harmonic/breath の odds（signal.cpp:305-307）。
  - `polar()`（signal.cpp:23-32）: sin/cos の多項式近似（雑音の Box-Muller、応答の複素化）。
  - それ以外は libm の `expf/sinf/cosf/logf`（wasm studio では JS の double Math.* を float に）。
- 最小位相の計算法: Python はケプストラム（irfft/rfft）、C++ は等価な線形 Hilbert カーネル（signal.cpp:155-197, 251-255）。数学的に同じだが丸め誤差は異なる。
- 調波位相の累積: 非 device は double、device は uint32 固定小数（signal.cpp:99-111）。Python は double cumsum（vocoder.py:35）。
- Attention: Python は padding を -1e4 でマスク（reader.py:35）、C++/JS は padding 無し（バッチ 1 なので実害無し）。
- 量子化重みの復元は 3 実装同一式なので差は出ない。
- 実測の一致度（tests）: layers 1e-5（test_native.py:55）、JS plan vs Python reader 1e-4、JS 波形 vs Python 相対 0.4%（test_web.py:90-93）、C++ device 窓あり/なしはビット一致（test_binary.py:206）、wasm 非 device vs device ストリームは相関 >0.999（test_binary.py:121-122）、compact(fp16) は相関 >0.95（test_binary.py:214）。
