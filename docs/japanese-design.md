# Darian-Voice-jp 日本語対応の設計

この文書は、英語の約 100 KB の TTS「Darian」に日本語を足すときの設計と、その理由をまとめたものです。
上流（英語版）の構造は [upstream-analysis.md](upstream-analysis.md)、全体の図は [architecture.md](architecture.md)、
ライセンスは [licenses.md](licenses.md) を見てください。

## 凡例

- **[検証]**：コードを読んで、または `.venv/bin/python` で実行して確かめた事実。根拠を `file:line` で示す。
  行番号は 2026-12-16 時点（コミット `80d4b0a`、作業ツリーを含む）のもの。
- **[推測]**：設計上の判断、または測っていない見込み。理由を添える。
- **[差分]**：設計の説明（リードの方針メモ）と実装が食い違う点。実装を正として書く。

確かめた環境：`pyopenjtalk-plus 0.4.1.post10`（本家 `pyopenjtalk` は未インストール。import 名は同じ `pyopenjtalk`）、
`onnxruntime` は未インストール（そのため pyopenjtalk-plus の「何（なに/なん）」の予測は無効になる、と import 時に警告が出る）、
torch 2.15.0、numpy 2.5.5、macOS arm64。`tests/unit/test_ja_frontend.py` の 10 件はすべて通った。

---

## 1. 全体の方針

```mermaid
flowchart LR
    T[日本語テキスト<br/>漢字かな混じり / かな] --> N[normalize.clean<br/>NFKC・数字・単位・記号除去]
    N --> S[normalize.sentences<br/>文に分割]
    S --> O[Open JTalk<br/>pyopenjtalk-plus<br/>フルコンテキストラベル]
    O --> L[g2p.labels_to_symbols<br/>prosody 記号列]
    P[音素記号列の直接入力<br/>辞書不要] --> PR
    L --> PR[prosody.parse / encode]
    PR --> TOK[tokens ID 0-75]
    PR --> ST[stress 0/1/2<br/>= 高低]
    PR --> F[36 次元特徴]
    TOK & ST & F --> R[Darian reader<br/>英語版と同じ形]
    R --> V[Darian vocoder<br/>変更なし]
    V --> W[24 kHz 波形]
```

- **フロントエンドと音響モデルを分ける。** 言語に依存する処理は `darian_jp/frontend/` に閉じ込め、
  音響モデル（reader・vocoder）は英語版と同じ形のまま使う。reader に渡すのは英語と同じ 3 つ
  （トークン ID 列、stress 列、トークンごとの 36 次元特徴）。
- **中間表現は prosody 記号列**（例：`^ k o [ N n i ch i w a $`）。ESPnet の `pyopenjtalk_g2p_prosody` と同じ記号体系で、
  人が読めて、手で直せて、辞書なしで解析できる。
- **テキスト入力・かな入力・音素記号列入力は同じ道を通る。** テキストとかなは `g2p()` で記号列になり、
  記号列入力はそこから合流する。学習データも記号列をレコードに保存し、特徴は記号列から毎回計算し直す。
  そのため学習と推論で特徴がずれない。
  - [検証] かな入力専用の関数 `kana_to_symbols` は、中身が `g2p(text)` を呼ぶだけ（`darian_jp/frontend/g2p.py:101-107`）。
    かなも Open JTalk に通るので、アクセントは Open JTalk がその読みに付ける既定のものになる。
  - [検証] 記号列入力は `JapaneseVoice.symbols()` で G2P を飛ばす（`darian_jp/inference/voice.py:71-74`）。
    CLI は `python -m darian_jp.infer --phonemes "..."`（`darian_jp/infer.py:21`）と `python -m darian_jp.g2p --phonemes "..."`（`darian_jp/g2p.py:18`）。
  - [検証] 学習レコードの特徴は `record["symbols"]` から `encode()` し直し、保存済みの tokens・stress と一致しなければ例外にする（`darian_jp/frontend/features.py:13-17`）。
- **記号列入力は辞書が要らない。** `prosody.encode()` が使うのは numpy だけ（`darian_jp/frontend/prosody.py:18-38`）。
  103 MB の辞書を載せられない ESP32 や WASM でも、ホストか事前処理で作った記号列を渡せば読める、というのが狙い。
  - [差分] ただし、C++ / JS の推論エンジンには日本語の特徴計算がまだ無い。英語の 36 次元特徴は
    `darian/speech.h:280` 付近と `darian/engine.mjs:185` 付近でエンジン自身が計算しており、日本語の声を
    ネイティブで動かすには `prosody.encode()` を C++ / JS に移植する必要がある（未実装）。「C++ 互換」はモデルの形の話で、
    そのまま C++ エンジンで日本語が鳴るという意味ではない。

---

## 2. テキスト正規化（`darian_jp/frontend/normalize.py`）

Open JTalk は漢字・かな・数字・日付・多くの記号を自分で読む。正規化は、Open JTalk が苦手なものと、
発音できない文字の除去だけを受け持つ（`darian_jp/frontend/normalize.py:1-8`）。

### 2.1 処理の順序 [検証]

| 順 | 処理 | 根拠 |
|---|---|---|
| 1 | Unicode NFKC（全角英数→半角、`①`→`1`、`？`→`?`、`！`→`!`、`．`→`.`、`℃`→`°C` など） | `normalize.py:58` |
| 2 | 全角スペースを半角に（NFKC 後なので実質は不要な保険） | `normalize.py:59` |
| 3 | 通貨：`¥1,500`・`￥1500` → `1500円`、`$3.50` → `3.50ドル` | `normalize.py:44-45, 60-61` |
| 4 | 桁区切りのカンマを除去（`1,234,567` → `1234567`。後ろがちょうど 3 桁のときだけ） | `normalize.py:42, 62` |
| 5 | 時刻：`12:05` → `12時5分` | `normalize.py:46, 63` |
| 6 | 単位：数字の直後の `km/h km cm mm kg mg ml mL GB MB KB kB TB GHz MHz kHz Hz % ℃ °C m g L` を読みに置換（長い順に照合、後ろが英字なら置換しない） | `normalize.py:14-41, 64` |
| 7 | 小数点：`3.14` → `3点14`、小数部の `0` は `ゼロ` | `normalize.py:43, 51-53, 65` |
| 8 | 文字の選別：文字種 L*・N*・Zs、句読点・括弧類（`_PUNCT`）、`+=&#@*/<>` だけを残し、ほかは除去して `removed` に記録 | `normalize.py:47-48, 66-72` |
| 9 | 連続空白を 1 つにまとめ、前後を削る | `normalize.py:73` |
| 10 | 文分割：`。．.！!？?` で切る。終わりの記号は `$`（平叙）・`?`・`!` に写す。空の文は捨て、空の文に付いた `?` / `!` は直前の文の終わりを上書きする | `normalize.py:13, 77-98` |

- `g2p()` は文ごとに `。` / `？` / `！` を付け直して Open JTalk に渡し（`g2p.py:84-86`）、文の間に内部の文末記号
  `.` / `?` / `!` を挟んで 1 本の記号列にする（`g2p.py:91-92`）。除去した文字は `info["removed"]` で返り
  （`g2p.py:98`）、`python -m darian_jp.g2p --text` は `removed:` として表示する（`darian_jp/g2p.py:33-34`）。
  学習データの準備では、文ごとの `removed` を `g2p.json` キャッシュに残す（`darian_jp/data/prepare.py:169`）。
- 発音できる音素が 1 つも無い入力（`😀` だけ、`、、、` だけ）は `ValueError("No pronounceable Japanese text")` になる（`g2p.py:95-96`）。
  データ準備ではその文を失敗として記録し、飛ばす（`prepare.py:167-172`）。

### 2.2 挙動の表（実測）[検証]

`.venv/bin/python` で `clean()`・`sentences()`・`g2p()` を実行した結果。

| 入力 | 正規化後 | 除去された文字 | 記号列（`g2p`） | 評価 |
|---|---|---|---|---|
| `ＡＢＣ１２３` | `ABC123` | なし | `^ e [ i b i i sh i ] i hy a k u # …` | 英字は Open JTalk がアルファベット読み |
| `1,234,567円` | `1234567円` | なし | `^ hy a [ k u # n i ] j u u # s a [ N m a ] N …` | 正しい |
| `3.14` | `3点14` | なし | `^ s a [ N t e ] N # i [ ch i y o ] N $` | 正しい（「さんてん いちよん」） |
| `12:05に集合` | `12時5分に集合` | なし | `^ j u [ u n i ] j i # g o ] f u N n i …` | 正しい |
| `12:00` | `12時0分` | なし | `… z e [ r o ] f u N $` | **不自然**（「零分」と読む。`12時` が望ましい） |
| `3:30:15` | `3時30分:15` | なし | `… _ j u ] u g o $` | 秒を扱わない |
| `¥1,500` | `1500円` | なし | `^ s e ] N # g o [ hy a k u e N $` | 正しい |
| `$3.50` | `3点5ゼロドル` | なし | `… g o [ z e r o ] d o r u $` | 読めるが「さんドルごじゅっセント」ではない |
| `100km/h` | `100キロメートル毎時` | なし | `… m a ] i j i $` | 正しい |
| `25%` / `30℃` / `2GB` / `5kg` | `25パーセント` / `30度` / `2ギガバイト` / `5キログラム` | なし | — | 正しい |
| `10m²` | `10メートル2` | なし | `… # n i $` | **誤り**（NFKC で `²`→`2`。「平方メートル」にならない） |
| `5m先` | `5メートル先` | なし | — | 正しい（後ろが英字でなければ単位とみなす） |
| `½` | `12` | `⁄` | `^ j u [ u n i $` | **誤り**（NFKC で `1⁄2`、分数スラッシュが除去されて「じゅうに」） |
| `Ⅲ世` | `III世` | なし | `^ a [ i a i a i # y o $` | **誤り**（ローマ数字をアルファベットとして読む） |
| `①番` | `1番` | なし | — | 正しい |
| `2024/12/16` | そのまま | なし | `… _ j u [ u n i _ j u [ u r o k u $` | 日付としては読まない（数字をポーズで区切る） |
| `今日は😀晴れ` | `今日は晴れ` | `😀` | `^ ky o ] o w a # h a [ r e $` | 絵文字を除去して報告 |
| `😀` | （空） | `😀` | 例外 | 発音できる文字が無い |
| `A→B` / `※注意` / `歌♪` / `〒100` | `AB` / `注意` / `歌` / `100` | `→` / `※` / `♪` / `〒` | — | 記号（Sm・So など）は除去して報告 |
| `abc​def` | `abcdef` | ゼロ幅スペース | — | 制御・書式文字を除去 |
| `tab\there` / `line\nbreak` | `tabhere` / `linebreak` | `\t` / `\n` | — | **注意**：タブと改行は空白にならず除去されるので、前後がつながる |
| `café` | `café` | なし | `^ sh i [ i e e e f u $` | 英単語は綴りを読む |
| `Hello, world.` | そのまま | なし | `^ h a ] r o o _ w a ] a r u d o $` | 既知の英単語はカタカナ読み |
| `えっ？！` | `えっ?!` | なし | `^ e ] cl !` | `?!` は後の記号が勝ち `!` になる。`!?` なら `?` |
| `本当…` | `本当...` | なし | `^ h o [ N t o o $` | 三点リーダは NFKC で `...`、空の文は捨てる |
| `v1.2.3` | `v1点2.3` | なし | `… n i . s a [ N $` | **誤り**：小数の置換後に残った `.` で文が切れる |
| `e.g.テスト` | そのまま | なし | `^ i ] i . j i ] i . t e ] s U t o $` | **誤り**：半角ピリオドで文が切れる |
| `、、、` | そのまま | なし | 例外 | 句読点だけ |

- [差分] 方針メモは「文分割は `。！？`」としているが、実装は半角の `.` と全角の `．` でも切る（`normalize.py:13`）。
  NFKC の後なので、全角の `！？．` は半角になってから判定される。そのため、略語・版番号・URL の `.` でも文が切れる。
- [差分] 方針メモの「日付」は、正規化では扱っていない。`2024/12/16` は Open JTalk にそのまま渡る。
- [推測] 文分割で文末の種類を Open JTalk に伝え直しているので、`？` が付いた文は疑問の抑揚になる。
  一方、`？` の無い「〜ですか」は Open JTalk の疑問フラグも 0 のままで、`$` で終わる（実測：`今日は晴れですか` → `… k a $`）。

---

## 3. G2P：Open JTalk のラベルから prosody 記号列へ

### 3.1 フルコンテキストラベル（調査メモから転記）

```
p1^p2-p3+p4=p5/A:a1+a2+a3/B:…/C:…/D:…/E:e1_e2!e3_e4-e5/F:f1_f2#f3_f4@f5_f6|f7_f8/G:…/H:…/I:…/J:…/K:…
```

- `p3` は現在の音素。`sil`（文頭・文末）、`pau`（ポーズ）、無声化母音は大文字の `A I U E O`。
- A 欄（`jpcommon_label.c` で確認。<https://github.com/r9y9/open_jtalk/blob/master/src/jpcommon/jpcommon_label.c>）
  - `a2` = アクセント句の先頭から数えたモーラ位置（1 始まり）
  - `a3` = 末尾から数えたモーラ位置 = `F1 - a2 + 1`
  - `a1` = `a2 - 核位置`。核のモーラで 0、核より前は負、後は正。**平板型（型 0）では核位置を F1 として計算する**ので、句の最後のモーラで 0 になる。
  - 値はクリップされる（a1 は ±49、a2 と a3 は 1〜49）。`sil` と `pau` では `xx` になる。
- F 欄（現在のアクセント句）：`f1` = モーラ数、`f2` = アクセント型（核位置）、`f3` = 疑問フラグ（疑問なら 1）、`f5/f6` = 呼気段落の中での句の位置。
  - **型 0 は `f2 = f1` として出力される。平板型と尾高型はラベルの上では区別できない**（区別は次の句の高さに現れる）。
- E 欄：直前のアクセント句の `e1 e2 e3`。**文末の `sil` では最後のアクセント句を指す**ので、`e3` で文全体が疑問文かを判定できる。

### 3.2 ESPnet `pyopenjtalk_g2p_prosody` のアルゴリズム（調査メモから転記）

出典：<https://github.com/espnet/espnet/blob/master/espnet2/text/phoneme_tokenizer.py>（133〜214 行）。
元の論文：Kurihara et al., IEICE 2021, doi:10.1587/transinf.2020EDP7104。

```python
def _num(regex, s):            # 一致しなければ -50 を返す
    m = re.search(regex, s); return -50 if m is None else int(m.group(1))

labels = pyopenjtalk.extract_fullcontext(text); N = len(labels); phones = []
for n in range(N):
    lab = labels[n]
    p3 = re.search(r"\-(.*?)\+", lab).group(1)
    if drop_unvoiced_vowels and p3 in "AEIOU": p3 = p3.lower()   # 無声化母音を通常の母音として扱う
    if p3 == "sil":                       # n == 0 か n == N-1 に限られる
        if n == 0: phones.append("^")
        elif n == N - 1:
            e3 = _num(r"!(\d+)_", lab)    # 最後のアクセント句の疑問フラグ
            if e3 == 0: phones.append("$")
            elif e3 == 1: phones.append("?")   # どちらでもなければ何も足さない
        continue
    elif p3 == "pau": phones.append("_"); continue
    else: phones.append(p3)
    a1 = _num(r"/A:([0-9\-]+)\+", lab); a2 = _num(r"\+(\d+)\+", lab); a3 = _num(r"\+(\d+)/", lab)
    f1 = _num(r"/F:(\d+)_", lab)
    a2_next = _num(r"\+(\d+)\+", labels[n + 1])
    if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":      # アクセント句の境界（次が pau/sil なら付かない）
        phones.append("#")
    elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:              # 核の直後で下降（句末の核と平板型は除く）
        phones.append("]")
    elif a2 == 1 and a2_next == 2:                                # 第 1 モーラから第 2 モーラへ上昇
        phones.append("[")
```

- 記号は**モーラの最後の音素（母音・N・cl）の直後**に入る。子音のあとは、次のラベルの a2 が変わらないので付かない。
- 頭高型（型 1）は a1==0 かつ a2==1 なので、`[` ではなく `]` が付く（elif の順序のため）。
- 次がポーズだと `a2_next = -50` になり、`#` は付かない（`_` が境界を兼ねる）。
- `p3 in "AEIOU"` は部分文字列の判定。`cl` などに誤って当たることはないが、移植するときは集合で判定する。
- 音素ごとの数値特徴（piper-plus 方式）：音素ごとに `(a1, a2, a3)`、必要なら `(f1, f2, 疑問フラグ)` を取り出し、
  `sil`/`pau`/記号には 0 か専用の値を入れる。この数値列は記号を入れる前の音素列に揃える。

### 3.3 本実装（`darian_jp/frontend/g2p.py`）と ESPnet の違い [検証]

| 点 | ESPnet | 本実装 | 根拠 |
|---|---|---|---|
| `#` `]` `[` の規則 | 上記 | **同じ**（`p3 in "aeiouAEIOUNcl"` も同じ部分文字列判定） | `g2p.py:50-58` |
| 無声化母音 | `drop_unvoiced_vowels` で小文字化できる | **常に大文字のまま残す**（独立の ID 48-52） | `g2p.py:49`、`phonemes.py:59-63` |
| 文頭 `sil` | `^` を出す | 出さない（`g2p()` が先頭に 1 回だけ `^` を付ける） | `g2p.py:41-44, 82` |
| 文末 | `e3` で `$` / `?` | `e3` を疑問フラグとして返し、文末記号は正規化で得た `$ ? !` を優先。`$` の文でも Open JTalk が疑問と判定すれば `?` にする | `g2p.py:43, 89-90` |
| `pau` | 毎回 `_` | 連続する `_` を 1 つにまとめる | `g2p.py:45-48` |
| 末尾の `_` `#` | 残る | 削る | `g2p.py:59-60` |
| `!` | 無い | 拡張。感嘆文の終わり | `phonemes.py:76-78` |
| 複数文 | 1 回の呼び出しで 1 文 | 文ごとに呼び、間に内部の文末記号 `.` `?` `!` を挟む | `g2p.py:84-94` |

- [検証] 実測で、pyopenjtalk-plus 自身の `pyopenjtalk.g2p_prosody()` は `こんにちは、今日はいい天気ですね。` に対して
  末尾が `… n e _ $` になった（`。` の前に `_` が入る）。本実装は `… n e $`。ほかの記号はすべて一致した。
  調査メモが「ESPnet 版と一致するかは未確認」としていた点は、この 1 文では末尾の `_` だけが違う。
- [検証] 手で確かめた jsut-label（人手で直したラベル）を使う道は、関数 `labels_to_symbols` があるだけで、
  データ準備からは呼ばれていない（`prepare.py:168` は常に `g2p()`）。学習データのアクセントは pyopenjtalk-plus の推定値になる。

### 3.4 アクセントの実例（実測）[検証]

| 入力 | 記号列 | モーラの高低（`stress` から） |
|---|---|---|
| `箸`（頭高） | `^ h a ] sh i $` | H L |
| `橋`（尾高） | `^ h a [ sh i $` | L H |
| `端`（平板） | `^ h a [ sh i $` | L H（**橋と同じ**） |
| `橋を渡る` | `^ h a [ sh i ] o # w a [ t a r u $` | L H L ｜ L H H |
| `端を歩く` | `^ h a [ sh i o # a [ r u ] k u $` | L H H ｜ L H L |
| `雨` / `飴` | `^ a ] m e $` / `^ a [ m e $` | H L / L H |
| `花` / `鼻` | どちらも `^ h a [ n a $` | L H |

単独の尾高と平板は、ラベルの上でも記号列の上でも区別できない（§3.1）。助詞が付くと区別が現れる。

---

## 4. 記号体系とトークン ID

### 4.1 prosody 記号 [検証]

| 記号 | 意味 | トークン | 根拠 |
|---|---|---|---|
| `^` | 発話の始まり | `1`（START） | `phonemes.py:20`、`prosody.py:87-91` |
| `$` | 発話の終わり（平叙） | `6`（PERIOD）。表示名は `.` | `phonemes.py:78`、`prosody.py:137` |
| `.` | 発話の内部の文末（平叙） | `6`（`$` と同じ ID） | `phonemes.py:78` |
| `?` | 疑問の文末（内部でも末尾でも） | `7`（QUESTION） | `phonemes.py:78` |
| `!` | 感嘆の文末（**本実装の拡張**） | `8`（EXCLAMATION） | `phonemes.py:76-78` |
| `_` | ポーズ（`pau` も受け付ける） | `5`（PAUSE） | `phonemes.py:77`、`prosody.py:73-74` |
| `#` | アクセント句の境界 | `3`（BOUNDARY） | `phonemes.py:77` |
| `[` | 上昇 | トークンにしない（高低の計算だけに使う） | `prosody.py:118-122` |
| `]` | 下降（アクセント核の直後） | トークンにしない | 同上 |
| （自動） | 発話の後ろ | `2`（END）。表示名 `</s>` | `prosody.py:159-163` |

- 末尾に文末記号が無ければ `$` を補う（`prosody.py:85-88`）。`sil` は捨てる（`prosody.py:77`）。
- 英語と同じく `0` はパディング、`4` は「聞こえる端」（EDGE）。日本語のフロントエンドは `4` を出さない。
- [差分] 方針メモは「ESPnet / piper-plus 互換」としているが、受け付けるのは ESPnet の記号（`^ $ ? # [ ] _`）と、
  piper-plus のうちその部分集合だけ。piper-plus 独自の `?!` `?.` `?~`、長母音 `a:`、撥音の異音 `N_m` などは
  `ValueError: Unknown Japanese prosody symbol` になる（実測）。PUA に写した 1 文字表記も受け付けない。

### 4.2 音素 ID の配置 [検証]

英語版の「範囲の約束」をそのまま守る（`darian_jp/frontend/phonemes.py:1-18`、`darian/languages.py:1-8`）。

| 範囲 | 英語 | 日本語 |
|---|---|---|
| 0-16 | 記号（0 パディング、1 始まり、2 終わり、3 境界、4 端、5 ポーズ、6 `.`、7 `?`、8 `!`、…） | 同じ（0-8 を使う） |
| 17-42 | 子音らしい音（26 枠） | 子音 26 個で全部埋まる |
| 43-75 | 母音らしい音（33 枠） | 14 個（43-56）。57-75 は空き |

| ID | 日本語 | 英語の同じ枠（参考、`darian/lexicon.py:7-10`） | ID | 日本語 | 英語の同じ枠 |
|---|---|---|---|---|---|
| 17 | p | P | 30 | gy | ZH |
| 18 | b | B | 31 | h | HH |
| 19 | t | T | 32 | m | M |
| 20 | d | D | 33 | n | N |
| 21 | k | K | 34 | ny | NG |
| 22 | g | G | 35 | hy | L |
| 23 | f | F | 36 | ry | R |
| 24 | v | V | 37 | by | Y |
| 25 | ts | TH | 38 | py | W |
| 26 | ky | DH | 39 | ch | CH |
| 27 | s | S | 40 | j | JH |
| 28 | z | Z | 41 | r | 弾音の T（flap） |
| 29 | sh | SH | 42 | my | （英語の特殊枠） |

| ID | 日本語 | 種類 | ID | 日本語 | 種類 |
|---|---|---|---|---|---|
| 43-47 | a i u e o | 有声母音 | 53 | N | 撥音（モーラの核） |
| 48-52 | A I U E O | 無声化母音 | 54 | cl | 促音（モーラの核） |
| | | | 55 | y | わたり音 |
| | | | 56 | w | わたり音 |

（根拠：`phonemes.py:25-68`。`check_layout()` が範囲と重複を確かめる：`phonemes.py:87-97`。）

- 破裂音 `p b t d k g` は英語と同じ 17-22。調音の損失が `tok <= 22` を破裂音として重みを足すため（`darian/dynamics.py:47`）。
- 日本語の `r`（弾音）は 41。英語でも 41 は弾音化した T の枠で、音として近い。
- 拗音 `ky gy ny hy ry by py my` は 1 つの ID を持つ。
- 枠の無い音は 2 音素に分ける。[差分] 方針メモは `ty dy kw gw` の 4 つとしているが、実装は
  **`ty dy fy vy kw gw` の 6 つ**（`phonemes.py:70`）。さらに、表に無い「既知の音素＋`y`/`w`」も自動で 2 つに分ける
  （`prosody.py:72-73`、コミット `796162e`）。pyopenjtalk-plus の全カタカナ＋小書き仮名の組み合わせを流し、
  未知の記号が出ないことを確かめた（出た記号：`N a b by ch cl d dy e f fy g gw gy h hy i j k kw ky m my n ny o p py r ry s sh t ts ty u v w y z` と無声化母音）。
- 子音 26 枠が埋まるので、`y` と `w` は母音らしい範囲（55, 56）に移した。`N` と `cl` もモーラの核なので母音らしい範囲（53, 54）に置く。

#### この配置で動き続けるもの [検証]

| 仕組み | 範囲への依存 | 根拠 |
|---|---|---|
| reader の音素埋め込み | 語彙 76 | `darian/reader.py:61` |
| 音素かどうかの判定 | `tok >= 17` | `darian/reader.py:156, 248`、`darian/align.py:41`、`darian/dataset.py:82, 102`、`darian/balance.py:60` ほか |
| aligner の認識ラベル | 日本語は `id - 16`（1-40）。出力 60 クラス、CTC の blank は 0（`F.ctc_loss` の既定） | `darian/train_aligner.py:15-17, 42, 106-108` |
| 境界の調整 | 76 語彙の one-hot、`>= 17` | `darian/boundaries.py:22-30, 52, 105` |
| 調音の損失 | `<= 22` 破裂音、`< 43` 子音 | `darian/dynamics.py:46-48` |

注意: `darian/dynamics.py:48` は英語の R（ID 36）を子音から外す。日本語の ID 36 は `ry` なので、`--articulation` を使う段（`nano.yaml` の `nr`）では `ry` だけが子音として重み付けされない。`ry` は JSUT でもまれで影響は小さいと見ているが、英語の出力を変えないため今は直していない（直すなら言語ごとの除外 ID をバッチに持たせる）。
| C++ / JS エンジンの範囲検査 | 英語の辞書コード（`q % 80 >= 76` を拒否） | `darian/native.py:34` |

- 英語の aligner は音を 13 組まとめてから `-16` する（例：41→20、42→19。`train_aligner.py:18-33`）。日本語はまとめない。
- [差分・副作用] 調音の損失は `consonant = (phones < 43) & (phones != 36)` と書かれている（`darian/dynamics.py:48`）。
  36 は英語の R（接近音）を子音の重みから外すための例外だが、日本語では 36 が **`ry`** なので、`ry` だけが子音の重みを受けない。
  また、`y w N cl`（53-56）は 43 以上なので子音として重み付けされない。わたり音と撥音には妥当だが、`cl`（促音）の閉鎖は
  破裂音に近いので、重みが足りない可能性がある [推測]。影響は小さいと見ているが、測ってはいない。
- [検証] reader の推論後処理のうち `tok >= 43` を使うもの（文末の母音を伸ばす `reader.py:189-195`、文末の音高 `reader.py:209-222`）は、
  `ending` を渡したときだけ動く。日本語の推論は `ending` を渡さないので、`y` `w` を「母音」と見なす問題は起きない（§7）。

#### 考えた別案

| 案 | 内容 | 採らなかった理由 |
|---|---|---|
| A：しきい値を言語ごとの引数にする | `17` `43` `22` `76` を Python・C++・JS のすべてで設定可能にし、日本語に自由な配置を許す | 変更が 3 言語・数十か所に散らばり（§4.2 の表、`speech.h`、`engine.mjs`）、英語の結果を変えない保証が難しい。英語版の互換を崩す危険が大きい |
| B：拗音をすべて 2 音素に分ける | `ky` → `k y` など。子音枠に余裕ができ、`y` `w` を子音側に置ける | [推測] 拗音は 1 つの調音として発音されるので、2 つに分けると継続長の予測と aligner の境界が不自然になり、明瞭さが落ちると判断した。実験での比較はしていない |
| C（採用）：範囲の約束を守り、枠が足りない分だけ工夫する | 拗音 8 つに枠を与え、頻度の低い `ty dy fy vy kw gw` だけ分ける。わたり音・撥音・促音を母音らしい範囲へ | 英語のコードを触らずに済む。aligner も境界調整もそのまま動く |

---

## 5. ピッチアクセントを stress 埋め込みで表す

reader は `stress` 用の 3 値の埋め込みを持つ（`darian/reader.py:62`、`nn.Embedding(3, c)`）。英語ではこれが
CMUdict の強勢（0 弱・子音・記号、1 第一強勢、2 第二強勢）に使われる（`darian/english.py:151`、`darian/lexicon.py:20, 42`）。
日本語では同じ埋め込みを、モーラの高低に使う。

| 値 | 英語 | 日本語 |
|---|---|---|
| 0 | 強勢なし（子音・記号を含む） | 音素でないもの（記号） |
| 1 | 第一強勢 | **高い**モーラ（H） |
| 2 | 第二強勢 | **低い**モーラ（L） |

- [検証] `stress[i] = 1 if h else 2`、ただしアクセント句に属するトークン（音素）だけ（`prosody.py:237-246`）。
  子音も、属するモーラの高低を受け取る。日本語では音素の stress が 0 になることは無いので、0 は記号だけを表す。
- [検証] 特徴セットが `phone` のときは stress をすべて 0 にする（`prosody.py:283-284`）。
- 埋め込みの意味は言語ごとに学び直すので、英語の重みを流用しても意味の衝突は起きない [推測]（日本語は英語の重みから
  始めず、ゼロから学習する設定。`configs/ja/clear.yaml` の r1 に `start` が無い）。

### 5.1 高低の決め方 [検証]

`_pitch()`（`prosody.py:171-193`）。`[` / `]` の位置（その記号の前に何モーラあるか）から、モーラごとの高低を決める。

1. 句の最初のモーラは、**最初の記号が `]` なら H、そうでなければ L**（`prosody.py:183`）。
   Open JTalk の出力では、最初の記号が `]` になるのは頭高型（核が第 1 モーラ）のときだけなので、
   「核が第 1 モーラでなければ低く始まる」という東京方言の規則になる。
2. 以降は、記号を位置の順にたどり、`[` で H、`]` で L に切り替える（`prosody.py:185-192`）。
3. 句のアクセント核の位置 `nucleus` は、最初の `]`（位置が 0 より大きいもの）。無ければ 0（平板、または句末に核がある尾高）。

実測（`こんにちは、今日はいい天気ですね。`）：

```
^ k o [ N n i ch i w a _ ky o ] o w a # i [ i # t e ] N k i d e s U n e $
  L L   H H H H  H H H    H  H   L L L   L   H   H H   L L L L L L L L L
```

- [検証] 記号の無い句（手書きの `^ k o r e w a $` など）は全部 L になる。Open JTalk の出力では平板型にも `[` が付くので、
  この状況は手で書いた記号列でしか起きない。
- [推測・注意] 最初の記号が `]` で、それが第 2 モーラ以降にある手書きの記号列（`[` が抜けている）は、句の頭から H になる。
  Open JTalk の出力では起きないが、手書き入力の検証はしていない。

---

## 6. 36 次元の言語特徴

### 6.1 次元を 36 のまま保つ理由

reader の特徴入力は `nn.Linear(NFEAT, c)` で、`NFEAT = 36`（`darian/reader.py:63`、`darian/rhythm.py:65`）。
日本語でも 36 次元を保ち、**中身だけを日本語用に入れ替える**（`prosody.py:40-42`）。

| 案 | 長所 | 短所 |
|---|---|---|
| 次元を増やす（例：アクセントの A1/A2/A3 や F 欄をそのまま足して 40 次元超） | 情報を削らずに入れられる | reader の形が変わり、`pack.py` の直列化・C++ / JS エンジン・英語の重みとの互換が崩れる。量子化と書き出しの確認もやり直しになる |
| **36 次元のまま中身を入れ替える（採用）** | モデルの形・パラメータ数・バイナリ形式が英語と同じ。書き出し・量子化・`balance` をそのまま使える | 36 次元に収まるよう情報を選ぶ必要がある。C++ / JS では特徴の計算だけ移植が要る（§1） |

### 6.2 各次元の意味 [検証]

`encode()`（`prosody.py:203-285`）。「全トークン」と書いたもの以外は、アクセント句に属するトークン（音素）だけに値が入り、記号は 0。
`m` は句の中のモーラ番号（0 始まり）、`total` は句のモーラ数、`q` は句の番号、`count` は句の総数、`j` はトークンの位置、`n` はトークン数。

| 次元 | グループ | 意味 | 計算 | 行 |
|---|---|---|---|---|
| 0 | phone | 音素か（全トークン） | `t >= 17` | 225 |
| 1 | phone | モーラの核か（母音・無声化母音・N・cl） | `u.nucleus` | 226 |
| 2 | phone | 有声母音 `aiueo` | | 227 |
| 3 | phone | 無声化母音 `AIUEO` | | 228 |
| 4 | phone | 撥音 `N` | | 229 |
| 5 | phone | 促音 `cl` | | 230 |
| 6 | phone | ポーズ `_` | `t == 5` | 231 |
| 7 | phone | アクセント句の境界 `#` | `t == 3` | 232 |
| 8 | phone | 文末（`.` `?` `!`） | `6 <= t <= 8` | 233 |
| 9 | phone | 発話の始まりか終わり | `t ∈ {1, 2}` | 234 |
| 10 | accent | このモーラが高い | `high[m]` | 247 |
| 11 | accent | このモーラがアクセント核 | `nucleus == m+1` | 248 |
| 12 | accent | 上昇の直後のモーラ（第 2 モーラ以降） | `rise == m and m > 0` | 249 |
| 13 | accent | 句が平板（核なし。句末の尾高を含む） | `nucleus == 0` | 250 |
| 14 | accent | 次のモーラが高い | `high[m+1]` | 251 |
| 15 | accent | 前のモーラが高い | `high[m-1]` | 252 |
| 16 | mora | 句の中の前からの位置 | `(m+0.5)/total` | 253 |
| 17 | mora | 句の中の後ろからの位置 | `(total-m-0.5)/total` | 254 |
| 18 | mora | 句の長さ | `log1p(total)/3` | 255 |
| 19 | mora | 句頭への近さ | `exp(-0.45 m)` | 256 |
| 20 | mora | 句末への近さ | `exp(-0.45 (total-1-m))` | 257 |
| 21 | mora | モーラの核でない（子音・わたり音） | `not nucleus` | 258 |
| 22 | full | 発話の中の句の前からの位置 | `(q+0.5)/count` | 261 |
| 23 | full | 同じく後ろから | `(count-q-0.5)/count` | 262 |
| 24 | full | 核からの距離（平板は 0） | `tanh((m+1-nucleus)/3)` | 263 |
| 25 | full | アクセント型の相対位置 | `nucleus/total` | 264 |
| 26 | full | 発話が疑問文 | 最後の文の文末が `?` | 221, 265 |
| 27 | full | 発話が感嘆文 | 最後の文の文末が `!` | 222, 266 |
| 28 | full | 呼気段落（ポーズや文末で区切った塊）の中での句の位置 | `(place+0.5)/len(group)` | 268 |
| 29 | full | 呼気段落のモーラ数 | `log1p(Σmorae)/4` | 269 |
| 30 | full | 直前の区切り（ポーズ・始まり・終わり・文末）への近さ（全トークン） | `exp(-0.08 d)` | 276 |
| 31 | full | 直後の区切りへの近さ（全トークン） | `exp(-0.08 d)` | 277 |
| 32 | full | 次の文末への近さ（全トークン） | `exp(-0.45 d)` | 279 |
| 33 | full | 文の最初の句 | | 270 |
| 34 | full | 文の最後の句 | | 271 |
| 35 | full | 発話の中のトークンの位置（全トークン） | `(j+0.5)/n` | 280 |

- 子音のモーラ番号は、後ろの核と同じ（`prosody.py:148-152`）。核の後ろに残った子音は、句の最後のモーラに入る（`prosody.py:156-158`）。
- [検証・注意] 26・27 は**発話の最後の文**の文末だけを見て、発話のすべての音素に同じ値を入れる（`prosody.py:221-222`）。
  `雨？晴れ。` のような複数文では、最初の文の疑問は 26 に現れない（文末トークン `7` と、32 の「次の文末への近さ」だけが手がかり）。

### 6.3 アブレーション用の特徴セット [検証]

`FEATURE_SETS = ("phone", "accent", "mora", "full")`、`GROUPS = {"phone": 0:10, "accent": 10:16, "mora": 16:22, "full": 22:36}`（`prosody.py:40-42`）。
選んだセットより後ろのグループを 0 にする（`prosody.py:280-284`）。形は常に `(トークン数, 36)`。

| セット | 有効な次元 | stress | 確かめたこと（実測で非 0 になった次元） |
|---|---|---|---|
| `phone` | 0-9 | すべて 0 | 0-4, 6-9 |
| `accent` | 0-15 | H/L | 0-4, 6-15 |
| `mora` | 0-21 | H/L | 0-4, 6-21 |
| `full` | 0-35 | H/L | 0-4, 6-25, 28-35（例文に疑問・感嘆・促音が無いため 5, 26, 27 は 0） |

- セットはデータ準備の設定 `dataset.fset` で選ぶ（`configs/ja/jsut.yaml:11`、`prepare.py:147`）。レコードに `fset` が入り
  （`features.py:20-23`）、`stats.json` を経て推論用の `frontend.json` / `<model>.json` に伝わる
  （`darian_jp/training/stages.py:43-46, 64`、`darian_jp/training/pipeline.py:238`、`voice.py:48-51, 59-62`）。
- 学習時と推論時のセットがずれると特徴が変わるので、推論は sidecar の `fset` を使い、`--fset` で上書きもできる（`darian_jp/infer.py:26`）。

---

## 7. 英語のヒューリスティクスを使わない

英語版は推論時に、規則で抑揚と長さを足している（`darian/rhythm.py` の `timing` `onset` `emphasize` `inflect` `nasal`、
`darian/say.py` の文末の抑揚 `cadence` と疑問詞 `where when how why what who which` の判定：`say.py:57, 66, 73-76`）。
これらは英語の強勢と語順に合わせた規則なので、日本語には使わない。

- [検証] reader の推論で、これらは `ending`・`phrases`・`expression` を渡したときだけ動く（`darian/reader.py:188-236`）。
  日本語の `JapaneseVoice.synthesize()` はどれも渡さない（`voice.py:103-113`）。
- [検証] 揺らぎ（`takes`）も、日本語は既定で `variation=0.0`（`voice.py:85`。英語の既定は `0.62`：`reader.py:177`）。
- 日本語の抑揚は、アクセント特徴（§5・§6）と、文末トークン `?`（7）・`!`（8）から学ぶ。
- [推測] 英語版の `say.py` は疑問詞で文末の上昇・下降を切り替えるが、日本語の疑問の上昇は文末の「か」や `？` に現れるので、
  `?` トークンと 26 次元目で足りると見ている。聴いて確かめる必要がある。

---

## 8. 感情スタイル

- [検証] `STYLES` は 11 種（`neutral worried curious disappointed amused relieved sad angry excited surprised annoyed`：`darian/rhythm.py:4-16`）。
  reader はスタイルの埋め込み `nn.Embedding(len(STYLES), c)` と、5 次元の「話し方の数値」`profile` を持つ（`darian/reader.py:64-65, 86`）。
- [検証] レコードの `style` 欄（無ければ `neutral`）がスタイル ID になる（`darian/dataset.py:110`）。5 次元の数値はクリップごとに
  音高の中央値・音域・大きさ・話速・有声性から計算し（`dataset.py:103-109`）、スタイルごとの中央値が `profiles.json` になる（`dataset.py:211-217`）。
  推論はそのスタイルの中央値を使い、無ければ `neutral` に戻る（`voice.py:102`）。
- 日本語は `STYLES` をそのまま残す。JSUT にはスタイルの付いた文が無いので、学習されるのは `neutral` だけ。
  ほかのスタイルを指定しても、埋め込みは学習されず、`profiles` も `neutral` が使われる（`voice.py:91-92` の注記）。
- [差分] 「将来、ラベル付きデータでレコードごとに `style` を設定できる」は、コアの側（`dataset.py:110`）では正しいが、
  日本語のデータ準備はまだ `style` を運ばない。コーパスの読み込みは `i text wav (subset)` だけを返し（`darian_jp/data/corpus.py:28, 38`）、
  レコードを作る `record()` にも `style` を渡していない（`prepare.py:173`）。推論の CLI にも `--style` は無い（`darian_jp/infer.py:17-28`）。
  ラベル付きコーパスを使うには、コーパスの読み込みとレコード作成に `style` を通す小さな変更が要る。
- [推測] 5 次元の数値の正規化は英語話者に合わせた定数（音高は `log(145)`、話速は毎秒 13 音素：`dataset.py:104, 107`）。
  JSUT の女性話者でも `clamp(-2.8, 2.8)` の範囲に収まる見込みだが、分布は確かめていない。

---

## 9. 学習レコードと言語の振り分け

### 9.1 レコードの形 [検証]

`record()`（`darian_jp/frontend/features.py:20-23`）が作る。実際の出力：

```json
{"i": "BASIC5000_0001", "text": "雨ですか？", "split": "train", "lang": "ja",
 "symbols": "^ a ] m e d e s U k a ?", "fset": "full",
 "tokens": [1, 43, 32, 46, 20, 46, 27, 50, 21, 43, 7, 2],
 "stress": [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0]}
```

データ準備はこれに `frames` を足し、`manifest.jsonl` と `texts.json` に書く（`prepare.py:216-226`）。

### 9.2 `darian/languages.py` による振り分け [検証]

| 関数 | 英語（`lang` が無い） | 日本語（`lang == "ja"`） | 呼び出し元 |
|---|---|---|---|
| `features(record)` | `rhythm.descriptors(tokens, stress)` | `darian_jp.frontend.features.record_descriptors(record)` | `darian/dataset.py:111`、`darian/pack.py:145`、`darian/train_echo.py:27` |
| `text_key(record)` | `[^a-z0-9]` を消す | `[\W_]` を消す（Unicode の単語文字を残す） | `darian/prepare.py:25`、`darian_jp/data/prepare.py:110, 126, 129` |
| aligner のラベル | 13 組をまとめて `-16` | `id - 16` | `darian/train_aligner.py:15-17, 79`、`darian/align.py:108` |

（根拠：`darian/languages.py:12-42`。）

- `text_key` は、同じ文が train と dev/test に分かれないようにするための鍵（`darian/prepare.py:25-27`）。
  英語の規則のままだと日本語の文はすべて空文字になり、例外で止まる。日本語の規則では、かな・漢字・長音符 `ー` を残し、句読点を消す
  （実測：`こんにちは、今日は「いい」天気ですね！ー` → `こんにちは今日はいい天気ですねー`）。
- [差分] 方針メモは「darian のコアは `darian/languages.py` の振り分け以外は変えない」としているが、振り分けを呼ぶために
  コアの 6 ファイルも数行ずつ変わっている（コミット `eee57b4`：`darian/align.py`、`darian/dataset.py`、`darian/pack.py`、
  `darian/prepare.py`、`darian/train_aligner.py`、`darian/train_echo.py`。合計 +16/-10 行）。どれも `lang` が無ければ英語と同じ動きをする。

---

## 10. G2P の比較と選定

### 10.1 比較表（調査メモの表を拡張）

| 観点 | Open JTalk (C) | pyopenjtalk | **pyopenjtalk-plus（採用）** | piper-plus G2P | sanoTTS-jp 端末 G2P | jpreprocess | Google Mecari |
|---|---|---|---|---|---|---|---|
| 読みの精度 | 基準（naist-jdic） | 基準と同じ | **高い**（辞書修正、「何」の予測、tsqyomi） | pyopenjtalk 系＋技術用語 200 語超 | 縮小辞書で劣化（かな入力なら誤読なし） | Open JTalk と同等を目標 | 高いとされる（数値未確認） |
| アクセント情報 | フルコンテキスト | 同左＋marine | 同左＋`g2p_prosody` | 記号＋A1/A2/A3 | `[ ] # °` | フルコンテキスト | 句境界と下降位置 |
| 依存 | C のみ | C 拡張のビルド（sdist のみ） | wheel、numpy、onnxruntime（任意） | 言語ごとの実装 | なし（C99） | Rust | C++20 |
| 辞書の大きさ | `sys.dic` 103 MB（tar.gz 23.6 MB、展開後計 約 107 MB） | 同左（初回にダウンロード） | wheel に同梱（sdist 25.5 MB、導入後 114 MB を実測） | 同左 | 13.7 MB（端末で漢字を読む版）/ かなテーブル 877 B | naist-jdic を crate で配布 | 15〜26 MB（xz） |
| 速度 | 速い（文あたり ms 程度） | 同左 | 同左（グローバルはロックで直列化）。実測：例文 1 文の `g2p()` 約 0.2 ms、`encode()` 約 0.13 ms（Apple Silicon） | 同左 | ESP32 で実時間 | 速いとされる（未測定） | 速い（CPU） |
| ライセンス | Modified BSD＋辞書 BSD（NAIST、UniDic 表記を含む） | MIT | MIT（中身は BSD の Open JTalk と辞書） | MIT | コード MIT、重みは制限付き | BSD-3-Clause | Apache-2.0 |
| 商用 | 可（表示義務） | 可 | 可 | 可 | コードは可、重みは条件付き | 可 | 可 |
| C++ | ネイティブ | × | × | ○（`openjtalk_phonemize.cpp`） | C99 | Rust（C から呼ぶには FFI） | ○ |
| WASM | 移植例あり | × | × | **○（npm `openjtalk-web`、`piper-wasm`）** | ブラウザデモあり | wasm32 にビルドしやすい | 未確認 |
| ESP32 | 辞書が大きすぎる | × | × | × | **○** | 辞書が大きすぎる | 辞書が大きすぎる（未検証） |

各候補の補足（調査メモから。数値と規約は 2026-12-16 時点で PyPI JSON・GitHub API・配布物で確認したもの）：

- **Open JTalk 1.11**（名古屋工業大学、<https://open-jtalk.sourceforge.net/>）。辞書 `open_jtalk_dic_utf_8-1.11` は mecab-naist-jdic を基にした NAIST-JDIC 系で、
  Copyright (c) 2009 NAIST。COPYING には UniDic Consortium（2011-2017）の BSD 表記も入る。再配布には著作権表示が要る。
  出力は HTS 形式のフルコンテキストラベルで、アクセント句・アクセント核・疑問フラグ・無声化母音・`cl`・`N`・`pau` が得られる。
  辞書の取得元：<https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz>（23,646,843 B）。
- **pyopenjtalk**（r9y9）。PyPI 最新 0.4.1（2025-04-08）、Python 3.8 以上、MIT。PyPI には sdist しか無く、C/C++ コンパイラ・cmake・cython が要る。
  辞書を初回実行時にダウンロードするので、オフライン環境や CI で詰まりやすい。`run_marine=True` で marine（DNN のアクセント推定、Apache-2.0）を使える。
- **pyopenjtalk-plus**（tsukumijima。作者欄は Ryuichi Yamamoto のまま）。最新 0.4.1.post10（2026-10-21）、Python 3.10〜3.14、MIT。
  wheel は macOS universal2（arm64 を含む）、manylinux_2_28 の x86_64 と aarch64、win_amd64。import 名は `pyopenjtalk` のまま（差し替えで動く）。
  辞書を wheel に同梱し、naist-jdic に UniDic-CSJ の語彙と neologd の修正を取り込み、読みとアクセント・学校名・数詞と助数詞を直している。
  Open JTalk 本体は tsukumijima の fork（VOICEVOX などの修正を統合）で、クァ・グヮなどの**追加音素があり、本家と音素の出方が一部違う**。
  「何（なに/なん）」の予測を ONNX 化、同形異音語の判定に tsqyomi を使える（任意）。`g2p_prosody`、`g2p_mapping`、`run_frontend_detailed` を追加。スレッドセーフ。
- **piper-plus の日本語フロントエンド**（ayutaz、<https://github.com/ayutaz/piper-plus>、MIT、MB-iSTFT-VITS2 系、6 言語）。
  G2P は OpenJTalk（pyopenjtalk のロック版に追従）。`piper_plus_g2p` を C++（`src/cpp/openjtalk_phonemize.cpp`、`openjtalk_api.c`）、C#、Rust、Go、Swift、Kotlin（JNI）、
  WASM（`src/wasm/openjtalk-web`（npm）、`src/rust/piper-wasm`）に移植し、実行環境間で同じ音素列が出るかをゴールデンテストで確かめている。
  音素体系は日本語 65 トークン：特殊 10 個（`_ ^ $ ? ?! ?. ?~ # [ ]`）、母音 `a i u e o`・無声化 `A I U E O`・長母音 `a: … o:`、
  撥音 `N N_m N_n N_ng N_uvular`、促音 `cl`、子音 33 個（`ky kw gy gw ty dy py by ch ts sh zy hy ny my ry v f j` などを含む）。
  2 文字以上の音素は PUA（U+E000〜）の 1 コードポイントに写し、この割り当ては学習済みモデルに焼き込まれる。
  アクセントは記号に加えて音素ごとの `{a1, a2, a3}` を `prosody_features` として duration predictor に入れる（`--prosody-dim`）。
  英語 G2P の依存に GPL（`Distance`）が混じっていたため同梱に切り替えた記録がある（`docs/migration/python-g2p-license.md`）。
- **sanoTTS-jp**（ayutaz、ESP32 向け。コード MIT、重みは `LICENSE-MODEL.md` の別ライセンス）。piper-plus を教師に 3 つの生徒
  （Duration 33K / Acoustic 195K / iSTFT Decoder 331K、計 559K パラメータ）へ蒸留。int8 で 654,032 B、ESP32-S3 で RTF 0.47〜0.52。
  中間表現は「**ひらがな＋アクセント記号**」（`[` 上昇、`]` 下降核、`#` 句境界、`°` 無声化。例：`きょ][おわよ][いて][んきです°ね`）で、
  かなから音素 ID へは **877 B のテーブル**で写す。漢字かな混じり文はホストの OpenJTalk で前処理する。端末で漢字を読む版（`-DSAAN_KANJI=1`）は
  1 エントリ 28 B の TTS 専用辞書（13.7 MB・438,750 エントリ）を flash から mmap する（16 MB flash 向け。小さな板では辞書を削れば動くが精度が落ちる）。
  辞書だけの配布物（`k1-dict-*.bin`）は NAIST-JDIC の派生物。教師の学習データにつくよみちゃんコーパスが入るため、出力の用途制限とクレジット義務が重みにも伝わる。
- **jpreprocess**（<https://github.com/jpreprocess/jpreprocess>、BSD-3-Clause）。OpenJTalk の Rust 書き直し。naist-jdic を crate で配る。wasm32 にビルドしやすい。
- **Google Mecari**（<https://github.com/google/mecari>、2026-10 公開、Apache-2.0、C++20）。線形の構造化パーセプトロンで読みとピッチアクセント（句境界と下降位置）を推定する。
  モデル `mecari_prons_pitch.bin.xz` は 25.9 MB（8bit コードブック、25% 枝刈り）、読みだけなら 15.0 MB。学習データは非公開。
- **ayutaz のほかの G2P 関連 OSS**（GitHub API で全 462 リポジトリを確認）：

  | リポジトリ | 内容 | ライセンス |
  |---|---|---|
  | `openjtalk-native` | OpenJTalk の共有ライブラリ（C API。Win/Linux/macOS/Android/iOS） | 表記なし（NOASSERTION） |
  | `dot-net-g2p` | C#/.NET の多言語 G2P。OpenJTalk 互換の日本語と純 C# MeCab。NuGet/Unity | Apache-2.0 |
  | `uPiper` | Unity 用 Piper。純 C# の G2P（WebGL 対応） | Apache-2.0 |
  | `mecari` / `pymecari` / `uMecari` | Google Mecari の fork、Python 版、Unity 版 | Apache-2.0 |
  | `LatticeG2P-JP` | 辞書で制約したラティスによるかな読み推定（研究実装） | Apache-2.0 |
  | `modern-bert-g2p` | ModernBERT-Ja による辞書なしのニューラル G2P（研究） | Apache-2.0 |
  | `nn-g2p-unity` / `nn-g2p-model` | 自己回帰 ONNX の G2P（音素＋韻律） | Apache-2.0 / 無し |
  | `cc-g2pnp` | CC-G2PnP（Conformer-CTC のストリーミング G2P＋韻律、arXiv:2602.17157）の再実装 | 無し |
  | `beam-ja-yomi` | 日本語 TTS フロントエンドの誤読ベンチマーク（300 文） | MIT |
  | `yomikata` | 同形異音語の読み分け（fork） | MIT |

  「uv 化した移植」は単独のリポジトリとしては見つからず、piper-plus の中で `uv` ワークスペース（`piper-plus-g2p`）として配布されている。

### 10.2 選定の理由

- **学習と評価（ホスト側）は pyopenjtalk-plus。** wheel があり、辞書が同梱で、オフラインでも入る。読みとアクセントの修正が多い。
  記号体系は ESPnet と同じにしたので、ESPnet・piper-plus・sanoTTS-jp の記号列と比べやすい。
- **端末側（C / WASM / ESP32）は「記号列入力」を先に用意し、漢字の G2P は後回し。** 漢字を読むには辞書が要り、`sys.dic` だけで 103 MB ある。
  Darian の重み（約 50〜500 KB）と比べて桁が違う。端末で漢字を読ませる段階では、piper-plus の C++ / WASM 移植か jpreprocess、
  ESP32 なら sanoTTS-jp のかな＋記号テーブル方式が候補 [推測]。

---

## 11. 既知の制限

| 制限 | 内容 | 根拠・状態 |
|---|---|---|
| アクセント推定の誤り | 学習データのアクセントも推論のアクセントも pyopenjtalk-plus の推定。誤りは音声にそのまま出る。人手で直した jsut-label を使う道は未接続 | `g2p.py:28-61`（関数のみ）、`prepare.py:168` |
| 平板と尾高の曖昧さ | 句末に核がある尾高型は、ラベル上で平板型と区別できない（§3.1）。`橋` と `端` は同じ記号列。13 次元目「平板」も両方で 1 | 実測（§3.4） |
| pyopenjtalk-plus の版 | 本家と音素の出方が違い、版ごとに辞書も変わる。`pyproject.toml:19` は `pyopenjtalk-plus>=0.4` で**完全には固定していない**（調査メモの推奨は `==0.4.1.post10`）。データ準備のキャッシュは版を鍵に含めるので作り直される（`prepare.py:159, 246-252`）が、学習した版と推論する版が違うと記号列がずれうる | [差分] 固定は未実施 |
| onnxruntime | 入っていないと「何」の読み分けが無効になる（import 時に警告） | 実測 |
| 辞書の大きさ | `sys.dic` 103,305,451 B（実測）。テキスト入力の配布物は辞書が大半を占める | 実測 |
| JSUT は話者 1 人 | 女性 1 名、48 kHz、コーパス全体で約 10 時間（使うのは BASIC5000 の 5,000 文）。話者・スタイルの汎化はできない。商用・重みの公開は不可（licenses.md） | `configs/ja/jsut.yaml:1-3` |
| 正規化の誤読 | `½` `Ⅲ` `m²` `12:00` `v1.2.3` などは誤る。半角 `.` で文が切れる。改行とタブは除去されて前後がつながる | §2.2 |
| 疑問・感嘆の特徴 | 26・27 次元目は最後の文だけで決まり、発話全体に同じ値が入る | §6.2 |
| C++ / JS エンジン | 日本語の特徴計算が未移植。日本語の `.bin` は Python の `JapaneseVoice` でしか鳴らない | §1 |
| 調音の損失の英語向け例外 | `ry`（36）が子音の重みを受けない。`cl` も子音扱いされない | `darian/dynamics.py:48` |
| スタイル | `neutral` しか学習されない。日本語のデータ準備と CLI は `style` を運ばない | §8 |
| piper-plus の拡張記号 | `?!` `?.` `?~` `a:` `N_m` などは受け付けない | §4.1 |
