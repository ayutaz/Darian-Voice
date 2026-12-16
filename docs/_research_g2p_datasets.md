# 日本語版 Darian 向け調査メモ：G2P・データセット規約・評価・ボコーダ

調査日：2026-12-16。数値と規約はリンク先の一次資料（PyPI JSON、GitHub API、配布物本体）で確かめた。
確かめきれなかった点は「要確認」と書いた。規約の解釈は法的助言ではない。

---

## 0. 結論（先に読む）

- **最初の G2P は `pyopenjtalk-plus`（学習・評価用、ホスト側）。** import 名は `pyopenjtalk` のまま差し替えられ、
  macOS arm64 / Linux x86_64・aarch64 / Windows x64 のビルド済み wheel がある。辞書は同梱。
  読みとアクセントの修正が多く、`g2p_prosody` も最初から入っている。
- **記号体系は ESPnet の prosody 記号（`^ $ ? # [ ] _`）に合わせる。** 必要なら A1/A2/A3 を数値特徴として足す（piper-plus 方式）。
  これで piper-plus・sanoTTS-jp・ESPnet と互換になり、比較しやすい。
- **端末側（C / WASM / ESP32）の G2P は後回し。** 最初は「かな＋アクセント記号」を入力とし、テーブルで音素にする
  （sanoTTS-jp の 877 B テーブル方式）。漢字を読ませるには辞書が要り、NAIST-JDIC の `sys.dic` は 103 MB ある。
- **データ：** JSUT と JVS の音声は、研究・非商用（企業内研究を含む）と個人利用なら使ってよい。
  **商用利用には個別の許諾が要り、再配布は禁止。** 学習済み重みの公開は規約に明記がなく、グレー。
  重みを MIT で配るなら、許諾を取るか、別のコーパスを使う。
- **ITA コーパスの文はパブリックドメイン。ただし、その読み上げ音声は話者ごとに規約が違う。**
  つくよみちゃんコーパスは商用でも使えるが、クレジットが必須で、出力の用途制限が派生物にも伝わる。

---

## 1. 日本語 G2P の候補

### 1.1 Open JTalk（C ライブラリ）と辞書

- 本体：Open JTalk 1.11。名古屋工業大学。**Modified BSD**。<https://open-jtalk.sourceforge.net/>
- 辞書：`open_jtalk_dic_utf_8-1.11`。mecab-naist-jdic を基にした NAIST-JDIC 系。**BSD 系（3条項）**で、Copyright (c) 2009 NAIST。
  配布物の COPYING には UniDic Consortium（2011-2017）の BSD 表記も入っている。商用利用できる。再配布するときは著作権表示が要る。
- 辞書の大きさ（配布物を実測。r9y9 版 v1.11.1 の tar.gz）
  - tar.gz：**23.6 MB**（23,646,843 B）
  - 展開後：`sys.dic` **103.1 MB**、`matrix.bin` 3.8 MB、`char.bin` 0.26 MB。合計で約 **107 MB**。
  - 取得元：<https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz>
- 出力：HTS 形式のフルコンテキストラベル（§2）。アクセント句・アクセント核・疑問フラグ・無声化母音（大文字の `A I U E O`）・`cl`・`N`・`pau` が得られる。

### 1.2 pyopenjtalk（本家、r9y9）

- PyPI 最新：**0.4.1**（2025-04-08）。`requires_python >=3.8`。**MIT**。<https://pypi.org/project/pyopenjtalk/> / <https://github.com/r9y9/pyopenjtalk>
- **PyPI には sdist しかない**（wheel が無い）。入れるには C/C++ コンパイラ、cmake、cython が要る。
- 辞書は初回実行時にダウンロードする（上記の tar.gz）。オフライン環境や CI では詰まりやすい。
- `run_marine=True` で marine（DNN のアクセント推定、Apache-2.0）を使える。

### 1.3 pyopenjtalk-plus（tsukumijima）

- PyPI：<https://pypi.org/project/pyopenjtalk-plus/>。メンテナは **tsukumijima**（AivisSpeech 作者）。作者欄は Ryuichi Yamamoto のまま。
- 最新：**0.4.1.post10**（2026-10-21）。**Python 3.10 以上**（3.10〜3.14）。**MIT**。
- wheel（PyPI JSON で確認）：`macosx_*_universal2`（**arm64 を含む**）、`manylinux_2_28_x86_64`、`manylinux_2_28_aarch64`、`win_amd64`。sdist は 25.5 MB。
- 本家との違い
  - import 名は `pyopenjtalk` のまま（drop-in）。**辞書を wheel に同梱**し、ダウンロードしない。
  - 辞書は naist-jdic を基に、UniDic-CSJ の語彙と neologd の修正を取り込み、読みとアクセントを大量に直している。学校名、数詞と助数詞の読みも追加・修正。
  - OpenJTalk 本体は tsukumijima の fork（VOICEVOX や a-ejiri などの修正を統合）。クァ・グヮなどの**追加音素があり、本家と音素の出方が一部違う**。
  - 「何（なに/なん）」の予測を ONNX 化。同形異音語の判定に tsqyomi を使える（任意）。
  - `g2p_prosody`、`g2p_mapping`、`run_frontend_detailed` を追加。`run_marine` を `g2p()` でも使える。スレッドセーフ。
- 注意：本家と音素列が完全には一致しない。学習と推論で**同じ版に固定する**（`pyopenjtalk-plus==0.4.1.post10`）。

### 1.4 piper-plus の日本語フロントエンド（ayutaz）

- <https://github.com/ayutaz/piper-plus>（**MIT**。MB-iSTFT-VITS2 系。6 言語）
- G2P は OpenJTalk（pyopenjtalk のロック版に追従）。`piper_plus_g2p` パッケージを C++、C#、Rust、Go、Swift、Kotlin（JNI）、WASM に移植している。
  - C++：`src/cpp/openjtalk_phonemize.cpp` と `openjtalk_api.c`（r9y9 の open_jtalk にパッチを当てる）
  - WASM：`src/wasm/openjtalk-web`（npm）と `src/rust/piper-wasm`。ブラウザで完結し、サーバーは要らない。
  - 実行環境間で同じ音素列が出るかを、ゴールデンテストで確かめている（`docs/design/g2p-golden-parity-across-runtimes-*.md`）。
- 音素体系（`docs/api-reference/phoneme-mapping.md`）：日本語は **65 トークン**。
  - 特殊トークン 10 個：`_`（ポーズ/パディング）、`^`（BOS）、`$`（平叙文末）、`?`（疑問）、`?!`（強調疑問）、`?.`（平叙疑問）、`?~`（確認疑問）、`#`（アクセント句境界）、`[`（上昇）、`]`（下降＝アクセント核）
  - 母音：`a i u e o`、無声化母音 `A I U E O`、長母音 `a: … o:`
  - 撥音：`N`、`N_m`、`N_n`、`N_ng`、`N_uvular`（後ろの音で使い分ける）。促音：`cl`（`q`）
  - 子音 33 個（`ky kw gy gw ty dy py by ch ts sh zy hy ny my ry v f j` などを含む）
  - 2 文字以上の音素は PUA（U+E000〜）の 1 コードポイントに写像する。**この割り当ては学習済みモデルに焼き込まれるので、変えてはいけない。**
- アクセントの表し方：記号（`[ ] #`）を音素列に挟むのに加えて、音素ごとに **`{a1, a2, a3}`** を `prosody_features` として持つ
  （`src/python/piper_train/tools/add_prosody_features.py`）。duration predictor に入れる（`--prosody-dim`）。
- 英語 G2P の依存に GPL（`Distance`）が混じっていたため、同梱に切り替えた記録がある（`docs/migration/python-g2p-license.md`）。依存のライセンスを監査するときの参考になる。

### 1.5 sanoTTS-jp（ayutaz）：ESP32 向けの日本語 TTS

- <https://github.com/ayutaz/sanoTTS-jp>。コードは **MIT**。**重みは別ライセンス**（`LICENSE-MODEL.md`、LicenseRef-sanoTTS-jp-Model-1.0）。
  教師（piper-plus）の学習データにつくよみちゃんコーパスが入っているため、**出力の用途制限とクレジット義務が重みにも伝わる**。
- 構成：piper-plus（MB-iSTFT-VITS2）を教師にして、3 つの生徒に蒸留している。合計 **559K パラメータ**。
  - Duration Dα 33K / Acoustic Aβ 195K / **iSTFT Decoder Gγ 331K**（独立したニューラルボコーダではない）
  - 3 つの生徒は 40 次元の潜在でつながる。出力は 22.05 kHz の PCM。
  - 量子化：int8 で **654,032 B**（flash に置く）。静的 DIRAM は 211,535 B。推論は依存ゼロの C99（libm だけ、malloc なし）。
  - ESP32-S3（M5Stack CoreS3）で RTF 0.473〜0.52。品質は予測器で教師の 64%（人の聴取ではない）。アクセントは 37 組のミニマルペアのうち 31 組で教師と一致（v4）。
- 日本語フロントエンド
  - 中間表現は「**ひらがな＋アクセント記号**」：`[` 上昇、`]` 下降核、`#` 句境界、`°` 無声化。例：`きょ][おわよ][いて][んきです°ね`
  - かなから音素 ID へは **877 B のテーブル**で写す。漢字かな混じり文は、ホストの OpenJTalk で前処理する。
  - 端末だけで漢字を読ませるビルドもある（`-DSAAN_KANJI=1`）。TTS 専用の辞書形式で、1 エントリを 130 B から **28 B** に縮めた。
    **13.7 MB・438,750 エントリ**を flash から mmap する。16 MB flash の板向け。
  - 8 MB / 4 MB の板では、辞書を小さくすれば動く（読みの精度は落ちる）。**「2MB / 8MB モデル」という記述は README に無い。** 重みは 0.65 MB で、MB 単位で効くのは辞書の大きさ。
  - 辞書だけの配布物（`k1-dict-*.bin`）は NAIST-JDIC の派生物で、重みのライセンスとは別扱い。

### 1.6 ayutaz の他の G2P 関連 OSS（GitHub API で全 462 リポジトリを確認）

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

「uv 化した移植」は単独のリポジトリとしては見つからなかった。piper-plus の中で `uv` ワークスペースとして配布されている（`piper-plus-g2p`）。

### 1.7 そのほか、比べておくべき候補

- **Google Mecari**（<https://github.com/google/mecari>、2026-10 公開、**Apache-2.0**、C++20）。線形の構造化パーセプトロンで、読みとピッチアクセント（句境界と下降位置）を推定する。
  モデル `mecari_prons_pitch.bin.xz` は **25.9 MB**（8bit コードブック、25% 枝刈り）。読みだけのモデルは 15.0 MB。学習データは非公開だが、重みは Apache-2.0。
- **jpreprocess**（<https://github.com/jpreprocess/jpreprocess>、**BSD-3-Clause**）。OpenJTalk の Rust 書き直し。naist-jdic を crate で配る。wasm32 にビルドしやすい。

### 1.8 比較表

| 観点 | Open JTalk (C) | pyopenjtalk | pyopenjtalk-plus | piper-plus G2P | sanoTTS-jp 端末 G2P | Mecari |
|---|---|---|---|---|---|---|
| 読みの精度 | 基準（naist-jdic） | 基準と同じ | **高い**（辞書修正、何/tsqyomi） | pyopenjtalk 系＋技術用語 200 語超 | 縮小辞書で劣化（かな入力なら誤読なし） | 高いとされる（数値未確認） |
| アクセント情報 | フルコンテキスト | 同左＋marine | 同左＋`g2p_prosody` | 記号＋A1/A2/A3 | `[ ] # °` | 句境界と下降位置 |
| 依存 | C のみ | C 拡張のビルド | wheel、numpy、onnxruntime（任意） | 言語ごとの実装 | なし（C99） | C++20 |
| 辞書の大きさ | 103 MB（gz で 23.6 MB） | 同左（初回 DL） | wheel に同梱（sdist 25.5 MB） | 同左 | 13.7 MB / 877 B | 15〜26 MB（xz） |
| 速度 | 速い（文あたり ms 程度） | 同左 | 同左（グローバルはロックで直列化） | 同左 | ESP32 で実時間 | 速い（CPU） |
| ライセンス | Modified BSD＋辞書 BSD | MIT | MIT（中身は BSD） | MIT | コード MIT、重みは制限付き | Apache-2.0 |
| 商用 | 可（表示義務） | 可 | 可 | 可 | コードは可、重みは条件付き | 可 |
| C++ | ネイティブ | × | × | ○ | C99 | ○ |
| WASM | 移植例あり | × | × | **○（npm）** | ブラウザデモあり | 未確認 |
| ESP32 | 辞書が大きすぎる | × | × | × | **○** | 辞書が大きすぎる（未検証） |

---

## 2. フルコンテキストラベルとアクセント特徴量

### 2.1 ラベルの書式（Open JTalk / HTS）

```
p1^p2-p3+p4=p5/A:a1+a2+a3/B:…/C:…/D:…/E:e1_e2!e3_e4-e5/F:f1_f2#f3_f4@f5_f6|f7_f8/G:…/H:…/I:…/J:…/K:…
```

- `p3` は現在の音素。`sil`（文頭・文末）、`pau`（ポーズ）、無声化母音は大文字の `A I U E O`。
- A 欄（`jpcommon_label.c` で確認。<https://github.com/r9y9/open_jtalk/blob/master/src/jpcommon/jpcommon_label.c>）
  - `a2` = アクセント句の先頭から数えたモーラ位置（1 始まり）
  - `a3` = 末尾から数えたモーラ位置 = `F1 - a2 + 1`
  - `a1` = `a2 - 核位置`。核のモーラで 0、核より前は負、後は正。**平板型（型 0）では核位置を F1 として計算する**ので、句の最後のモーラで 0 になる。
  - 値はクリップされる（a1 は ±49、a2 と a3 は 1〜49）。`sil` と `pau` では `xx` になる。
- F 欄（現在のアクセント句）：`f1` = モーラ数、`f2` = アクセント型（核位置）、`f3` = 疑問フラグ（`emotion`、疑問なら 1）、`f5/f6` = 呼気段落の中での句の位置（前から/後ろから）。
  - **注意：** 型 0 は `f2 = f1` として出力される。**平板型と尾高型はラベルの上では区別できない**（区別は次の句の音の高さに現れる）。
- E 欄：直前のアクセント句の `e1 e2 e3`（モーラ数・型・疑問フラグ）。**文末の `sil` では最後のアクセント句を指す**ので、`e3` で文全体が疑問文かを判定できる。

### 2.2 ESPnet `pyopenjtalk_g2p_prosody` の正確なアルゴリズム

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

- 例：`こんにちは。` → `^ k o [ N n i ch i w a $`
- 要点
  - 記号は**モーラの最後の音素（母音・N・cl）の直後**に入る。子音のあとは、次のラベルの a2 が変わらないので付かない。
  - 頭高型（型 1）は a1==0 かつ a2==1 なので、`[` ではなく `]` が付く（elif の順序のため）。
  - 次がポーズだと `a2_next = -50` になり、`#` は付かない（`_` が境界を兼ねる）。
  - `p3 in "AEIOU"` は部分文字列の判定。`cl` などに誤って当たることはないが、移植するときは集合で判定する。
- 音素ごとの数値特徴を使う場合（piper-plus 方式）：音素ごとに `(a1, a2, a3)` を、加えて必要なら `(f1, f2, 疑問フラグ)` を取り出し、
  `sil`/`pau`/記号には `None`（0 か専用の値）を入れる。この数値列は記号を入れる前の音素列に揃える。
  pyopenjtalk-plus は `pyopenjtalk.g2p_prosody()` を持っているが、**ESPnet 版と出力が一致するかは未確認**。最初に突き合わせのテストを書く。

---

## 3. データセットの規約

| 項目 | JSUT 1.1 | JVS | ITA コーパス（文） | ITA の読み上げ音声 | つくよみちゃんコーパス |
|---|---|---|---|---|---|
| 音声を使う | 研究・非商用・個人 | 同左 | ―（文だけ） | 話者ごと | 可 |
| 研究 | 可（企業内の非商用研究を含む） | 可 | 可 | 話者ごと | 可（非公開なら無制限） |
| 商用 | **要連絡・許諾**（東大 TLO / 高道） | **要連絡・許諾**（高品質な 48k 版は有償） | 可 | 話者ごと | 可（クレジット必須） |
| 学習済みモデルの公開 | **明記なし**（グレー） | **明記なし** | 制限なし | 話者ごと | 可（ソフト扱い。規約に従う義務を利用者にも伝える） |
| 再配布 | **不可**（ブログに約 100 ファイルまでは可） | **不可**（約 10 ファイルまでは可） | 可 | 話者ごと | 原則不可 |
| クレジット | 論文の引用。公開したら連絡を求めている | 同左 | 任意（DB を作ったら連絡） | 話者ごと | **必須**（書式が決まっている） |
| 声優に関する条件 | なし（女性 1 名、無響室） | なし（プロ 100 名） | ― | キャラクターの規約あり | 政治・宗教・攻撃的な用途は禁止など |

### 3.1 JSUT

- ページ：<https://sites.google.com/site/shinnosuketakamichi/publication/jsut>
- 規約：文は「CC-BY-SA 4.0 etc.」（basic5000 は Wikipedia の CC-BY-SA 3.0、Tanaka コーパスの CC-BY 2.0、JSUT 独自の CC-BY-SA 4.0 が混在。precedent130 は著作権フリー）。
  音声は「学術研究、非商用研究（企業内を含む）、個人利用（ブログを含む）」に限る。**"We welcome your commercial use"** として、商用は連絡先（東大 TLO の中原、高道）に問い合わせる。**再配布は不可。**
- ダウンロード：<http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip>（HEAD で確認。**2,688,749,844 B ≈ 2.7 GB**）。Google Drive のミラーもある。
- 仕様：**48 kHz**、女性 1 名、約 10 時間。サブセットは basic5000、utparaphrase512、onomatopee300、countersuffix26、loanword128、voiceactress100、travel1000、precedent130、repeat500。
- 論文：Sonobe, Takamichi, Saruwatari, arXiv:1711.00354。

### 3.2 jsut-label

- <https://github.com/sarulab-speech/jsut-label>。**BASIC5000 だけ**が対象。音韻と韻律（アクセント）を**人手で付けた** HTS 形式のフルコンテキストラベル、`text_kana`（読み）、`e2e_symbol`（E2E 用の記号列）が入っている。時刻は Julius で自動推定。
- 制約：**OpenJTalk の形式と同一ではない**。無声化母音（大文字）と品詞情報は無い。
- ライセンス：LICENCE.txt では「CC-BY-SA 4.0 etc.」（元の文のライセンスを引き継ぐ。Wikipedia は CC-BY-SA 3.0、Tanaka は CC-BY 2.0）。
  **ラベルをリポジトリに同梱するなら、表示と継承（SA）の義務が生じる。** 学習に使うだけなら問題になりにくい。
- 用途：pyopenjtalk のアクセント推定と比べる**正解アクセント**として使う（G2P の評価セット）。

### 3.3 JVS

- <https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus>。プロ話者 100 名。配布版は **24 kHz**（48 kHz/24bit の商用版は別）。約 3.5 GB。
- 規約は JSUT と同じ枠組み（研究・非商用は可、商用は TLO に連絡、再配布不可、約 10 ファイルまでは公開可）。

### 3.4 ITA コーパスとその読み上げ音声

- 文：<https://github.com/mmorise/ita-corpus>。**パブリックドメイン**（CC0 相当）。424 文（emotion 100 文＋recitation 324 文）。
- 音声：README は「ライセンス等は制作者のサイトをご確認ください」として各録音に任せている。録音は次のとおり。
  - ITA コーパスマルチモーダルデータベース（東北ずん子・ずんだもん・東北イタコなど。SSS 合同会社）
  - あみたろの声素材工房、刻鳴時雨、松風、コフィン、奈落ゆい、FM44、JMS（NICT）、小林理研/リオン（emotion）など
- ずんだもんなど東北ずん子プロジェクトの音声：商用・非商用ともに可だが、**クレジットが必須**（例「VOICEVOX:ずんだもん」）。キャラクター共通の規約があり、禁止事項（政治・宗教目的、虚偽情報など）がある。
  **マルチモーダル DB の規約本文は確認できなかった**（zunko.jp の証明書エラーで取得に失敗）。**要確認。**
- 実務上の判断：ITA 系の音声で学習するなら、話者ごとに「学習」「モデル公開」「出力の用途」「クレジット」を確かめ、モデルカードに書き写す。

### 3.5 つくよみちゃんコーパス（参考。sanoTTS-jp の教師に入っている）

- <https://tyc.rei-yumesaki.net/material/corpus/>。100 文。96 kHz/24bit で収録。文は声優統計コーパス（JVS 系、CC BY-SA 4.0）。著作権法 30 条の 4 を根拠に、音声には SA を継承させていない。
- 個人・法人、商用・非商用を問わず使える。声を出せるモデルを公開すると「ソフトウェア」扱いになり、クレジットの書式、出力の禁止用途、規約を守らせる義務の伝達が要る。コーパスの再配布は原則不可。
- **このコーパスで学習した重みを MIT で配ることはできない**（sanoTTS-jp が `LICENSE-MODEL.md` を分けた理由）。

---

## 4. 評価：日本語 ASR（CER）と MOS 予測

### 4.1 ASR

| モデル | 規模 | ライセンス | メモ |
|---|---|---|---|
| openai/whisper-large-v3 | 1.55B | MIT | 基準。日本語では漢字の表記揺れと句読点の揺れが大きい |
| kotoba-tech/kotoba-whisper-v2.0 | 約 756M（distil） | Apache-2.0 | <https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0>。ReazonSpeech で蒸留。large-v3 より速い |
| reazon-research/reazonspeech-k2-v2 | 159M | Apache-2.0 | <https://huggingface.co/reazon-research/reazonspeech-k2-v2>。sherpa-onnx で CPU でも速い。30 秒以内 |
| reazon-research/reazonspeech-nemo-v2 | 約 619M | Apache-2.0 | <https://huggingface.co/reazon-research/reazonspeech-nemo-v2> |

- 注意点
  - 学習コーパスの ReazonSpeech は、CDLA-Sharing-1.0 に「著作権法 30 条の 4 の範囲で使う」という条件が付いている（要確認）。**評価に使うだけなら影響は小さい。**
  - **CER は「かな」で取る。** 参照は jsut-label の `text_kana`、仮説は ASR の出力を pyopenjtalk でかなにしたもの。漢字のまま比べると、表記揺れが誤りに数えられる。
  - ASR の言語モデルは誤読を「正しく」直してしまうことがあり、**G2P の誤りを見落としやすい**。また、**アクセントの誤りは CER では一切見えない**。

### 4.2 MOS 予測

- **UTMOS（UTMOS22 strong）**：<https://github.com/sarulab-speech/UTMOS22>、MIT。BVCC（英語）で学習。日本語にもある程度は効くと報告されているが、絶対値は当てにならない。
- **UTMOSv2**：<https://github.com/sarulab-speech/UTMOSv2>、コードは MIT。学習データは BVCC、Blizzard、SOMOS（**CC BY-NC-SA**）、Sarulab data で、**ほぼ英語**。
  外国語訛りのある日英音声では、人の評価との相関が 0.07〜0.34 と低いという報告がある（arXiv:2610.13175）。**比較は同じ条件どうしの相対比較に限る。**
- **PASQA**（LY Corporation、INTERSPEECH 2026）：**日本語合成音声のピッチアクセントの正しさ**に注目した SSL ベースの MOS 予測器。Apache-2.0。
  <https://huggingface.co/litagin/PASQA_duplicated>（元は `ly-corporation/PASQA`）。学習データの詳細は未確認。**日本語のアクセントを自動で測る、現時点で唯一の候補。**
- SpeechMOS（<https://github.com/tarepan/SpeechMOS>、MIT）を使うと、UTMOS22 を pip で手軽に呼べる。
- 結論：CER（かな）＋UTMOS（相対比較）＋PASQA（アクセント）を併用し、最後は少人数の聴取で確かめる。sanoTTS-jp の「教師の 64%」も予測器による値で、人の評価ではない。

---

## 5. 軽量ボコーダ

| 方式 | パラメータ | 計算量の目安 | ライセンス | メモ |
|---|---|---|---|---|
| WORLD | 0（DSP） | 非常に軽い | Modified BSD（<https://github.com/mmorise/World>） | F0、スペクトル包絡、非周期性。品質はニューラルに劣る。MCU に向く |
| LPCNet | 約 1.8M（GRU 384、疎） | 約 3 GFLOPS | BSD-3（<https://github.com/xiph/LPCNet>） | サンプル単位の自己回帰で、遅い |
| **FARGAN**（Opus 1.5） | **0.82M** | **0.6 GFLOPS** | BSD-3（Opus。<https://github.com/xiph/opus>/dnn） | フレーム単位の自己回帰＋ピッチ予測。LPCNet の 1/5。C 実装あり。arXiv:2405.21069 |
| DDSP（Meta の音声版） | 小さい | **15 MFLOPS**、RTF 0.003 | ― | arXiv:2401.10460。magenta/ddsp は Apache-2.0 |
| NSF（hn-sinc など） | 約 1M 前後 | 中 | BSD-3（nii-yamagishilab） | F0 からソース・フィルタを作る。ピッチ制御に強い |
| HiFi-GAN V1 / V2 / V3 | 13.8M / 0.93M / 1.46M | V1 は 28 GMAC/s | MIT（jik876） | V2 が軽量版の定番 |
| iSTFTNet / MS-iSTFTNet | 13.7M / 12.3M | 25.9 / 8.4 GMAC/s | 公式なし（rishikksh20 版は Apache-2.0） | MB-iSTFT-VITS（Apache-2.0）が piper-plus の源流 |
| Vocos / MS-Vocos | 13.5M | 1.35 GMAC/s（PyTorch） | MIT（gemelo-ai） | 計算は軽いが、パラメータは多い |
| **Wavehax / MS-Wavehax** | **0.62M / 0.33M** | 1.79 / 1.58 GMAC/s | **LICENSE ファイル無し**（chomeyama/wavehax） | 2D 畳み込み＋調波 prior。エイリアシングが起きない。arXiv:2411.06807 |
| sanoTTS-jp の iSTFT Decoder | **0.33M**（int8） | ESP32-S3 で実時間 | 重みは制限付き | 潜在 40 次元から直接波形を作る（mel を経由しない） |
| 参考：Spiking Vocos、WaveNeXt 2、RNDVoC-UltraLite | ― | ― | ― | arXiv:2509.13049 / 2605.25506 / 2507.20731 |

- パラメータと MAC の数値は、MS-* を比べた論文 arXiv:2506.03554 の Table 1（音声 1 秒あたり）による。
- Darian（約 100 KB）の日本語版で現実的な順に並べると次のとおり。
  1. 音響モデルと結合した小さな iSTFT デコーダ（sanoTTS 方式、0.3M 程度。ただし int8 でも約 330 KB で、予算を超える）
  2. DDSP / NSF 系のソース・フィルタ（F0 を明示的に扱えるので、アクセントとの相性が良い）
  3. WORLD（パラメータ 0。品質は落ちるが、100 KB の予算を守れる）
  - Wavehax はライセンスが無いので、コードを取り込めない（論文の再実装なら可）。

---

## 6. 出典（主なもの）

- pyopenjtalk-plus：<https://pypi.org/project/pyopenjtalk-plus/>、本家：<https://github.com/r9y9/pyopenjtalk>
- Open JTalk：<https://open-jtalk.sourceforge.net/>、辞書：<https://github.com/r9y9/open_jtalk/releases/tag/v1.11.1>
- ESPnet の prosody：<https://github.com/espnet/espnet/blob/master/espnet2/text/phoneme_tokenizer.py>
- piper-plus：<https://github.com/ayutaz/piper-plus>（`docs/api-reference/phoneme-mapping.md`）
- sanoTTS-jp：<https://github.com/ayutaz/sanoTTS-jp>（README、`LICENSE-MODEL.md`）
- Mecari：<https://github.com/google/mecari>、jpreprocess：<https://github.com/jpreprocess/jpreprocess>
- JSUT：<https://sites.google.com/site/shinnosuketakamichi/publication/jsut>、jsut-label：<https://github.com/sarulab-speech/jsut-label>
- JVS：<https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus>
- ITA：<https://github.com/mmorise/ita-corpus>、つくよみちゃん：<https://tyc.rei-yumesaki.net/material/corpus/>
- UTMOSv2：<https://github.com/sarulab-speech/UTMOSv2>、PASQA：<https://huggingface.co/litagin/PASQA_duplicated>
- ボコーダの比較：<https://arxiv.org/abs/2506.03554>、FARGAN：<https://arxiv.org/abs/2405.21069>、Wavehax：<https://arxiv.org/abs/2411.06807>
