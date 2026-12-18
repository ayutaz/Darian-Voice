# ライセンスと利用条件

Darian-Voice-jp に関わるコード、重み、辞書、コーパス、評価モデルのライセンスと利用条件をまとめる。
調査日は 2026-12-16。規約の要約は一次資料（配布物の LICENSE / COPYING、PyPI のメタデータ、コーパスの配布ページ）による。
**これは法的助言ではない。** 公開や商用利用の前には、原文を読み、必要なら権利者に問い合わせること。

表記の約束

- 「確認済み」：このリポジトリか `.venv` に入っている配布物の LICENSE ファイルで確かめた。
- 「配布ページで確認」：Web の配布ページや規約で確かめた（調査メモの時点）。
- **「不明」：規約に書いていない、または確かめられなかった。不明な点は「公開してよい」とみなさない。**

---

## 0. 結論

1. **コード**は MIT のまま配る。英語版の元の著作権表示（`Copyright (c) 2026 Austin Way`）は消さない。
2. **英語版の重み**（`darian/weights/*.bin`、`.lex` の発音モデル）は MIT。`.lex` の辞書の見出しには CMUdict のライセンスがかかる。
3. **日本語のフロントエンド**（pyopenjtalk-plus、Open JTalk、NAIST-JDIC 系の辞書）は、いずれも MIT または BSD 系で、商用でも使える。再配布するときは著作権表示が要る。
4. **JSUT / JVS の音声で学習した重みは、MIT としても商用としても公開しない。** コーパスの規約は研究・非商用・個人利用に限っており、学習済みモデルの公開については何も書いていない。公開や商用利用には、権利者（東京大学 TLO／高道 慎之介 氏）の許諾が要る。
5. JSUT basic5000 で学習した声（`clear`、`clear_label`、`clear_mecari` と、その Nano・Pico）は、**どれも公開できないものとして扱う。**
6. **公開を目指す声は `*_irodori`**（2026-12-18 から）。Common Voice の日本語の文（CC0 1.0）を、Irodori-TTS v5-Small（MIT）で作った架空の声に読ませた合成コーパスだけで学習する。JSUT の音声もラベルも使わない。詳しくは §4.6。公開する前に §6 のチェックリストを通し、利用者の明示的な承認を得る。

---

## 1. コードと英語版の重み

| 対象 | ライセンス | 根拠 | 義務 |
| --- | --- | --- | --- |
| `darian/` のコード | MIT | LICENSE（`Copyright (c) 2026 Austin Way`）、pyproject.toml の `license = "MIT"` | 著作権表示と許諾表示を残す |
| `darian/weights/pico.bin`、`nano.bin`、`clear.bin` | MIT | README.md:100「The MIT license applies to the code and the model weights.」 | 同上 |
| `.lex` の発音モデル（31,580 パラメータ） | MIT | 同上（重みの一部） | 同上 |
| `.lex` の辞書の見出し | CMUdict ライセンス（BSD 2 条項に近い） | README.md:101、darian/weights/CMUDICT-LICENSE（`Copyright (C) 1993-2015 Carnegie Mellon University`） | ソースとバイナリの再配布で著作権表示を残す |
| `darian_jp/`、`configs/ja/`、`docs/` などの追加分 | MIT（リポジトリ全体のライセンスに従う） | pyproject.toml の `license = "MIT"`、`license-files` | 確認済み：追加分に別のライセンス表示は無い |

- 方針：LICENSE ファイルは書き換えない。日本語版の作者の著作権表示を足すときは、元の行の**下に追記**する（元の行を消したり置き換えたりしない）。
- 確認済み：パッケージは `LICENSE` と `darian/weights/CMUDICT-LICENSE` を `license-files` として同梱する（pyproject.toml）。
- ネイティブ実行ファイル（`python -m darian.native`）は重みと辞書を埋め込む（README.md:48）。実行ファイルを配るときも MIT と CMUdict の表示を添える。

---

## 2. 日本語フロントエンド（G2P と辞書）

`pyproject.toml` の `ja` extra は `pyopenjtalk-plus>=0.4` と `pyyaml` を入れる。検証した版は `pyopenjtalk-plus==0.4.1.post10`。

| 対象 | ライセンス | 根拠 | 商用 | 再配布の義務 |
| --- | --- | --- | --- | --- |
| pyopenjtalk-plus（Python 部分） | MIT（`Copyright (c) 2018: Ryuichi Yamamoto`） | 確認済み：`pyopenjtalk_plus-0.4.1.post10.dist-info/licenses/LICENSE.md` | 可 | 表示を残す |
| pyopenjtalk（本家、r9y9） | MIT | 配布ページで確認（PyPI 0.4.1） | 可 | 表示を残す |
| Open JTalk 本体 | Modified BSD（`Copyright (c) 2008-2016 Nagoya Institute of Technology`） | 確認済み：`pyopenjtalk/dictionary/COPYING` 内の Open JTalk の表示 | 可 | 表示を残す。名工大の名前を宣伝に使わない |
| 辞書（NAIST-JDIC 系、`sys.dic` など） | BSD 3 条項（`Copyright (c) 2009, Nara Institute of Science and Technology`） | 確認済み：`pyopenjtalk/dictionary/COPYING` | 可 | 表示を残す |
| 辞書に取り込まれた UniDic 由来の語彙 | BSD 3 条項（`Copyright (c) 2011-2017, The UniDic Consortium`） | 確認済み：同 COPYING | 可 | 表示を残す |
| HTS 音声 "Mei"（`mei_normal.htsvoice`） | CC BY 3.0（MMDAgent Project Team、名工大） | 確認済み：`pyopenjtalk/htsvoice/LICENSE_mei_normal.htsvoice` | 可（表示） | **Darian は使わない。** wheel に同梱されているだけ |
| marine（任意の DNN アクセント推定） | Apache-2.0 | 配布ページで確認 | 可 | 使っていない（`.venv` に無い） |
| onnxruntime（任意。「何」の読み分け） | MIT | 配布ページで確認 | 可 | `.venv` に無い |

- 注意（再現性）：`.venv` には onnxruntime が無く、pyopenjtalk-plus は読み込み時に「Nani prediction will be disabled」と警告する（実行して確認）。onnxruntime の有無で「何（なに／なん）」の読みが変わりうるので、学習と推論で同じ環境にそろえる。
- 辞書を端末向けのアプリに入れて配る場合は、NAIST、UniDic Consortium、名工大の 3 つの表示を同梱する。辞書は約 103 MB あり、配布物の大きさにも響く（[architecture.md](architecture.md) §6.3）。
- 学習データとしての pyopenjtalk の出力（記号列）は、辞書の派生物とみなされる可能性がある。ただし BSD 系なので、表示さえ残せば問題になりにくい（推測）。

### 2.1 参考にしたが取り込んでいない OSS

| 対象 | ライセンス | 扱い |
| --- | --- | --- |
| ESPnet（`pyopenjtalk_g2p_prosody` の記号体系） | Apache-2.0 | 記号の体系（`^ $ ? # [ ] _`）とアルゴリズムに合わせた。darian_jp/frontend/g2p.py は同じ正規表現と分岐で書き直した再実装（ESPnet のファイルを取り込んではいない）。短い規則の再実装なので通常は問題にならないが、念のため出典として ESPnet（Apache-2.0）と Kurihara et al., IEICE 2021 を docs に明記しておく（判断） |
| piper-plus（ayutaz） | MIT | 記号体系と A1/A2/A3 特徴の考え方を参考。コードは取り込んでいない |
| sanoTTS-jp（ayutaz） | コードは MIT、**重みは別ライセンス**（LicenseRef-sanoTTS-jp-Model-1.0） | かな＋アクセント記号のテーブル方式を参考。重みは使わない |
| jpreprocess | BSD-3-Clause | 比較の候補のみ（Rust 版 Open JTalk） |
| Wavehax | **LICENSE ファイル無し** | コードは取り込めない（論文からの再実装なら可） |

---

## 2.2 G2P: Google Mecari（本線、2026-12-17 から）

| 対象 | ライセンス | 扱い |
| --- | --- | --- |
| pymecari 0.1.0（Python バインディング、`libmecari_capi` を同梱） | Apache-2.0（`pymecari-0.1.0.dist-info/licenses/LICENSE`） | `ja` extra の依存。再配布はしていない |
| Mecari 本体（Copyright Google LLC） | Apache-2.0（pymecari の METADATA による） | 同上 |
| Mecari のモデル（`models-20261212`、15〜26 MB） | Apache-2.0（google/mecari のリリース本文と README の License 節で確認、2026-12-18） | Python では初回の解析時に取得し `~/.cache/pymecari` に置く。リポジトリにも声のファイルにも含めない |
| Mecari の WebAssembly 版（`mecari_wasm_wrapper.{js,wasm}`、google.github.io/mecari の公式デモのビルド） | Apache-2.0（リポジトリの LICENSE。NOTICE ファイルは無い） | 公開ページの日本語入力用に、`mecari_prons_pitch.bin.xz` と LICENSE とともに `mecari/` に同梱して配布する（`scripts/local/fetch_mecari_web.sh` が SHA-256 を照合） |

- 配布物に Mecari を同梱するときは、google/mecari の LICENSE（Apache-2.0）を一緒に置く。公開ページでは `mecari/LICENSE` として同梱している。
- jsut-label（学習入力の人手ラベル）は CC-BY-SA 4.0。`prepare_dataset.sh` が固定したコミットから取得する。

## 3. Python の依存ライブラリ

確認済み：`.venv` の `importlib.metadata` で調べた（2026-12-16）。

| パッケージ | 版 | ライセンス | 使う場面 |
| --- | --- | --- | --- |
| torch | 2.15.0 | BSD-3 系（同梱物に Apache-2.0、MIT など） | 学習・推論 |
| numpy | 2.5.5 | BSD-3-Clause ほか | 全体 |
| soundfile | 0.14.0 | BSD-3-Clause | 音声の読み書き |
| scipy | 1.18.1 | BSD | 学習・評価 |
| pyworld | 0.3.5 | MIT（WORLD 本体は Modified BSD） | 学習（F0）・評価 |
| rapidfuzz | 3.14.7 | MIT | 学習・CER |
| PyYAML | 6.0.5 | MIT | 日本語の設定 |
| pyloudnorm | 0.2.0 | MIT | 聴取・評価 |
| matplotlib | 3.11.2 | PSF 系（matplotlib License） | 評価の図 |
| transformers | （GPU 機だけ。`.venv` には無い） | Apache-2.0 | ASR による評価 |

どれも商用で使え、強いコピーレフト（GPL）は無い。

---

## 4. 日本語コーパス

**読み方：「不明」と書いた欄は、公開も商用も「できない」ものとして扱う。**

| 項目 | JSUT 1.1 | jsut-label | JVS | ITA コーパス（文） | ITA の読み上げ音声 | つくよみちゃんコーパス |
| --- | --- | --- | --- | --- | --- | --- |
| 中身 | 女性 1 名、約 10 時間、48 kHz | basic5000 の人手の音韻・アクセントラベル | プロ 100 名、24 kHz | 424 文（文だけ） | 話者ごとの録音 | 100 文、96 kHz/24 bit |
| 音声を学習に使う | 研究・非商用（企業内を含む）・個人なら可 | ―（ラベルのみ） | 同左 | ― | 話者ごとに違う | 可 |
| 研究 | 可 | 可 | 可 | 可 | 話者ごと | 可 |
| 商用 | **要許諾**（東大 TLO／高道 氏に連絡） | CC-BY-SA の条件で可 | **要許諾**（48 kHz 版は有償） | 可 | 話者ごと | 可（クレジット必須） |
| 学習済みモデルの公開 | **不明（規約に記載なし）→ 公開しない** | ― | **不明 → 公開しない** | 制限なし | **不明（話者ごと）→ 確かめるまで公開しない** | 可（ソフトウェア扱い。規約の遵守を利用者に伝える義務） |
| コーパスの再配布 | **不可**（ブログ等で約 100 ファイルまでは可） | CC-BY-SA の条件で可 | **不可**（約 10 ファイルまでは可） | 可 | 話者ごと | 原則不可 |
| クレジット | 論文を引用（Sonobe, Takamichi, Saruwatari, arXiv:1711.00354）。公開したら連絡を求めている | 表示と継承（SA） | 論文を引用 | 任意（DB を作ったら連絡） | 話者ごと | **必須**（書式が決まっている） |
| 話者（声の提供者）に関する条件 | 記載なし | ― | 記載なし | ― | キャラクターの利用規約あり（政治・宗教・虚偽情報などの禁止） | 出力の禁止用途あり。派生物にも伝わる |
| テキストのライセンス | 「CC-BY-SA 4.0 etc.」（Wikipedia 由来 CC-BY-SA 3.0、Tanaka コーパス CC-BY 2.0、JSUT 独自 CC-BY-SA 4.0 が混在。precedent130 は著作権フリー） | 同左を継承 | ― | パブリックドメイン（CC0 相当） | ― | 声優統計コーパス（CC BY-SA 4.0） |

### 4.1 JSUT

- 配布ページ：<https://sites.google.com/site/shinnosuketakamichi/publication/jsut>。ダウンロード <http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip>（2,688,749,844 B）。
- 音声は「学術研究、非商用研究（企業内を含む）、個人利用（ブログを含む）」に限る。商用は "We welcome your commercial use" として連絡先に問い合わせる形。**再配布は不可。**
- **学習済みの重みを公開してよいかは書いていない。** 「書いていない＝許されている」とは読まない。
- このリポジトリでの扱い
  - JSUT の音声と、そこから作った特徴量（`work/jsut/` の FLAC、`.npy`）は Git に入れない。configs/ja/jsut.yaml:2-3 にも同じ注意がある。
  - JSUT で学習した `.bin` と `.pt` は、**MIT としても、商用としても公開しない**。研究目的で人に渡すときも、JSUT の規約に従う旨と、商用に使えない旨を明記する。
  - 合成音声のサンプルを Web に出すことも、モデルの公開に近い行為とみなし、許諾を得るまで控える（判断。規約は合成音声について何も書いていない）。
  - 公開や商用利用が必要になったら、(a) 東京大学 TLO に許諾を求めるか、(b) 商用・公開を認めるコーパスで学習し直す。

### 4.2 jsut-label

- <https://github.com/sarulab-speech/jsut-label>。basic5000 だけが対象。人手の音韻・アクセントのフルコンテキストラベル、`text_kana`、`e2e_symbol` を含む。
- ライセンスは LICENCE.txt で「CC-BY-SA 4.0 etc.」（元の文のライセンスを継承）。
- **ラベルをこのリポジトリに入れると、表示と継承（SA）の義務が生じる。** MIT のリポジトリに混ぜないため、入れない。G2P のアクセント精度を測る正解データとして、手元で読むだけにする。
- OpenJTalk の形式と同一ではない（無声化母音の大文字や品詞情報が無い）ので、比べるときは変換が要る。

### 4.3 JVS

- <https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus>。規約は JSUT と同じ枠組み（研究・非商用は可、商用は要連絡、再配布不可、約 10 ファイルまでは公開可）。
- 現在のパイプラインでは使っていない。多話者化で使う場合も、JSUT と同じく重みは公開しない。

### 4.4 ITA コーパスと読み上げ音声

- 文（<https://github.com/mmorise/ita-corpus>）はパブリックドメイン。評価文や読み上げ原稿に自由に使える。
- 音声は README が「ライセンス等は制作者のサイトをご確認ください」として、録音ごとに任せている。主な録音：ITA コーパスマルチモーダルデータベース（東北ずん子・ずんだもん・東北イタコなど、SSS 合同会社）、あみたろの声素材工房、刻鳴時雨、松風、コフィン、奈落ゆい、FM44、JMS（NICT）、小林理研／リオン（emotion）など。
- 東北ずん子プロジェクトの音声は商用・非商用とも可だが、**クレジットが必須**（例「VOICEVOX:ずんだもん」）で、キャラクター共通の禁止事項がある。
- **マルチモーダル DB の規約本文は確かめられなかった**（zunko.jp の証明書エラーで取得に失敗）。**不明として扱う。**
- ITA 系の音声で学習するときは、話者ごとに「学習」「モデル公開」「出力の用途」「クレジット」を確かめ、モデルカードに書き写す。感情（style）付きのデータを探すときの第一候補でもある（emotion 100 文）。

### 4.5 つくよみちゃんコーパス（参考）

- <https://tyc.rei-yumesaki.net/material/corpus/>。個人・法人、商用・非商用を問わず使える。
- 声を出せるモデルを公開すると「ソフトウェア」扱いになり、クレジットの書式、出力の禁止用途、規約を守らせる義務の伝達が要る。
- **このコーパスで学習した重みは MIT では配れない**（sanoTTS-jp が重みのライセンスを `LICENSE-MODEL.md` に分けた理由）。

### 4.6 Irodori-TTS v5 による合成コーパス（`*_irodori`、公開候補）

| 対象 | ライセンス・条件 | 確かめ方 |
| --- | --- | --- |
| 文：Common Voice `server/data/ja/sentence-collector.txt`・`yumie-text-1.txt`（コミット `b10152c6`、sha256 は `scripts/vast/irodori/texts.py` に固定） | CC0 1.0（`server/data/LICENSE`） | 確認済み（取得した LICENSE ファイル） |
| 合成モデル：`Aratako/Irodori-TTS-v5-Small`（コード `Aratako/Irodori-TTS` cb48bd8） | MIT（Copyright (c) 2026 Aratako）。モデルカードに倫理上の制限：実在の人のなりすまし・同意のないクローン、欺く目的の合成音声を禁じる | LICENSE ファイルと Hugging Face のメタデータで確認済み。制限は配布ページで確認 |
| コーデック：`Aratako/Semantic-DACVAE-Japanese-32dim` | MIT | Hugging Face のメタデータで確認 |
| テキストエンコーダ：`sbintuitions/modernbert-ja-310m` | MIT | Hugging Face のメタデータで確認 |

- 声：Voice Design（説明文だけ）で作った架空の声 `voice_a`（「落ち着いた明るさのある 20 代の女性の声。はっきりとした発音で、聞き取りやすいナレーター風の話し方。」）。実在の人の音声は参照していない。その参照録音を使ったクローンで全文の声をそろえた（2026-12-18、利用者が 3 候補から選んだ）。
- Irodori の出力には SilentCipher の電子透かしが入る。24 kHz への変換で残るかどうかは確かめていない。
- Irodori の出力を学習に使うことを禁じる記述は、モデルカードにも LICENSE にも無い（配布ページで確認）。
- **残るリスク**：Irodori の学習に使ったコーパスの名前は公開されていない（JSUT と JVS は含まないと明記されている）。その学習データの条件が、合成音声やそれで学習した声に及ぶかどうかは確かめられない。
- 公開するときは、モデルカードに次を書く：合成音声で学習した声であること、文と合成モデルの出所とライセンス、Irodori の倫理上の制限を引き継ぐこと、上の残るリスク。

---

## 5. 評価に使うモデル

評価用のモデルは、合成音声を「測る」だけで、配布する重みには入らない。したがって配布物のライセンスには影響しない。ただし、評価結果を公表するときは、使ったモデルと版を書く。

| モデル | 用途 | ライセンス | このリポジトリでの状態 |
| --- | --- | --- | --- |
| kotoba-tech/kotoba-whisper-v2.0 | 日本語 ASR → CER | Apache-2.0 | 確認済み：既定のモデル（darian_jp/evaluation/asr.py:69） |
| openai/whisper-large-v3 | 日本語 ASR（代替） | MIT | 確認済み：代替として定義（darian_jp/evaluation/asr.py:70） |
| reazon-research/reazonspeech-k2-v2 / nemo-v2 | 日本語 ASR | Apache-2.0 | 候補のみ（未実装）。学習データ ReazonSpeech は CDLA-Sharing-1.0 に「著作権法 30 条の 4 の範囲」の条件付き（要確認） |
| UTMOS22（SpeechMOS 経由） | MOS 予測 | MIT | 候補のみ（未実装）。英語の BVCC で学習。日本語では絶対値を当てにしない |
| UTMOSv2 | MOS 予測 | コードは MIT。学習データに SOMOS（CC BY-NC-SA）を含む | 候補のみ（未実装）。重みの利用条件は学習データに引きずられる可能性がある（要確認） |
| PASQA（LY Corporation） | 日本語のピッチアクセントの正しさの予測 | Apache-2.0 | 候補のみ（未実装）。学習データの詳細は未確認 |
| pyworld（WORLD） | F0、MCD | MIT／Modified BSD | 確認済み：darian_jp/evaluation/metrics.py で使用 |

- 確認済み：MOS 予測器は実装されていない。比較ページ（darian_jp/evaluation/compare.py）は任意の数値を `metrics` として表示でき、例に `"UTMOS"` があるだけ（darian_jp/evaluation/compare.py:17）。
- 評価の注意（ライセンスではないが、結果の解釈に効く）
  - CER は「かな」で取る（darian_jp/evaluation/asr.py の `to_kana`）。漢字のまま比べると表記揺れが誤りに数えられる。
  - ASR の言語モデルは誤読を「正しく」直すことがあり、G2P の誤りを見落としやすい。アクセントの誤りは CER では見えない。
  - UTMOS 系は英語中心の学習で、外国語訛りのある音声では人の評価との相関が 0.07〜0.34 と低いという報告がある（arXiv:2610.13175）。同じ条件どうしの相対比較に限る。
  - 最後は少人数の聴取で確かめる。

---

## 6. 公開前のチェックリスト

- [ ] LICENSE の元の著作権表示（Austin Way）が残っている。
- [ ] CMUdict の表示（darian/weights/CMUDICT-LICENSE）が同梱されている。
- [ ] 日本語の辞書を同梱するなら、NAIST、UniDic Consortium、名工大（Open JTalk）の表示を同梱した。
- [ ] 公開する重みの学習データを列挙し、それぞれがモデルの公開と（必要なら）商用を明示的に許している。**JSUT / JVS は許していない（不明）ので、この時点で公開不可。**
- [ ] 学習データにクレジット義務や出力の用途制限があるなら、モデルカードとライセンスに書き写した（つくよみちゃん、ITA 系の音声）。
- [ ] コーパスの音声、特徴量、jsut-label のラベルを Git やリリースに入れていない。
- [ ] 評価結果を出すなら、ASR と MOS 予測器のモデル名と版を書いた。
