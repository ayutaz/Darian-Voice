# Darian-Voice-jp のアーキテクチャ

この文書は、英語版 Darian（約 100 KB の英語 TTS）と、その日本語拡張 Darian-Voice-jp の構成を図と表でまとめる。
各部の根拠と細部は次の文書に分けて書いた。

- [upstream-analysis.md](upstream-analysis.md)：英語版のデータの流れ、テンソルの形、学習、量子化、ファイル形式を、`file:line` の根拠付きで解析したもの。
- [japanese-design.md](japanese-design.md)：日本語フロントエンド、ID 配置、アクセントの扱い、36 次元特徴の設計判断。
- [licenses.md](licenses.md)：コード、重み、辞書、コーパス、評価モデルのライセンス。

表記の約束：「確認済み」は、この作業ツリー（branch `feature/japanese-support`、HEAD `0dc2e9b` と未コミットの変更）のコードや実行結果で確かめた事実。
「推測」「未計測」は、確かめていない見込み。行番号は、この文書を書いた時点の作業ツリーのもの。

---

## 1. 全体の流れ（推論）

```mermaid
flowchart LR
    T["テキスト"] --> F["フロントエンド<br/>(英語: darian/say.py + .lex 発音モデル<br/>日本語: darian_jp/frontend)"]
    F -->|"tokens (ID 0-75)<br/>stress (0-2)<br/>features (N x 36)"| R["Reader<br/>darian/reader.py"]
    S["style ID + profile 5 次元"] --> R
    R -->|"フレーム列 T x 85<br/>(80 mel + 5 韻律)<br/>1 フレーム = 256 サンプル"| V["Vocoder (Filters)<br/>darian/vocoder.py"]
    V --> W["24 kHz モノラル波形"]
```

- 確認済み：サンプリング周波数 `RATE = 24000`、フレーム長 `HOP = 256`、帯域数 `BANDS = 80`（darian/features.py:8-10）。
- 確認済み：Reader の入力は phone 埋め込み 76 語彙、stress 埋め込み 3 値、`NFEAT` 次元の特徴、style 埋め込み、5 次元の profile（darian/reader.py:61-65）。
- 確認済み：Reader の出力は 80 次元のスペクトル（darian/reader.py:79）と 5 次元の韻律（darian/reader.py:75）を連結したもの（darian/reader.py:131）。Vocoder は先頭 85 次元を条件に使う（darian/vocoder.py:147）。
- 英語と日本語で変わるのはフロントエンドだけで、Reader と Vocoder のクラスは同じ（日本語の推論も `make_reader` / `make_vocoder` をそのまま使う。darian_jp/inference/voice.py:18-22）。

---

## 2. Reader の内部

```mermaid
flowchart TB
    subgraph TOK["トークン単位 (長さ N)"]
        E1["phone 埋め込み (76, c)"] --> SUM(("+"))
        E2["stress 埋め込み (3, c) x 0.31"] --> SUM
        E3["info: Linear(36 -> c)"] --> SUM
        E4["style 埋め込み x 0.21<br/>+ profile Linear(5 -> c) x 0.47"] --> SUM
        SUM --> ENC["encode: Mixer x layers<br/>(第 1, 3 層の後に Attn 4 head)"]
        ENC --> POST["LayerNorm"]
        POST --> DUR["duration: Linear-SiLU-Linear -> 2<br/>(log 長さ, ポーズ)"]
    end
    DUR --> LEN["lengths(): 長さを整数フレームへ<br/>音素 2-60, ポーズ 1-90 フレーム"]
    LEN --> EXP["expand: トークンをフレームへ複製<br/>+ time(8 次元の位置特徴)"]
    POST --> EXP
    subgraph FRM["フレーム単位 (長さ T)"]
        EXP --> BEF["before: 拡張畳み込み Mixer x3"]
        BEF --> PROS["prosody: LayerNorm + Linear -> 5<br/>(0 番 = log F0 を平滑化)"]
        PROS --> PC["pcond: Linear(5 -> c)<br/>f0code: 13 倍音の cos/sin -> c"]
        BEF --> ADD(("+"))
        PC --> ADD
        ADD --> AFT["after: Mixer x5"]
        AFT --> OUT["out: LayerNorm + Linear -> 80<br/>+ 0.54 x 韻律 4 番"]
    end
    OUT --> CAT["連結: 80 mel + 5 韻律 = 85"]
    PROS --> CAT
```

- 確認済み：構造は darian/reader.py:57-133。`lengths()` の範囲は darian/reader.py:153-162（ID が 17 以上なら音素として 2〜60 フレーム、17 未満はポーズ予測が正のときだけ 1〜90 フレーム、文頭 16、文末 20 フレームに固定）。
- 確認済み：英語用の推論時の補正（`ending`、`phrases`、`expression`、`timing`、`onset`、`inflect`、`emphasize`、`nasal`）は `Reader.inference` の引数で切り替わる（darian/reader.py:164-237）。日本語の `JapaneseVoice.synthesize` はこれらを渡さない（darian_jp/inference/voice.py:99-110）ので、英語の規則は効かない。
- 確認済み：モデルの大きさは `make_reader(method=...)` と `c` で決まる。TRAINING.md の表では Clear が `plain`/96、Nano が `fold`/48、Pico が `fold`/32。`fold` は層の間で射影の重みを共有する（TRAINING.md:8-14）。

## 3. Vocoder の内部

```mermaid
flowchart TB
    C["条件 T x 85<br/>(80 mel + 5 韻律)"] --> PRE["pre: Linear(85 -> c)"]
    PRE --> TMP["temporal: Mixer x depth + LayerNorm"]
    TMP --> UP["expand: 1 フレームを HOP/hop = 2 サブフレームへ"]
    UP --> FINE["fine: Mixer x sub + LayerNorm"]
    FINE --> PROJ["proj -> 2 x 257 + 128<br/>(mag, angle, ratio 64, air 64)"]
    C --> ENV["mel -> 線形 257 bin へ展開 (base)<br/>+ mag 補正 = 対数振幅包絡 env"]
    PROJ --> ENV
    ENV --> CEP["実ケプストラム + lifter<br/>-> 最小位相 psi (+ angle x 1.5)"]
    CEP --> RESP["応答 H = exp(env) * e^(i psi)"]
    C --> F0["F0 = exp(韻律 0 番)<br/>(exp 4.0 から 6.25 の範囲に制限)"]
    F0 --> CAR["調波キャリア (sinc パルス列)<br/>-> STFT (n=512, hop=128)"]
    N["ガウス雑音"] --> NS["雑音 STFT x sigmoid(-r) x exp(air)"]
    PROJ --> MIX["有声度 r = ratio + bias(韻律 2 番, 周波数)"]
    MIX --> CAR2["キャリア x sigmoid(r)"]
    CAR --> CAR2
    MIX --> NS
    CAR2 --> Z(("+"))
    NS --> Z
    Z --> FILT["H x 励振"]
    RESP --> FILT
    FILT --> OLA["iFFT -> Hann 窓 -> overlap-add (hop 128)"]
    OLA --> WAV["24 kHz 波形"]
```

- 確認済み：`Filters` の既定は `n=512, hop=128`（darian/vocoder.py:114）。特徴抽出は `n=1024, hop=256`、80 帯域、`fmin=25`、`fmax=11600`（darian/features.py:14, 35, 40）。Vocoder の内部窓と、Reader が予測する特徴の窓は別物。
- 確認済み：処理は darian/vocoder.py:154-185。ケプストラムに lifter をかけて最小位相を作る（darian/vocoder.py:166-168）。調波は `carriers()`（darian/vocoder.py:35-45）、`cycle=True` のモデルだけパルス合成 `pulses()` を使う（darian/vocoder.py:178-179）。
- 確認済み：モデルの種類（darian/vocoder.py:188-197）

| 名前 | c | depth | sub | 使う声 |
| --- | ---: | ---: | ---: | --- |
| `base` | 64 | 2 | 1 | Clear |
| `micro` | 32 | 2 | 1 | Nano |
| `nano` | 16 | 2 | 1 | Pico |
| `filters` | 96 | 4 | 2 | （既定値。リリースの声では使わない） |

---

## 4. 学習パイプライン

英語版の手順は TRAINING.md に、日本語版の同じ手順は `configs/ja/clear.yaml`、`nano.yaml`、`pico.yaml` にある。
日本語版は `darian_jp/training/pipeline.py` が依存順にステージを実行する。

```mermaid
flowchart TB
    subgraph PREP["データ準備"]
        M["manifest.jsonl + 音声"] --> P["prepare<br/>英語: darian.prepare<br/>日本語: darian_jp.data.prepare"]
    end
    P --> AL["aligner: darian.train_aligner<br/>CTC 認識器 (--steps 14000)"]
    AL --> A["align: darian.align --sharpen<br/>単調なピーク + 境界の補正 -> 音素長"]
    subgraph CLEAR["Clear (教師)"]
        A --> R1["r1: train_reader<br/>steps 66000 / until 12000"]
        R1 --> R2["r2: steps 50000 / until 20000"]
        R2 --> R3["r3: steps 6220 / until 1000<br/>--dynamics 0.37"]
        R2 --> MIX["mix: 層ごとに r2 と r3 を線形補間<br/>duration .65, prosody .55, before .19, pcond .15, 他 .05"]
        R3 --> MIX
        A --> V1["v1: train_vocoder base<br/>steps 34000"]
        V1 --> V2["v2: + 波形 critic<br/>until 3600"]
        V2 --> V3["v3: + 位相 critic<br/>until 3600"]
    end
    subgraph SMALL["Nano / Pico (生徒)"]
        MIX --> NE["Nano: nr (fold 48) + nv1/nv2 (micro)<br/>-> train_echo で同時に蒸留<br/>until 25000"]
        V3 --> NE
        MIX --> PE["Pico: train_echo (nano, c 32)<br/>ランダム初期値から蒸留<br/>until 35000"]
        V3 --> PE
    end
    subgraph EXPORT["書き出し"]
        X1["takes / breath (任意)"] -.-> PK
        MIX --> PK["pack --bits 5<br/>(Nano と Pico は --calibrate)"]
        V3 --> PK
        PE --> PK
        NE --> PK
        PK --> BAL["balance: 最終層でスペクトルの<br/>平均と共分散を補正 (Clear, Pico)"]
        BAL --> PK2["pack --bits 5 -> 最終 .bin"]
    end
```

- 確認済み：ステップ数と補間の比率は TRAINING.md:53-159 と darian_jp/training/stages.py:9 による。日本語の YAML は同じ数値を使う（configs/ja/clear.yaml:13-53、configs/ja/pico.yaml）。
- `--steps` は学習率スケジュールの長さ、`--until` は止めるステップ（TRAINING.md:72-73）。たとえば r1 は 66000 ステップのコサイン減衰を想定しつつ、12000 で止めてその EMA を r2 の初期値にする。
- 確認済み：日本語の Clear パイプラインは、評価用に `reconstruct`（v3 で正解特徴から再合成）と `samples_fp32`、`samples_5bit` を足している（configs/ja/clear.yaml:55-83）。
- 確認済み：日本語の YAML は `takes` と `breath` を計算しない（configs/ja/*.yaml に該当ステージが無い）。そのため書き出した声には `takes.weight`（26×16）と `breath.weight`（7×70）の 906 パラメータが無い（§5 の表）。
- 確認済み：元の trainer は CPU 専用で、`--threads` の既定は 1（upstream `757bff9` の darian/trainer.py:169、`torch.set_num_threads(args.threads)` は同 51 行）。GPU 対応のコミット（`dea9d5a`）で `--device`（既定 `cpu`）が加わり、日本語の YAML は `device: ${DARIAN_DEVICE:-cuda}`、`threads: 4` を前提にしている（configs/ja/clear.yaml:8-9）。詳細は [gpu-training.md](gpu-training.md)。

---

## 5. 日本語拡張の層構造

```mermaid
flowchart TB
    subgraph JP["darian_jp (新規)"]
        FE["frontend/<br/>normalize.py: 正規化と文分割<br/>g2p.py: pyopenjtalk-plus -> 韻律記号列<br/>prosody.py: 記号列 -> tokens, stress, 36 次元<br/>phonemes.py: ID 表<br/>features.py: record_descriptors()"]
        DATA["data/<br/>corpus.py: JSUT 読み込み<br/>prepare.py: 音声変換, 特徴抽出, split"]
        TR["training/<br/>pipeline.py: YAML のステージを依存順に実行<br/>stages.py: mix, export, balance, synthesize, reconstruct"]
        INF["inference/voice.py: JapaneseVoice"]
        EV["evaluation/: CER (ASR), 音響指標, 比較ページ"]
        CLI["prepare / train / infer / export / status / cost / benchmark / g2p"]
    end
    subgraph CORE["darian (英語版コア)"]
        LANG["languages.py (新規)<br/>lang で features() と text_key() を振り分け"]
        RD["reader.py / vocoder.py / features.py"]
        TRN["train_aligner / align / train_reader /<br/>train_vocoder / train_echo / pack / balance"]
        DS["dataset.py / prepare.py"]
    end
    EXT["pyopenjtalk-plus (Open JTalk + 辞書 103 MB)"]
    FE --> EXT
    DATA --> FE
    DATA -->|"darian.features.extract"| RD
    TR -->|"python -m darian.*"| TRN
    TRN --> DS
    DS --> LANG
    LANG -->|"lang == ja"| FE
    INF --> FE
    INF --> RD
    CLI --> DATA
    CLI --> TR
    CLI --> INF
```

### 英語版コアへの変更（重要：「languages.py 以外は無変更」ではない）

upstream リリース `757bff9` から HEAD `0dc2e9b` までの変更（`git diff --stat 757bff9 HEAD -- darian/`）のうち、言語に関わるものは次のとおり。どれも `lang` が無いレコード（英語）では元の動作になる。

| ファイル | 変更 |
| --- | --- |
| darian/languages.py | 新規。`features(record)` と `text_key(record)` を `lang` で振り分ける（darian/languages.py:27-42） |
| darian/dataset.py | `descriptors(ids, stress)` を `features(d)` に置き換え |
| darian/train_echo.py | 同上（教師の入力を作る `prompts()`） |
| darian/pack.py | 同上（`--calibrate` の活性化計算 `activations()`） |
| darian/prepare.py | 分割の重複検査のキーを `text_key(d)` に置き換え |
| darian/train_aligner.py | `coarse(ids, lang)`：英語以外は `id - 16`（ID 17 以上だけ）を CTC のラベルにする |
| darian/align.py | `coarse()` に `lang` を渡す |

言語と関係の無い変更（GPU 対応。コミット `dea9d5a` ほか）：darian/trainer.py（`--device` 既定 `cpu`、`--amp` など。`--threads` の既定は 1 のまま。darian/trainer.py:304, 310）、train_*.py、critic.py、dynamics.py、joint.py、vocoder.py（`@exact` で DSP 部を高精度に固定）、新規の darian/monitor.py、darian/precision.py。

未コミット（作業ツリー、別担当が進行中で未検証）：日本語の C++ 版。darian/speech.h、native.py、native.cc の変更と、新規の darian/japanese.h、japanese_cli.h、darian_c.h、darian_c.cc。この文書の C++ に関する記述は upstream の C++ を対象にしている。

注意：darian/dynamics.py:48 の `!= 36` は英語の R（ID 36）を子音の重みから外す例外だが、日本語の ID 36 は ry なので、日本語で `--articulation` を使うと ry だけが子音として扱われない（[japanese-design.md](japanese-design.md)）。

### 日本語のデータの流れ（学習時）

```mermaid
sequenceDiagram
    participant C as corpus.py (JSUT)
    participant P as data/prepare.py
    participant G as frontend/g2p.py
    participant E as prosody.encode
    participant D as darian.dataset
    participant L as darian.languages
    C->>P: (i, text, 音声パス)
    P->>G: g2p(text)
    G-->>P: 韻律記号列 (g2p.json にキャッシュ)
    P->>E: record(symbols, fset)
    E-->>P: lang=ja, symbols, fset, tokens, stress
    P->>P: 24 kHz FLAC へ変換, darian.features.extract
    P-->>D: manifest.jsonl, texts.json, 特徴 .npy
    D->>L: features(record)
    L->>E: record_descriptors(record) (tokens/stress の一致を検査)
    E-->>D: N x 36 特徴
```

- 確認済み：日本語のレコードは `lang="ja"`、`symbols`、`fset`、`tokens`、`stress` を持つ（darian_jp/frontend/features.py:20-23）。
- 確認済み：`record_descriptors` は記号列から特徴を作り直し、保存済みの `tokens`/`stress` と食い違えば例外を投げる（darian_jp/frontend/features.py:13-17）。
- 確認済み：日本語の準備は `darian.prepare` を通らない。`darian_jp/data/prepare.py` が manifest を自分で書き、音響特徴は `darian.features.extract` で作る（darian_jp/data/prepare.py:80-96）。

---

## 6. 大きさ

### 6.1 英語版（確認済み）

`darian.pack.unpack` で復元してパラメータを数えた。.bin は 5 bit のブロック量子化（64 重みごとに 16 bit のスケール）。

| 声 | Reader | Vocoder | 発音モデル | 合計 | .bin | 発音ファイル | ネイティブ実行ファイル（macOS arm64） |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Pico | 45,009 | 16,498 | 31,580 | **93,087** | **49,922 B** | compact.lex 81,592 B | 567,304 B |
| Nano | 90,441 | 39,522 | 31,580 | **161,543** | **98,761 B** | english.lex 368,502 B | 996,616 B |
| Clear | 617,745 | 107,074 | 31,580 | **756,399** | **503,368 B** | english.lex 368,502 B | 1,624,072 B |

- Reader の数には `takes.weight` と `breath.weight`（合わせて 906）が入っている。
- 合計の定義は README と同じ（reader + vocoder + 発音モデル。README.md:5-13）。
- ネイティブ実行ファイルは重みと辞書を埋め込んだもの（artifacts/baseline/english/native/bin/、Apple clang 17 でビルド）。
- 実行時メモリ：README では Pico の C++ 版のピークが 1.88 MiB（Linux, AMD EPYC）。macOS の再計測では Pico 1.92 MiB、Nano 2.56 MiB、Clear 3.45 MiB（artifacts/baseline/english/report.md）。

### 6.2 日本語版（smoke の値。学習していない重み）

`runs/smoke_local/` の smoke 実行で書き出した .bin を、英語と同じ方法で数えた。**重みは学習していないので、音質の評価には使えない。大きさだけが意味を持つ。**

| 声 | Reader | Vocoder | 合計 | .bin |
| --- | ---: | ---: | ---: | ---: |
| Pico-JP | 44,103 | 16,498 | **60,601** | **48,143 B** |
| Nano-JP | 89,535 | 39,522 | **129,057** | **96,982 B** |
| Clear-JP | 616,839 | 107,074 | **723,913** | **501,589 B** |

- Reader が英語より 906 少ないのは、`takes`/`breath` を計算していないため（§4）。モデルの形（76 語彙、36 次元、`STYLES` 11 個）は英語と同じ。
- profile は `neutral` の 1 つだけが入る（JSUT にスタイルのラベルが無いため）。英語の .bin は 11 スタイル分を持つ。
- 発音モデルは要らない。日本語の G2P は Open JTalk（pyopenjtalk-plus）が行う。

### 6.3 配置に要るものの内訳

| 部品 | 英語 Pico | 日本語 Pico-JP（Python） | 日本語 Pico-JP（音素入力の端末、構想） |
| --- | --- | --- | --- |
| Reader | 45,009 パラメータ | 44,103 パラメータ | 同左 |
| Vocoder | 16,498 パラメータ | 16,498 パラメータ | 同左 |
| 声ファイル（.bin） | 49,922 B | 48,143 B | 同左 |
| G2P モデル | 31,580 パラメータ（.lex に同梱） | なし（規則と辞書） | なし |
| 辞書 | compact.lex 81,592 B | `sys.dic` 103,305,451 B（＋ `matrix.bin` 3,792,262 B、`char.bin` 262,496 B） | 不要（かな＋アクセント記号、または音素列を入力） |
| エンジン | C++ 実行ファイル 567,304 B（重みと辞書込み） | Python + PyTorch + pyopenjtalk-plus（`openjtalk` 拡張 5,308,016 B） | upstream の C++ は英語専用（36 次元特徴と強勢の規則が英語用に固定）。日本語の C++ 版は作業ツリーで別担当が作成中（未コミット・未検証） |
| 実行時メモリ | 1.92 MiB（C++、macOS） | 約 420 MB（Python プロセスのピーク RSS、下記） | 未計測 |
| 配布の合計 | 約 0.57 MB（単体の実行ファイル） | 約 120 MB（pyopenjtalk パッケージ全体 119,718,067 B）＋ PyTorch | 推測：英語のエンジンと同程度（辞書が無いので 0.6 MB 未満の見込み） |

- 確認済み：辞書の大きさは `.venv` に入っている pyopenjtalk-plus 0.4.1.post10 の `pyopenjtalk/dictionary/` を実測した。`darian_jp.benchmark` の `dictionary_bytes` は `*.dic` の合計で 103,311,141 B（`sys.dic` と `unk.dic`）。
- 確認済み：`python -m darian_jp.benchmark --model runs/smoke_local/pico_export/pico-jp.bin --repeats 1` を Apple M4 Max（1 スレッド）で実行すると、ピーク RSS は 419.7 MB、`--phonemes` でも 397.4 MB だった。
  大半は PyTorch と Python 本体で、音素入力でもベンチマークが入力を作るときに G2P を呼ぶので辞書は読み込まれる。英語の Python 版も同じ桁になるはず（推測。英語の Python 版の RSS は計測していない）。
- 同じ実行でのステージ別の平均時間は、フロントエンド 0.37 ms、Reader 2.29 ms、Vocoder 5.48 ms（1 文あたり）。ただし学習していない重みなので、音素の長さが実際と違い、Vocoder の時間は参考にとどまる。
- 端末向け（ESP32 / WASM）の構想：音素列か「かな＋アクセント記号」を入力にすれば辞書が要らない（[japanese-design.md](japanese-design.md)）。コミット済みの範囲では日本語のネイティブ版は無い（darian_jp/benchmark.py:91 の注記も Python 版だけを測ると書いている）。日本語の C++ 版は作業ツリーで作成中で、大きさと速度はまだ測っていない。

---

## 7. 軽量ボコーダの代替案（調査メモ）

Darian の Vocoder は、mel から最小位相のフィルタを作り、調波キャリアと雑音を混ぜるソース・フィルタ型で、Pico では 16,498 パラメータしかない。
日本語版でも同じ Vocoder をそのまま使う。次の表は、置き換えを考えたときの比較で、2026-12-16 の調査による（一次資料のリンクを付けた。数値は未検証のものを含む）。

| 方式 | パラメータ | 計算量の目安 | ライセンス | メモ |
|---|---|---|---|---|
| WORLD | 0（DSP） | 非常に軽い | Modified BSD（<https://github.com/mmorise/World>） | F0、スペクトル包絡、非周期性。品質はニューラルに劣る。MCU に向く |
| LPCNet | 約 1.8M（GRU 384、疎） | 約 3 GFLOPS | BSD-3（<https://github.com/xiph/LPCNet>） | サンプル単位の自己回帰で遅い |
| FARGAN（Opus 1.5） | 0.82M | 0.6 GFLOPS | BSD-3（Opus。<https://github.com/xiph/opus> の dnn） | フレーム単位の自己回帰＋ピッチ予測。LPCNet の 1/5。C 実装あり。arXiv:2405.21069 |
| DDSP（Meta の音声版） | 小さい | 15 MFLOPS、RTF 0.003 | ― | arXiv:2401.10460。magenta/ddsp は Apache-2.0 |
| NSF（hn-sinc など） | 約 1M | 中 | BSD-3（nii-yamagishilab） | F0 からソース・フィルタを作る。ピッチ制御に強い |
| HiFi-GAN V1 / V2 / V3 | 13.8M / 0.93M / 1.46M | V1 は 28 GMAC/s | MIT（jik876） | V2 が軽量版の定番 |
| iSTFTNet / MS-iSTFTNet | 13.7M / 12.3M | 25.9 / 8.4 GMAC/s | 公式なし（rishikksh20 版は Apache-2.0） | MB-iSTFT-VITS（Apache-2.0）が piper-plus の源流 |
| Vocos / MS-Vocos | 13.5M | 1.35 GMAC/s（PyTorch） | MIT（gemelo-ai） | 計算は軽いがパラメータは多い |
| Wavehax / MS-Wavehax | 0.62M / 0.33M | 1.79 / 1.58 GMAC/s | LICENSE ファイル無し（chomeyama/wavehax） | 2D 畳み込み＋調波 prior。エイリアシングが起きない。arXiv:2411.06807 |
| sanoTTS-jp の iSTFT Decoder | 0.33M（int8） | ESP32-S3 で実時間 | 重みは制限付き | 潜在 40 次元から直接波形を作る（mel を経由しない） |
| 参考：Spiking Vocos、WaveNeXt 2、RNDVoC-UltraLite | ― | ― | ― | arXiv:2509.13049 / 2605.25506 / 2507.20731 |

- パラメータと MAC の数値は、MS-* を比べた論文 arXiv:2506.03554 の Table 1（音声 1 秒あたり）による。
- 約 100 KB の予算で現実的な順：(1) 音響モデルと結合した小さな iSTFT デコーダ（sanoTTS 方式。ただし 0.3M は int8 でも約 330 KB で予算を超える）、(2) DDSP / NSF 系のソース・フィルタ（F0 を明示的に扱うのでアクセントと相性が良い）、(3) WORLD（パラメータ 0、品質は落ちる）。
- Darian の Vocoder はすでに (2) の系統で、しかも予算内に収まっている。日本語版でまず置き換える理由は無い（判断。日本語での音質は学習後に確かめる）。
- Wavehax はライセンスが無いので、コードを取り込めない（論文からの再実装なら可）。
