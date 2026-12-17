# Unity 連携（C ABI）

日本語ネイティブエンジン（[`native-japanese.md`](native-japanese.md)）を、C ABI（`darian/darian_c.h`）経由で Unity から使う。ファイルは `bindings/unity/` にある（使い方の要約は `bindings/unity/README.md`）。

## 1. 構成

```
Unity (C#)                                  ネイティブプラグイン（1 つの声を埋め込み）
───────────────────────────────            ─────────────────────────────────────────
DarianSpeaker (MonoBehaviour, sample)
  └ DarianVoice (IDisposable)
      ├ DarianEngineHandle (SafeHandle) ──▶ darian_create / darian_destroy
      ├ Synthesize(symbols, options)    ──▶ darian_synthesize_phonemes → float* (malloc)
      │    UTF-8 + NUL のバイト列で渡す        darian_free_audio で解放
      ├ DefaultOptions()                ──▶ darian_default_options
      ├ DarianException(status)         ──▶ darian_error_message
      └ ToAudioClip / SynthesizeClip  (UNITY_5_3_OR_NEWER のときだけ)
```

- プラグインは既存の道具で作る。`build_plugin.sh` は `python -m darian_jp.native VOICE.bin lib.a`（`voice.h` の生成と `darian_c.cc` のコンパイル）を呼び、できた静的ライブラリを共有ライブラリにリンクして `darian_*` の 6 関数だけを公開する。エンジンや `voice.h` 生成の処理は写していない。
- 入力はテキストではなく韻律記号列（`^ k o [ N n i ch i w a $`）。テキスト → 記号列（Open JTalk と辞書）はプラグインに入っていない。記号列は事前に `python -m darian_jp.g2p` で作るか、サーバ側で作って渡す。
- 実行時に読むファイルは無い（重みはコンパイル時に埋め込まれる）。

| ファイル | 役割 |
|---|---|
| `bindings/unity/build_plugin.sh` | プラグインのビルド（`TARGET` で対象を選ぶ） |
| `bindings/unity/Runtime/DarianVoice.cs` | P/Invoke ラッパー。C# 9 の範囲で書き、Unity の外（.NET、Mono）でもコンパイルできる |
| `bindings/unity/Samples/DarianSpeaker.cs` | Start で記号列を読み上げる MonoBehaviour |
| `bindings/unity/tests/Program.cs`, `DarianVoice.Tests.csproj` | dotnet のコンソール検査（NuGet パッケージ無し） |
| `bindings/unity/tests/check.py` | プラグイン・CLI をビルドし、C# の出力を CLI と Python に照合 |
| `bindings/unity/tests/unity_batch.sh`, `UnityBatch/DarianBatchCheck.cs` | Unity Editor のバッチモードでの検査 |
| `tests/integration/test_unity_plugin.py` | pytest（macOS・C++・dotnet が無ければスキップ） |

## 2. ビルド（対象ごと）

```sh
bash bindings/unity/build_plugin.sh VOICE.bin [OUT_DIR]   # 既定 OUT_DIR = work/unity/<声>/<TARGET>/
```

| `TARGET` | 出力 | このマシンでの確認 |
|---|---|---|
| `macos-arm64`（既定） | `libdarian_ja.dylib` | **動作確認済み**（.NET 10、Unity の Mono、Unity 2022.3 Editor のバッチモード） |
| `macos-x86_64` | `libdarian_ja.dylib`（Intel） | ビルドのみ（下の universal の x86_64 スライスは Rosetta 2 で動作確認） |
| `macos-universal` | arm64 + x86_64 を `lipo` でまとめた `libdarian_ja.dylib` | arm64 は Mono で動作確認。x86_64 スライスは C のホストから Rosetta 2 で実行し、arm64 と最大差 1.4e-4・相関 0.99999997（SIMD 幅の違い。`native-japanese.md` §8 と同じ） |
| `ios` | `libdarian_ja.a`（静的、arm64 デバイス、iOS 13+） | **コンパイルのみ**（Xcode の iPhoneOS 26.0 SDK）。実機・Xcode プロジェクトでのリンクは未確認 |
| `android-arm64` | `libdarian_ja.so`（arm64-v8a、API 24+、`-static-libstdc++`） | **コンパイルのみ**（NDK 28.2、`ANDROID_NDK_HOME` を指定）。6 関数の公開と依存（libc・libm・libdl だけ）を確認。実機未確認 |
| `linux-x86_64` | `libdarian_ja.so` | 未確認（Linux 上で実行する想定） |
| Windows | `darian_ja.dll` | **スクリプト無し・未確認**（下記） |

- **Unity での置き場所**: macOS は `Assets/Plugins/libdarian_ja.dylib`（Inspector で Editor と Standalone を有効にする）。iOS は `Assets/Plugins/iOS/libdarian_ja.a`（C# は `UNITY_IOS` で `DllImport("__Internal")` に切り替わる。C++ ランタイムは Xcode のリンクで入る）。Android は `Assets/Plugins/Android/libs/arm64-v8a/libdarian_ja.so`（Player 設定で ARM64 と IL2CPP）。
- **x86_64 Android / armv7**: `elf_so` に渡すターゲットを `--target=x86_64-linux-android24` や `armv7a-linux-androideabi24` に変えれば同じ手順で作れる（未確認）。
- **Windows**: `darian_c.h` に `__declspec(dllexport)` が無いので、`.def` ファイルで 6 関数を公開する。例（未確認）: Windows 上で LLVM を使い `CXX=clang++ AR=llvm-ar python -m darian_jp.native voice.bin darian.a` → `clang++ -shared -Wl,/WHOLEARCHIVE:darian.a -Wl,/DEF:darian_ja.def -o darian_ja.dll`。MSVC（cl.exe）は `darian/native.py` の GCC 形式のフラグ（`-std=c++17 -O3 -ffast-math ...`）を受け付けないので、clang か MinGW を使う。`Assets/Plugins/x86_64/darian_ja.dll` に置く。
- macOS の dylib はリンカによるアドホック署名だけ。配布する場合は署名と公証（notarization）が要る。ダウンロードしたファイルには隔離属性が付き、Gatekeeper に止められることがある。
- WebGL は未対応（日本語の WebAssembly 出力がまだ無い。`native-japanese.md` §9）。C# 側は `UNITY_WEBGL` で `__Internal` を使う形にしてある。

## 3. API（`DarianVoice.cs`、名前空間 `Darian`）

| C# | C | 説明 |
|---|---|---|
| `new DarianVoice()` | `darian_create` | 最初の呼び出しで埋め込みの声を展開（約 1 ms）。失敗しない |
| `Dispose()` | `darian_destroy` | `SafeHandle`（`DarianEngineHandle`）が呼ぶ。GC のファイナライザからでも安全 |
| `DarianVoice.DefaultOptions()` | `darian_default_options` | speed 1、pause 1、埋め込みのシード（既定 73）、FeatureSet −1（声の特徴セット） |
| `float[] Synthesize(string symbols[, SynthesisOptions])` | `darian_synthesize_phonemes` + `darian_free_audio` | 24 kHz モノラル、ピーク 0.85 に正規化。同じシードなら同じ値 |
| `DarianException.Status` / `.Message` | `darian_error_message` | −1 未知の記号、−2 640 トークン超、−3 fset 範囲外、−4 2400 フレーム（25.6 秒）超、−5 speed/pause 範囲外、−7 メモリ不足、−8 引数不正 |
| `ToAudioClip(float[])`, `SynthesizeClip(...)` | ― | `#if UNITY_5_3_OR_NEWER` の中。`AudioClip.Create(name, n, 1, 24000, false)` + `SetData` |
| `DarianNative.*` | 全関数 | 生の P/Invoke（`EntryPoint` 指定、`Cdecl`） |

マーシャリングの決め事:

- `darian_options` は `double, double, uint32_t, int` で 24 バイト（詰め物なし）。C# の `DarianNative.Options` は `LayoutKind.Sequential` で同じ順・同じ型。`darian_audio` は `IntPtr, int`（64 bit で 16 バイト）。検査プログラムが `Marshal.SizeOf` で確かめる。
- 記号列は `string` のまま渡さず、UTF-8 + NUL の `byte[]` にして渡す（Windows の Mono は `string` を ANSI コードページに変換するため。記号は ASCII だが全角空白などを受け付けるので UTF-8 を保つ）。
- エラーメッセージは静的な文字列なので、`IntPtr` で受けて UTF-8 として読み、解放しない。
- 音声バッファは `Marshal.Copy` で `float[]` に写し、`finally` で必ず `darian_free_audio` を呼ぶ。
- ネイティブ関数の引数・戻り値は `IntPtr` にし、`SafeHandle` のマーシャリングに頼らない（IL2CPP でも同じ形で動くように）。`Synthesize` は `DangerousAddRef` で、合成中にハンドルが解放されないようにしている。

## 4. メモリとスレッド

- エンジンは作業領域を静的に持つ。**1 プロセス 1 声、合成は再入不可。** ラッパーは `DarianVoice.Gate` という 1 つのロックで全ネイティブ呼び出しを直列化するので、どのスレッドから呼んでもよいが、同時に走る合成は 1 つだけ。並列に合成したい場合は別プロセスにする。
- `DarianVoice` を複数作っても同じ声を指す（参照数を数えるだけ）。
- `Synthesize` は Unity のメインスレッド以外（`Task.Run` など）で呼んでよい。`AudioClip` の作成・`AudioSource` の操作はメインスレッドで行う（サンプルの `background` を参照）。
- 1 回の合成で確保するのは、音声の長さ分の `malloc`（ネイティブ、すぐ解放）と同じ長さの `float[]`（マネージド）。2 秒の音声で約 190 KB ずつ。常駐するのはプラグインの静的領域（声の展開後の重みと作業領域。ピーク RSS は CLI で pico 4.2 MB、clear 7.6 MB：`native-japanese.md` §6）。
- Unity Editor ではネイティブライブラリはドメインの再読み込みをまたいで読み込まれたままになる。プラグイン（声）を差し替えたら Editor を再起動する。
- 1 発話 640 トークン・25.6 秒まで。長い文章は呼び出し側で文に分ける。

## 5. 検証（このマシン：Apple Silicon M4 Max、macOS、arm64）

すべて **このマシンでの測定値**。記号列は `darian_jp.g2p` で「今日はいい天気ですね。」「明日の会議は午後三時からです。」を変換したもの、シード 73。スモーク声（`runs/smoke_local/*`）は未学習に近く、音質の根拠にはならない（一致度と速度の確認用）。

### 5.1 一致度

`check.py` が、C# ラッパー経由のプラグイン出力（float）を次と比べる。

- **CLI**: 同じ声から `python -m darian_jp.native` で作った `darian-ja --raw`（int16）。
- **Python**: `JapaneseVoice` の reader とボコーダ（torch）に、エンジンと同じ雑音（xorshift + Box-Muller、位相 0.31）を入れた波形（Python 推論の決定的な部分）。あわせて `JapaneseVoice.synthesize`（torch の雑音）との log-mel 差を、Python 同士（シード違い）の差と並べる。

| 声 | 対 CLI: int16 に丸めて一致 | 対 CLI: 最大絶対差 | 対 Python（同じ雑音）: 最大絶対差 | 対 Python: 相関 | log-mel 差 / Python 同士 (dB) |
|---|---|---|---|---|---|
| pico（スモーク） | 2/2 文でバイト一致 | 1.53e-5（int16 の量子化幅） | 5.9e-4, 1.3e-3 | ≥ 0.999998 | 2.66 / 2.67, 2.61 / 2.61 |
| nano（スモーク） | 2/2 | 1.53e-5 | 2.4e-4, 2.7e-4 | ≥ 0.9999999 | 2.95 / 2.95, 2.93 / 2.93 |
| clear（スモーク） | 2/2 | 1.53e-5 | 2.2e-3, 2.5e-3 | ≥ 0.9999989 | 2.56 / 2.53, 2.55 / 2.54 |
| pico（学習済み、`artifacts/vast/.../pico_label`） | 2/2 | 1.53e-5 | 6.6e-4, 1.8e-3 | ≥ 0.9999997 | 1.27 / 1.57, 1.12 / 1.43 |

- 音声長はすべて一致（Python の継続長と 1 フレーム単位で一致）。
- ランタイムによる違いは無い: 同じプラグインで .NET 10.0.10、Unity 2022.3.71f1 と 6000.0.87f1 に同梱の Mono 6.13（arm64）、Unity 2022.3.71f1 Editor のバッチモードの出力が、すべて float でビット一致した。
- C# の検査（`Program.cs`）で通ったもの: 構造体の大きさ（24 / 16 バイト）、既定値、同じ入力・シードで毎回同じ出力、シードを変えると変わる、エラーコードとメッセージ（−1、−2、−3、−5）、エラー後も使える、`null` で `ArgumentNullException`、`Dispose` 後は `ObjectDisposedException`、2 つのハンドル・8 タスクの同時呼び出しが直列実行と同じ出力。

### 5.2 Unity Editor（バッチモード）

`bash bindings/unity/tests/unity_batch.sh PLUGIN SYMBOLS.txt` で、Unity 2022.3.71f1 を `-batchmode -nographics -noUpm` で起動し、使い捨てのプロジェクト（`work/unity/batch/`）に plugin・`DarianVoice.cs`・サンプル・`DarianBatchCheck.cs` を入れて `-executeMethod` で実行した。

- プラグインの読み込み（`DllImport("darian_ja")` → `Assets/Plugins/libdarian_ja.dylib`）、サンプルを含む C# のコンパイル、`SynthesizeClip` で 24 kHz・1 ch の AudioClip、`GetData` の値が `Synthesize` と完全一致（最大差 0）、エラーメッセージ（`Unknown Japanese prosody symbol`）を確認。所要約 17 秒（プロジェクトの初回インポートを含む）。
- このマシンでは既存のライセンス（Editor が自分で起動するライセンスクライアント経由）で動いた。サインインはしていない。ライセンスの無い環境ではこの検査はできない。
- 再生（スピーカーへの出力）、Play モードでの `DarianSpeaker`、GUI の Editor、プレイヤービルドは確認していない。
- `DarianVoice.cs` と `DarianSpeaker.cs` は、Unity 2022.3.71f1 と 6000.0.87f1 に同梱の Roslyn（C# 9、`-warnaserror`）で、`UnityEngine.CoreModule` / `AudioModule` を参照してコンパイルできた（macOS の定義と `UNITY_IOS` の定義の両方）。

### 5.3 大きさと速度

プラグインの大きさ（strip 済み、pico 以外もスモーク声。大きさは構成で決まり、学習の有無によらない）:

| 声 | macOS arm64 dylib | macOS universal | iOS 静的 .a | Android arm64 .so |
|---|---|---|---|---|
| pico（.bin 48 KB） | 166,800 B | 314,248 B | 134,112 B | 121,704 B |
| nano（.bin 97 KB） | 199,824 B | ― | ― | ― |
| clear（.bin 502 KB） | 612,624 B | ― | ― | ― |

合成時間（C# の `Synthesize` 1 回。ウォームアップ 1 回の後、.NET は 5 回、Mono は 20 回の中央値。1 スレッド。他の処理との競合で 15% 程度ぶれる）:

| 声 | ランタイム | 文 1（音声長） | 文 2（音声長） | 実時間倍率 |
|---|---|---|---|---|
| pico（スモーク） | .NET 10 | 2.40 ms（1.91 s） | 3.71 ms（2.94 s） | 約 790–800 倍 |
| pico（スモーク） | Unity 2022.3 の Mono | 2.31 ms | 3.60 ms | 約 820 倍 |
| pico（学習済み） | .NET 10 | 2.47 ms（1.96 s） | 3.62 ms（2.84 s） | 約 790 倍 |
| nano（スモーク） | .NET 10 | 3.88 ms（2.12 s） | 5.49 ms（3.31 s） | 約 550–600 倍 |
| clear（スモーク） | .NET 10 | 5.95 ms（1.75 s） | 8.30 ms（2.70 s） | 約 290–325 倍 |

- CLI の `--bench`（`native-japanese.md` §6：pico 730–850 倍、nano 610–700 倍、clear 360–390 倍）とほぼ同じで、P/Invoke と `float[]` への写しの費用は目立たない。clear がやや遅いのは文が短く、1 回ごとの固定費の割合が大きいため。
- プラグインのビルドは 1 声あたり約 1.5 秒（universal は 2 回コンパイルする）。

### 5.4 未確認

- Windows（DLL のビルドを含む）、Linux、Android と iOS の実機（コンパイルのみ）、IL2CPP ビルド。
- Unity の Play モード・再生・プレイヤービルド、Unity 6 の Editor でのバッチ実行（6000.0 はコンパイルと Mono での実行のみ）。
- x86_64 の C# からの実行（x86_64 スライスは C のホストで Rosetta 2 実行のみ）。

## 6. 再現手順

```sh
# プラグイン + CLI + dotnet 検査 + Python 比較（JSON を出力）
.venv/bin/python bindings/unity/tests/check.py runs/smoke_local/pico_export/pico-jp.bin \
    --text "今日はいい天気ですね。" "明日の会議は午後三時からです。"

# pytest（スモーク声が無ければ乱数初期化の小さな声を作る。約 8 秒）
.venv/bin/python -m pytest -q tests/integration/test_unity_plugin.py

# Unity Editor（バッチモード。ライセンスが要る）
bash bindings/unity/tests/unity_batch.sh work/unity/check/pico-jp/plugin/libdarian_ja.dylib \
    work/unity/check/pico-jp/symbols.txt
```

Unity の Mono での実行（Unity 同梱の Roslyn と Mono を使う。参考）:

```sh
U=/Applications/Unity/Hub/Editor/2022.3.71f1/Unity.app/Contents
API=$U/MonoBleedingEdge/lib/mono/4.7.1-api
$U/NetCoreRuntime/dotnet $U/DotNetSdkRoslyn/csc.dll -nologo -noconfig -nostdlib -langversion:9.0 \
  -r:$API/mscorlib.dll -r:$API/System.dll -r:$API/System.Core.dll \
  -r:$API/Facades/System.Runtime.InteropServices.RuntimeInformation.dll \
  -r:$API/Facades/System.Runtime.dll -r:$API/Facades/System.Threading.Tasks.dll \
  -out:work/unity/mono/DarianCheck.exe bindings/unity/Runtime/DarianVoice.cs bindings/unity/tests/Program.cs
cp PLUGIN/libdarian_ja.dylib work/unity/mono/      # Mono は実行ファイルの隣から探す
$U/MonoBleedingEdge/bin/mono work/unity/mono/DarianCheck.exe SYMBOLS.txt OUT_DIR --seed 73
```

## 7. ライセンス

- `bindings/unity/` のコードと C++ エンジンは MIT。
- プラグインには声の重みが埋め込まれるので、**プラグインのライセンスは声のライセンスに従う。** このリポジトリの日本語の声（Clear-JP / Nano-JP / Pico-JP）は JSUT で学習しており、研究・非商用のみで再配布できない（[`licenses.md`](licenses.md) §4.1）。それから作ったプラグインを Git に入れたり、アップロード・公開したり、ゲームやアプリに同梱して配布したりしない。
- スモーク声（macOS の読み上げ音声で作ったテスト用コーパス）も検証専用で、配布しない。
- 出力先の `work/` は gitignore 済み。`bindings/unity/.gitignore` も `*.dylib` `*.so` `*.a` `*.dll` `*.bundle` を除外している。
- 配布できる声を作るには、モデルの公開と商用利用を明示的に許すコーパスで学習し直す必要がある（`licenses.md` の確認項目）。
