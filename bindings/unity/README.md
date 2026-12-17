# Darian 日本語エンジンの Unity 連携

日本語エンジンの C ABI（`darian/darian_c.h`）を Unity から呼ぶためのネイティブプラグインと C# ラッパー。詳しい説明・測定値・未検証の範囲は [`docs/unity.md`](../../docs/unity.md)。

| ファイル | 内容 |
|---|---|
| `build_plugin.sh` | 声の `.bin` からネイティブプラグインを作る（既定は macOS arm64 の `libdarian_ja.dylib`） |
| `Runtime/DarianVoice.cs` | P/Invoke ラッパー（`DarianVoice`、`SynthesisOptions`、`DarianException`、AudioClip 変換） |
| `Samples/DarianSpeaker.cs` | Start で記号列を読み上げる MonoBehaviour |
| `tests/` | dotnet のコンソール検査（`Program.cs`）、CLI・Python との比較（`check.py`）、Unity のバッチモード検査（`unity_batch.sh`） |

## 使い方

```sh
# 1. プラグインを作る（出力は work/unity/<声>/<TARGET>/、gitignore 済み）
bash bindings/unity/build_plugin.sh runs/smoke_local/pico_export/pico-jp.bin
TARGET=macos-universal bash bindings/unity/build_plugin.sh voice.bin   # arm64 + x86_64

# 2. 記号列を作る（テキスト → 記号列は Python 側。プラグインには入っていない）
.venv/bin/python -m darian_jp.g2p --text "今日はいい天気ですね。" --json
```

3. Unity プロジェクトに置く:
   - `Assets/Plugins/libdarian_ja.dylib`（macOS。Inspector で Editor と Standalone を有効にする）
   - `Assets/Darian/DarianVoice.cs`、`Assets/Darian/DarianSpeaker.cs`
4. GameObject に `DarianSpeaker` を付け、`symbols` に記号列を入れて Play。

```csharp
using (var voice = new Darian.DarianVoice())
{
    var o = Darian.DarianVoice.DefaultOptions();   // speed 1, pause 1, 埋め込みシード
    o.Speed = 1.1;
    float[] samples = voice.Synthesize("^ k o [ N n i ch i w a $", o); // 24 kHz モノラル
    audioSource.clip = Darian.DarianVoice.ToAudioClip(samples);       // メインスレッドで
}
```

## 注意

- 1 つのプラグインに 1 つの声が入る。1 プロセス 1 声で、合成は再入不可（ラッパーが全呼び出しを 1 つのロックで直列化する）。`Synthesize` はワーカースレッドで呼んでよいが、AudioClip の作成はメインスレッドで行う。
- **JSUT で学習した声（このリポジトリの Clear-JP / Nano-JP / Pico-JP）は研究・非商用のみ。** それから作ったプラグインを Git に入れたり、アップロード・配布・ゲームに同梱したりしない。コードは MIT。
- 検証: `.venv/bin/python bindings/unity/tests/check.py VOICE.bin`（dotnet で C# を動かし、CLI・Python と比較）、`bash bindings/unity/tests/unity_batch.sh PLUGIN SYMBOLS.txt`（Unity Editor のバッチモード）。
