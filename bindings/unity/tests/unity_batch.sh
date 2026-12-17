#!/usr/bin/env bash
# Run DarianVoice.cs and a plugin inside the Unity Editor in batch mode.
#
#   bash bindings/unity/tests/unity_batch.sh PLUGIN.dylib SYMBOLS.txt [UNITY_APP_CONTENTS_MACOS_UNITY]
#
# Creates a throwaway project under work/unity/batch/<version>/ (gitignored)
# with the plugin, the wrapper, the sample and DarianBatchCheck.cs, then runs
# Darian.Tests.DarianBatchCheck.Run. Needs an activated Unity license on the
# machine (no sign-in is attempted). Samples go to .../out/<index>.f32.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PLUGIN=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
SYMBOLS=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
UNITY=${3:-/Applications/Unity/Hub/Editor/2022.3.71f1/Unity.app/Contents/MacOS/Unity}
VERSION=$(basename "$(dirname "$(dirname "$(dirname "$(dirname "$UNITY")")")")")
PROJECT=$ROOT/work/unity/batch/$VERSION
rm -rf "$PROJECT/Assets" "$PROJECT/out"
mkdir -p "$PROJECT/Assets/Plugins" "$PROJECT/Assets/Darian/Editor" "$PROJECT/Packages"
cp "$PLUGIN" "$PROJECT/Assets/Plugins/libdarian_ja.dylib"
cp "$ROOT/bindings/unity/Runtime/DarianVoice.cs" "$ROOT/bindings/unity/Samples/DarianSpeaker.cs" "$PROJECT/Assets/Darian/"
cp "$ROOT/bindings/unity/tests/UnityBatch/DarianBatchCheck.cs" "$PROJECT/Assets/Darian/Editor/"
# Built-in modules only: nothing to download from the package registry.
cat > "$PROJECT/Packages/manifest.json" <<'JSON'
{ "dependencies": { "com.unity.modules.audio": "1.0.0" } }
JSON
LOG=$PROJECT/editor.log
status=0
DARIAN_SYMBOLS=$SYMBOLS DARIAN_OUT=$PROJECT/out DARIAN_SEED=${DARIAN_SEED:-73} \
  "$UNITY" -batchmode -nographics -noUpm -projectPath "$PROJECT" \
  -executeMethod Darian.Tests.DarianBatchCheck.Run -logFile "$LOG" || status=$?
grep -E "DARIAN_|error CS|DllNotFound|EntryPointNotFound" "$LOG" || true
exit $status
