#!/usr/bin/env bash
# Build a Unity native plugin from a packed Japanese voice (.bin + .json sidecar).
#
#   bash bindings/unity/build_plugin.sh VOICE.bin [OUT_DIR]
#
# TARGET selects the platform (default macos-arm64):
#   macos-arm64      libdarian_ja.dylib (Apple Silicon)            verified
#   macos-x86_64     libdarian_ja.dylib (Intel)                    ran under Rosetta 2 (C host)
#   macos-universal  libdarian_ja.dylib with both slices (lipo)     verified
#   ios              libdarian_ja.a, static, device arm64; C# uses "__Internal"  compile only
#   android-arm64    libdarian_ja.so, arm64-v8a, needs ANDROID_NDK_HOME          compile only
#   linux-x86_64     libdarian_ja.so, run this on Linux                         not verified
# Windows (darian_ja.dll) is not scripted here; see docs/unity.md.
#
# The voice header and the darian_c.cc object come from the existing tooling
# (python -m darian_jp.native VOICE lib.a); this script only links that static
# library into a shared library that exports the darian_* C functions.
# Outputs default to work/unity/<voice>/<target>/ (gitignored).
#
# JSUT-trained voices are for non-commercial research only: never commit,
# upload or ship plugins built from them.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
VOICE=${1:?usage: build_plugin.sh VOICE.bin [OUT_DIR]}
TARGET=${TARGET:-macos-arm64}
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
[ -f "$VOICE" ] || { echo "No voice file: $VOICE" >&2; exit 2; }
VOICE=$(cd "$(dirname "$VOICE")" && pwd)/$(basename "$VOICE")
NAME=$(basename "$VOICE" .bin)
OUT=${2:-$ROOT/work/unity/$NAME/$TARGET}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

EXPORTS=(darian_default_options darian_create darian_synthesize_phonemes darian_free_audio
         darian_destroy darian_error_message)

# Static library through darian_jp.native (writes voice.h, compiles darian_c.cc).
static_lib() { # out.a, then extra CXXFLAGS
  local lib=$1
  shift
  rm -f "$lib"
  (cd "$ROOT" && CXXFLAGS="$* ${CXXFLAGS:-}" "$PYTHON" -m darian_jp.native "$VOICE" "$lib")
}

macos_dylib() { # arch out.dylib
  local arch=$1 dylib=$2
  static_lib "$TMP/lib-$arch.a" -arch "$arch" -mmacosx-version-min=11.0
  printf '_%s\n' "${EXPORTS[@]}" > "$TMP/exports.txt"
  ${CXX:-c++} -arch "$arch" -mmacosx-version-min=11.0 -dynamiclib -Wl,-dead_strip \
    -Wl,-force_load,"$TMP/lib-$arch.a" -Wl,-exported_symbols_list,"$TMP/exports.txt" \
    -install_name @rpath/libdarian_ja.dylib -o "$dylib"
  strip -x "$dylib"
}

elf_so() { # cxx target-flags... ; writes $OUT/libdarian_ja.so
  local cxx=$1
  shift
  CXX="$cxx" static_lib "$TMP/lib.a" "$@" -fPIC
  { echo "{ global:"; printf '  %s;\n' "${EXPORTS[@]}"; echo "local: *; };"; } > "$TMP/exports.map"
  "$cxx" "$@" -shared -fPIC -Wl,--whole-archive "$TMP/lib.a" -Wl,--no-whole-archive \
    -Wl,--version-script="$TMP/exports.map" -Wl,--gc-sections -static-libstdc++ -s \
    -o "$OUT/libdarian_ja.so"
}

case "$TARGET" in
  macos-arm64 | macos-x86_64)
    macos_dylib "${TARGET#macos-}" "$OUT/libdarian_ja.dylib"
    ;;
  macos-universal)
    macos_dylib arm64 "$TMP/arm64.dylib"
    macos_dylib x86_64 "$TMP/x86_64.dylib"
    lipo -create "$TMP/arm64.dylib" "$TMP/x86_64.dylib" -output "$OUT/libdarian_ja.dylib"
    ;;
  ios)
    SDK=$(xcrun --sdk iphoneos --show-sdk-path)
    CXX="xcrun --sdk iphoneos clang++" AR="xcrun --sdk iphoneos ar" \
      static_lib "$OUT/libdarian_ja.a" -arch arm64 -isysroot "$SDK" -miphoneos-version-min=13.0
    ;;
  android-arm64)
    NDK=${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to an Android NDK}
    BIN=$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin)
    AR="$BIN/llvm-ar" elf_so "$BIN/clang++" --target=aarch64-linux-android24
    ;;
  linux-x86_64)
    elf_so "${CXX:-c++}"
    ;;
  *)
    echo "Unknown TARGET: $TARGET" >&2
    exit 2
    ;;
esac

ls -l "$OUT"/libdarian_ja.*
