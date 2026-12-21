#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
CONFIG=${1:-release}
cd "$ROOT"
swift build -c "$CONFIG"
BIN=$(swift build -c "$CONFIG" --show-bin-path)
APP="$ROOT/build/ummmlx.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/ummmlx" "$APP/Contents/MacOS/ummmlx"
cp "$ROOT/Support/Info.plist" "$APP/Contents/Info.plist"
cp "$ROOT/../../LICENSE" "$APP/Contents/Resources/LICENSE"
cp "$ROOT/ThirdParty/Voxt/NOTICE" "$APP/Contents/Resources/Voxt-NOTICE"
# Prefer a persistent local Code Signing certificate (so macOS TCC preserves
# Screen Recording & Accessibility grants across rebuilds); fall back to ad-hoc.
SIGN_ID="${UMMMLX_SIGN_IDENTITY:-}"
if [ -z "$SIGN_ID" ]; then
  SIGN_ID=$(security find-identity -v -p codesigning 2>/dev/null \
    | awk -F'"' '/ummmlx Dev|Apple Development|Developer ID Application/{print $2; exit}')
fi
if [ -z "$SIGN_ID" ]; then
  SIGN_ID=$(security find-identity -p codesigning 2>/dev/null \
    | awk -F'"' '/ummmlx Dev/{print $2; exit}')
fi
if [ -n "$SIGN_ID" ]; then
  codesign --force --sign "$SIGN_ID" --identifier dev.umminfer.ummmlx "$APP" >/dev/null
else
  codesign --force --sign - --identifier dev.umminfer.ummmlx "$APP" >/dev/null
fi
if [ "${2:-}" = "--install" ] || [ "${UMMMLX_INSTALL:-0}" = "1" ]; then
  rm -rf /Applications/ummmlx.app
  ditto "$APP" /Applications/ummmlx.app
  codesign --verify --deep --strict /Applications/ummmlx.app
  printf 'installed:%s (signed with: %s)\n' "/Applications/ummmlx.app" "${SIGN_ID:-ad-hoc}"
else
  printf '%s\n' "$APP"
fi
