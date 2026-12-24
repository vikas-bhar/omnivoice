#!/usr/bin/env bash
# Rebuild OmniVoiceMac and re-sign /Applications/OmniVoice.app with a STABLE
# local code-signing identity. Ad-hoc signatures get a fresh unstable identity
# every build, which makes the TCC Accessibility grant unreliable / prone to
# re-prompting or denial-churn. A stable cert keeps the grant persistent.
set -euo pipefail

APP="/Applications/OmniVoice.app"
SRC="/Users/rakesh/OmniVoice/macos-app/OmniVoiceMac.swift"
BIN="$APP/Contents/MacOS/OmniVoiceMac"
CERT_HEX="20E39C0A016261C763FC8534E28C0D43D5C4CFB2"  # "OmniVoice Local Signing"

echo "==> compiling"
swiftc -O -parse-as-library "$SRC" -o /tmp/OmniVoiceMac.new -framework ApplicationServices -framework AVFoundation

echo "==> quitting running instance"
pkill -x OmniVoiceMac 2>/dev/null || true
sleep 1

echo "==> installing binary"
cp /tmp/OmniVoiceMac.new "$BIN"
chmod +x "$BIN"

echo "==> signing"
if security find-identity -v -p codesigning 2>/dev/null | grep -q "$CERT_HEX"; then
  codesign --force --sign "$CERT_HEX" "$APP"
  echo "    signed with stable cert: OmniVoice Local Signing"
else
  echo "    WARN: stable cert not found; falling back to adhoc (TCC grant may not persist)"
  codesign --force --sign - "$APP"
fi

echo "==> verifying"
codesign --verify --deep --strict "$APP"
codesign -dvvv "$APP" 2>&1 | grep -iE "Authority|Identifier|TeamIdentifier" || true
echo "==> done. Launch with: open $APP"