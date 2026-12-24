#!/usr/bin/env bash
# December 13 stage demo: vivo T2 5G over scrcpy + the Voice Orb HUD.
#
# Checks for a connected Android device, reminds the operator to enable
# Airplane Mode (the offline proof), mirrors the screen with scrcpy when it is
# installed, and launches the HUD targeting the Android remote.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== OmniVoice live demo (vivo T2 5G) =="
echo "Reminder: turn Airplane Mode ON on the phone before the demo."
echo

if ! command -v adb >/dev/null 2>&1; then
  echo "adb not found. Install Android platform-tools to demo the phone." >&2
  exit 1
fi

if ! DEVICES="$(adb devices | awk 'NR > 1 && $2 == "device" { print $1 }')"; then
  echo "adb devices failed — check the adb server." >&2
  exit 1
fi

if [ -z "$DEVICES" ]; then
  echo "No Android device in 'device' state." >&2
  echo "Connect the vivo T2 5G, accept the USB-debugging prompt, and re-run." >&2
  exit 1
fi

echo "Device(s) detected:"
for serial in $DEVICES; do
  echo "  - $serial"
done
echo

SCRCPY_PID=""
cleanup() {
  if [ -n "$SCRCPY_PID" ] && kill -0 "$SCRCPY_PID" 2>/dev/null; then
    kill "$SCRCPY_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if command -v scrcpy >/dev/null 2>&1; then
  scrcpy --stay-awake --window-title "OmniVoice Live Demo" >/tmp/omnivoice_scrcpy.log 2>&1 &
  SCRCPY_PID=$!
  echo "scrcpy running (pid $SCRCPY_PID), window title: OmniVoice Live Demo"
else
  echo "scrcpy not found — install it (brew install scrcpy) to mirror the phone."
fi

echo
echo "Launching the HUD targeting Android..."
python3 -m omnivoice_py.ui.hud_app --target android