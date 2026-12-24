#!/usr/bin/env bash
# Build the Rust core for Android (arm64-v8a) with cargo-ndk.
#
# Non-fatal when the toolchain is missing: it prints the exact two setup
# commands and exits 0 so a fresh checkout never breaks the demo build.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE_DIR="$ROOT/omnivoice-core"

echo "== OmniVoice Android core build (arm64-v8a) =="

missing=0
if command -v cargo-ndk >/dev/null 2>&1; then
  echo "cargo-ndk: $(command -v cargo-ndk)"
else
  echo "cargo-ndk: not found"
  missing=1
fi

if [ -n "${ANDROID_NDK_HOME:-}" ]; then
  echo "ANDROID_NDK_HOME: $ANDROID_NDK_HOME"
else
  echo "ANDROID_NDK_HOME: not set"
  missing=1
fi

if [ "$missing" -ne 0 ]; then
  cat <<'EOF'

Install the toolchain with these two commands:
  rustup target add aarch64-linux-android
  cargo install cargo-ndk

Then set ANDROID_NDK_HOME to your NDK directory and re-run this script.
Skipping the cross-build (not an error).
EOF
  exit 0
fi

cd "$CORE_DIR"
cargo ndk -t arm64-v8a -o ./android_jniLibs build --release
echo "Done: $CORE_DIR/android_jniLibs"