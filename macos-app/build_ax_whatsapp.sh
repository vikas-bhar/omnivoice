#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/bin"
swiftc -O "$ROOT/macos-app/ax_whatsapp.swift" -o "$ROOT/bin/ax_whatsapp"
