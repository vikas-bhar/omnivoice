#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== Skydive prototype checks =="
ruff check omnivoice_py
python3 -m pytest -q omnivoice_py/tests/test_skydive.py
python3 -m omnivoice_py.tools.skydive --help >/dev/null
echo "Skydive prototype is ready."