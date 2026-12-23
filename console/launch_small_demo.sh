#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B console/server.py --model small_hf --host 127.0.0.1 --port 7860 "$@"
