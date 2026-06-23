#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PORT="${1:-5055}"

cd "$SCRIPT_DIR"
python3 hil_server.py --package-dir "$SCRIPT_DIR" --bind 0.0.0.0 --port "$PORT" --device auto
