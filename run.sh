#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python get_model.py || echo "WARNING: AI detector not downloaded; running without it."
exec uvicorn backend.main:app --host 127.0.0.1 --port 8000
