#!/bin/sh
cd "$(dirname "$0")"
if [ -x ".venv/bin/python" ]; then
  exec .venv/bin/python -m llm_live --port "${1:-8618}"
fi
exec python3 -m llm_live --port "${1:-8618}"
