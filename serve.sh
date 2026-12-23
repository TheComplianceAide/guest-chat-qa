#!/bin/sh
cd "$(dirname "$0")"
exec python3 -m llm_live --port "${1:-8618}"
