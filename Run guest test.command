#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
model="${GUEST_CHAT_QA_MODEL:-.venv/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
if [[ ! -x .venv/bin/python || ! -r "$model" ]]; then
    echo "See LOCAL.md to set up the Python environment and local model."
    exit 1
fi
exec .venv/bin/python main.py verify-local --model "$model" --record "$@"
