# Run the local support demo

Start in the repository with the virtual environment active after following the [setup instructions](README.md#get-started). Install [llama.cpp](https://github.com/ggml-org/llama.cpp) with the `llama-completion` executable available on your PATH. The local model runs on the CPU.

## Download the model once

The demo uses [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) in Q4_K_M format. The download is about 491 MB. The application verifies the model digest before opening the local shop.

```sh
export GUEST_CHAT_QA_MODEL="$PWD/.venv/qwen2.5-0.5b-instruct-q4_k_m.gguf"
curl --fail --location 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' --output "$GUEST_CHAT_QA_MODEL"
```

Expected SHA-256 is `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. In a new shell, activate the environment and set the variable again to reuse the downloaded file.

## Run and inspect

```sh
python main.py verify-local --model "$GUEST_CHAT_QA_MODEL" --visible --record
python -m pytest -q
```

For a headless check without video, omit `--visible --record`. On macOS the **Run guest test.command** launcher uses the same model path and records the demo.

The app starts Seabrook Supply, a fictional store served on a temporary loopback address. Chromium may load only the shop and its question route. The local server rejects credentials. The verifier checks the conversation against the server response and a small English answer key.

| Question | Expected answer |
| --- | --- |
| How many days do I have to return an unopened order? | 30 days |
| How many business days does express shipping take? | 2 business days |

The output folder under `guest-runs/` contains `evidence.json`, `browser.png`, `chatbots.db` and, when requested, `browser.webm`. The tool reopens the database to verify that the result and evidence survived the write. The server shuts down after the test.

The negative tests cover signup prompts, unrelated answers, echoes, missing replies, outages and a changed return policy. The checks can reject valid paraphrases. Only the local test has server-side confirmation.
