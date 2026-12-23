<div align="center">

# Guest Chat Live

**An always-on relay of anonymous, sign-up-free LLM chats - served as a local OpenAI-compatible API.**

No accounts. No API keys. The harness drives each site's own signed-out guest chat in a real browser, filters replies with a local open-source judge, and heals its pool of 400+ endpoints in the background.

![architecture](docs/architecture.svg)

</div>

## Chatbot directory

[Browse 3,303 listings](data/All-listings.csv) · [Download the CSV](https://raw.githubusercontent.com/TheComplianceAide/guest-chat-qa/main/data/All-listings.csv) · [Sources and attribution](data/README.md)

The snapshot includes 2,728 Hugging Face Spaces and 575 vendor websites. This same CSV seeds the live relay's endpoint pool.

## How it works

1. **Seed pool** - a curated list of guest-accessible chats plus hundreds of public Hugging Face Spaces demos, merged into one pool of endpoints.
2. **Router** - every request walks the pool by health score. Sites behind sign-in walls, bot checks or outages are skipped automatically and cool down.
3. **Signed-out browser** - a fresh Chromium context types your message into the site's own composer and scrapes the reply. Nothing is logged in, nothing is stored.
4. **Classifier gate** - a heuristic gate, and optionally a local Qwen 0.5B judge (llama.cpp), rejects gate pages, error text and echoes, and ranks fan-out answers to pick the best one.
5. **Gardener** - a background loop probes stale endpoints, prunes dead ones, runs discovery rounds, and refreshes the catalog. The pool heals and grows on its own.

## Quick start (macOS / Linux / Windows)

Requires Python 3.11+.

```sh
git clone https://github.com/TheComplianceAide/guest-chat-qa.git
cd guest-chat-qa
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-local.txt
python -m playwright install chromium
python -m llm_live --port 8618
```

Then:

- **Chat UI:** http://127.0.0.1:8618
- **Endpoint settings panel:** http://127.0.0.1:8618/admin.html
- **OpenAI-compatible API:** http://127.0.0.1:8618/v1

There are also `serve.sh` (macOS/Linux) and `serve.bat` (Windows) wrappers.

## Use it like a paid provider

Point any OpenAI-protocol client at the local server with an arbitrary API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8618/v1", api_key="anything")
reply = client.chat.completions.create(
    model="guest-auto",                       # or "guest-fanout"
    messages=[{"role": "user", "content": "hello"}],
)
print(reply.choices[0].message.content)
```

```sh
curl http://127.0.0.1:8618/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"guest-fanout","messages":[{"role":"user","content":"hi"}],"fanout":10}'
```

### Connecting agent harnesses

- **OpenCode** - add a custom provider with `baseURL: http://127.0.0.1:8618/v1`, any API key, and model id `guest-auto`.
- **Codex CLI** - add to `~/.codex/config.toml`:

```toml
[model_providers.guest-relay]
name = "Guest Relay"
base_url = "http://127.0.0.1:8618/v1"
wire_api = "chat"

[profiles.guest]
model = "guest-auto"
model_provider = "guest-relay"
```

then run `codex --profile guest`.

## Chat modes

| Mode | What it does |
| --- | --- |
| `Route` | Tries endpoints one at a time until one returns a real answer |
| `Ask N` (1-50) | Asks N endpoints in parallel, judges the answers locally, returns the best |

## Enable the local judge

The classifier gate runs without extra setup. For the model-ranked judge, install [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-completion` on your PATH) and download the model per [LOCAL.md](LOCAL.md), then start the server with:

```sh
GUEST_QA_MODEL="$PWD/.venv/qwen2.5-0.5b-instruct-q4_k_m.gguf" python -m llm_live
```

## QA and discovery commands

The original signed-out QA toolkit is still here:

| Command | What it does |
| --- | --- |
| `python main.py verify-local --model <gguf>` | Acceptance test against the bundled local support demo |
| `python main.py compare-ten` | Fixed ten-product guest UI comparison with evidence capture |
| `python main.py discover` | Continuous discovery of new chat sites |
| `python main.py check <url>` | Check a single URL for a chat widget |
| `python main.py list` / `stats` / `export` | Inspect the discovery database |

## API surface

| Route | Purpose |
| --- | --- |
| `GET /` | Chat UI |
| `GET /admin.html` | Endpoint settings panel: hosts, status, latency, fails |
| `POST /api/chat` | `{message, mode, n}` - route or fan-out |
| `POST /api/probe` | Probe N endpoints now |
| `POST /api/discover` | Run one discovery round |
| `GET /api/endpoints` | Full endpoint metadata |
| `GET /v1/models`, `POST /v1/chat/completions` | OpenAI-compatible API |

## Notes and limits

Anonymous in the account sense: no logins, no cookies, ephemeral contexts. Sites still see your IP; route through a proxy if that matters. Replies come from third-party public chats and can be wrong - the gate filters failures, not inaccuracies. Availability varies by site and day; the failover and gardener absorb that. Reviews the terms of the services involved before heavy use.

Guest Chat QA builds on [ralenjor/chatfinder at 8cbafcf](https://github.com/ralenjor/chatfinder/tree/8cbafcfdc13a8f9be45ee3f678ec2ffa189ebd76) under the [MIT license](LICENSE).
