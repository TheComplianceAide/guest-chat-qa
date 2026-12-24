<div align="center">

# Guest Chat Live

**An always-on relay of anonymous, sign-up-free LLM chats - served as a local OpenAI-compatible API.**

No accounts. No API keys required. The harness combines zero-key public OpenAI-compatible APIs with a 5,600+ pool of signed-out guest LLM chats, filters and ranks replies with a local open-source Qwen judge, and runs a self-seeding background agent that continuously discovers and verifies new live endpoints.

![architecture](docs/architecture.svg)

</div>

## Chatbot directory

[Browse 3,303 listings](data/All-listings.csv) · [Download the CSV](https://raw.githubusercontent.com/TheComplianceAide/guest-chat-qa/main/data/All-listings.csv) · [Sources and attribution](data/README.md)

The snapshot includes 2,728 Hugging Face Spaces and 575 vendor websites. This same CSV seeds the live relay's endpoint pool.

## How it works

1. **Hybrid pool (5,600+ seeds)** - merges zero-key public OpenAI-compatible APIs (OVHcloud AI Endpoints, GrexLabs `:free`, Kilo Gateway `:free`, AI Horde, Pollinations, FLM, Murakumo), auto-detected local Ollama/LM Studio servers, optional env-keyed free tiers, 80+ curated web chats, the 3,303-listing CSV catalog, up to 4,000 live `RUNNING` Hugging Face Spaces (`.hf.space`), and live deployed GitHub chat demos.
2. **Verified-first router** - routes to ground-truth verified live endpoints first, sorted by latency. HTTP API endpoints handle fast sub-3s replies and native OpenAI tool calling, while signed-out Chromium contexts drive public guest web chats as a deep fallback layer. Rate limits (`429`/`402`) trigger a short 60s cooldown so endpoints rotate smoothly.
3. **Ground-truth probing & local judge** - every endpoint is verified with a factual probe (`Paris` + `42`) rather than a generic ping. Replies pass through a structural filter (rejecting echoes, API-key walls, login gates, and search-snippet junk) plus an optional fast async local Qwen 0.5B judge (`llama.cpp`, ~0.5s per verdict) that also ranks best-of-N fan-out answers.
4. **Self-seeding agent + gardener** - a background gardener heals and prunes endpoints continuously, while an optional self-seeding agent calls its own `/v1/chat/completions` endpoint to brainstorm fresh search queries, batch-triage candidate sites, and live-probe them directly into the pool.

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

- **OpenCode** - save to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "guest-relay/guest-fanout-5",
  "provider": {
    "guest-relay": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Guest Relay (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8618/v1",
        "apiKey": "guest-relay-local"
      },
      "models": {
        "guest-fanout-5": { "name": "Guest Fanout 5 (best of 5, Qwen judged)" },
        "guest-fanout-3": { "name": "Guest Fanout 3 (best of 3, Qwen judged)" },
        "guest-fanout": { "name": "Guest Fanout 10 (best of 10, Qwen judged)" },
        "guest-auto": { "name": "Guest Auto (single fast failover)" }
      }
    }
  }
}
```

Then run `opencode` (TUI) or `opencode serve --port 4096` (web UI). Every turn fans out to 5 live endpoints in parallel and lets the local Qwen judge pick the best answer or tool call.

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

## Optional free-tier API keys

Zero-key public APIs and guest chats work out of the box. If you also have personal free-tier API keys, export any of these before starting the server (or add custom OpenAI-compatible endpoints in `/admin.html`) and they join the same router automatically:

`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `CEREBRAS_API_KEY`, `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `GITHUB_TOKEN`, `HF_TOKEN`. Local Ollama (`11434`) and LM Studio (`1234`) are auto-detected if running.

## Chat modes

| Mode | What it does |
| --- | --- |
| `Route` | Tries endpoints one at a time until one returns a real answer |
| `Ask N` (1-50) | Asks N endpoints in parallel, judges the answers locally, returns the best |
| `Tools` toggle | Runs a multi-turn tool-calling loop with built-in tools (`web_search`, `fetch_url`, `calculate`, `get_time`, `relay_status`) and any connected MCP servers |

## Tool calling & MCP

- **Local chat & `/v1` API as an MCP client:** Connect any `stdio` or Streamable HTTP MCP server from `/admin.html` (or `POST /api/mcp/servers`). All discovered MCP tools join the built-in tools automatically. On `/v1/chat/completions`, native OpenAI `tools` are forwarded to API backends and bridged via structured JSON fallback on browser chats.
- **Relay as an MCP server (`POST /mcp`):** Point any MCP client at `http://127.0.0.1:8618/mcp` to call `ask_llm`, `relay_endpoints`, and `web_search` over JSON-RPC 2.0.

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
| `GET /admin.html` | Endpoint settings panel: filters (`All`, `Verified live`, `Free APIs`, `Untested`, `Failed`), sweep, agent toggle, custom API form |
| `POST /api/chat` | `{message, mode, n}` - route or fan-out |
| `POST /api/probe` | Probe N endpoints now |
| `POST /api/sweep`, `GET /api/sweep/status` | Bulk concurrent seed sweep with HTTP pre-check + live progress |
| `POST /api/context-probe` | Ladder-probe effective context length on top endpoints |
| `POST /api/agent/start`, `/stop`, `GET /api/agent/status` | Control the self-seeding discovery agent |
| `POST /api/endpoints/custom` | Add and immediately probe a custom OpenAI-compatible endpoint |
| `GET /api/tools`, `POST /api/mcp/servers`, `DELETE /api/mcp/servers/{name}` | Inspect built-in + MCP tools and manage MCP server connections |
| `POST /mcp` | Standard JSON-RPC 2.0 MCP server endpoint (`ask_llm`, `relay_endpoints`, `web_search`) |
| `POST /api/discover` | Run one discovery round |
| `GET /api/endpoints?filter=all\|live\|api\|untested\|failed` | Full endpoint metadata |
| `GET /v1/models`, `POST /v1/chat/completions` | OpenAI-compatible API (streaming + tool calls, `guest-auto`, `guest-fanout`, `guest-fanout-N`) |

## Notes and limits

Anonymous in the account sense: no logins, no cookies, ephemeral contexts. Sites still see your IP; route through a proxy if that matters. Replies come from third-party public chats and can be wrong - the gate filters failures, not inaccuracies. Availability varies by site and day; the failover and gardener absorb that. Reviews the terms of the services involved before heavy use.

Guest Chat QA builds on [ralenjor/chatfinder at 8cbafcf](https://github.com/ralenjor/chatfinder/tree/8cbafcfdc13a8f9be45ee3f678ec2ffa189ebd76) under the [MIT license](LICENSE).
