"""Free OpenAI-compatible HTTP API backends (zero-key public + optional keys)."""

import asyncio
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

NON_CHAT_MODEL = re.compile(
    r"(whisper|tts|stt|embed|bge-|e5-|rerank|diffusion|sdxl|flux|imagen|"
    r"dall-e|audio|voice|speech|transcrib|moderation|guard|ocr|vision-only|"
    r"solaria|nvr-|riva|sora|veo|music|video|lyria|kolors|cogvideo|wan2)",
    re.IGNORECASE,
)

# Zero-signup, zero-key public OpenAI-compatible endpoints (verified live 2026)
PUBLIC_API_CATALOGS = [
    {
        "provider": "OVHcloud",
        "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        "api_key": "",
        "filter_free_suffix": False,
        "default_models": ["gpt-oss-120b"],
        "max_models": 15,
        "quality": 140,
    },
    {
        "provider": "GrexLabs",
        "base_url": "https://www.grexlabs.in/api/v1",
        "api_key": "",
        "filter_free_suffix": True,
        "default_models": ["auto:free"],
        "max_models": 25,
        "quality": 145,
    },
    {
        "provider": "Kilo",
        "base_url": "https://ai-gateway.kilo.ai/api/v1",
        "api_key": "",
        "filter_free_suffix": True,
        "default_models": ["kilo-auto/free"],
        "max_models": 15,
        "quality": 142,
    },
    {
        "provider": "AIHorde",
        "base_url": "https://oai.aihorde.net/v1",
        "api_key": "0000000000",
        "filter_free_suffix": False,
        "default_models": [],
        "max_models": 12,
        "quality": 120,
    },
]

STATIC_PUBLIC_APIS = [
    {
        "name": "OpenAI Codex (codex-mini-latest)",
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "codex-mini-latest",
        "api_key": "",
        "quality": 195,
    },
    {
        "name": "Pollinations (openai-fast)",
        "url": "https://text.pollinations.ai/openai",
        "model": "openai-fast",
        "api_key": "",
        "quality": 132,
    },
    {
        "name": "FLM stonech.at (auto)",
        "url": "https://flm.stonech.at/v1/chat/completions",
        "model": "auto",
        "api_key": "",
        "quality": 135,
    },
    {
        "name": "Murakumo (free)",
        "url": "https://api.murakumo.cloud/v1/chat/completions",
        "model": "murakumo/free",
        "api_key": "",
        "quality": 130,
    },
]

# Optional bring-your-own-free-tier API providers (activated if env var is set)
KEYED_FREE_TIERS = [
    ("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile", 180),
    ("Groq Fast", "GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions", "llama-3.1-8b-instant", 178),
    ("Gemini API", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-2.5-flash", 185),
    ("OpenRouter Free", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions", "openrouter/free", 175),
    ("Cerebras", "CEREBRAS_API_KEY", "https://api.cerebras.ai/v1/chat/completions", "llama-3.3-70b", 182),
    ("Mistral Free", "MISTRAL_API_KEY", "https://api.mistral.ai/v1/chat/completions", "mistral-small-latest", 172),
    ("SambaNova", "SAMBANOVA_API_KEY", "https://api.sambanova.ai/v1/chat/completions", "Meta-Llama-3.3-70B-Instruct", 176),
    ("GitHub Models", "GITHUB_TOKEN", "https://models.inference.ai.azure.com/chat/completions", "gpt-4o-mini", 174),
    ("HF Router", "HF_TOKEN", "https://router.huggingface.co/v1/chat/completions", "Qwen/Qwen2.5-72B-Instruct", 170),
]

CUSTOM_FILE = Path("llm_live/custom_endpoints.json")


def load_custom_endpoints() -> list[dict]:
    if not CUSTOM_FILE.exists():
        return []
    try:
        data = json.loads(CUSTOM_FILE.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_custom_endpoint(entry: dict) -> list[dict]:
    items = load_custom_endpoints()
    items = [
        x for x in items
        if not (x.get("url") == entry.get("url") and x.get("model") == entry.get("model"))
    ]
    items.append(entry)
    CUSTOM_FILE.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_FILE.write_text(json.dumps(items, indent=2) + "\n")
    return items


async def _fetch_catalog(http: aiohttp.ClientSession, cfg: dict) -> list[dict]:
    base = cfg["base_url"].rstrip("/")
    chat_url = base + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
    models = list(cfg.get("default_models", []))
    try:
        async with http.get(
            base + "/models",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=12),
        ) as res:
            if res.status == 200:
                data = await res.json()
                for item in data.get("data", []):
                    mid = item.get("id") if isinstance(item, dict) else None
                    if not mid or NON_CHAT_MODEL.search(mid):
                        continue
                    if cfg.get("filter_free_suffix") and not (
                        mid.endswith(":free") or mid.endswith("/free")
                    ):
                        continue
                    if mid not in models:
                        models.append(mid)
    except Exception:
        pass
    out = []
    for i, mid in enumerate(models[: cfg.get("max_models", 15)]):
        out.append(
            {
                "name": f"{cfg['provider']} ({mid})",
                "url": chat_url,
                "model": mid,
                "api_key": cfg.get("api_key", ""),
                "quality": cfg.get("quality", 130) - min(i, 15),
            }
        )
    return out


async def _detect_local_servers(http: aiohttp.ClientSession) -> list[dict]:
    """Auto-discover local Ollama or LM Studio servers if running."""
    found = []
    for label, models_url, chat_url in [
        ("Ollama", "http://127.0.0.1:11434/v1/models", "http://127.0.0.1:11434/v1/chat/completions"),
        ("LM Studio", "http://127.0.0.1:1234/v1/models", "http://127.0.0.1:1234/v1/chat/completions"),
    ]:
        try:
            async with http.get(models_url, timeout=aiohttp.ClientTimeout(total=2)) as res:
                if res.status != 200:
                    continue
                data = await res.json()
                for item in data.get("data", [])[:5]:
                    mid = item.get("id")
                    if mid:
                        found.append(
                            {
                                "name": f"{label} ({mid})",
                                "url": chat_url,
                                "model": mid,
                                "api_key": "local",
                                "quality": 190,
                            }
                        )
        except Exception:
            pass
    return found


async def discover_free_api_endpoints() -> list[dict]:
    """Collect zero-key public APIs, local servers, env-keyed tiers & custom APIs."""
    endpoints = list(STATIC_PUBLIC_APIS)
    async with aiohttp.ClientSession() as http:
        batches = await asyncio.gather(
            *(_fetch_catalog(http, cfg) for cfg in PUBLIC_API_CATALOGS),
            _detect_local_servers(http),
            return_exceptions=True,
        )
        for batch in batches:
            if isinstance(batch, list):
                endpoints.extend(batch)

    for label, env_var, url, model, quality in KEYED_FREE_TIERS:
        key = os.environ.get(env_var, "").strip()
        if key:
            endpoints.append(
                {
                    "name": f"{label} ({model})",
                    "url": url,
                    "model": model,
                    "api_key": key,
                    "api_key_env": env_var,
                    "quality": quality,
                }
            )

    for item in load_custom_endpoints():
        if item.get("url") and item.get("model"):
            endpoints.append(
                {
                    "name": item.get("name") or f"Custom ({item['model']})",
                    "url": item["url"].strip(),
                    "model": item["model"].strip(),
                    "api_key": item.get("api_key", ""),
                    "quality": int(item.get("quality", 160)),
                }
            )
    return endpoints


async def call_api_endpoint(
    url: str,
    model: str,
    messages: list[dict],
    *,
    api_key: str = "",
    api_key_env: str = "",
    tools: list | None = None,
    tool_choice=None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float = 35.0,
) -> dict:
    """Invoke an OpenAI-compatible HTTP endpoint directly."""
    key = api_key or (os.environ.get(api_key_env, "").strip() if api_key_env else "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    started = time.monotonic()
    try:
        async with aiohttp.ClientSession() as http:
            async with http.post(
                url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as res:
                latency = round(time.monotonic() - started, 2)
                if res.status == 429 or res.status == 402:
                    return {"status": f"rate_limit_{res.status}", "latency": latency}
                if res.status >= 400:
                    return {"status": f"api_http_{res.status}", "latency": latency}
                data = await res.json(content_type=None)
                choices = data.get("choices") or []
                if not choices:
                    return {"status": "api_empty", "latency": latency}
                msg = choices[0].get("message") or {}
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls")
                if not content and not tool_calls:
                    # Some reasoning models place output in reasoning_content
                    content = msg.get("reasoning_content") or ""
                if not content and not tool_calls:
                    return {"status": "api_empty", "latency": latency}
                return {
                    "status": "ok",
                    "reply": content,
                    "tool_calls": tool_calls,
                    "raw_message": msg,
                    "latency": latency,
                    "model_used": data.get("model") or model,
                }
    except asyncio.TimeoutError:
        return {"status": "api_timeout", "latency": round(time.monotonic() - started, 2)}
    except Exception as exc:
        return {
            "status": "api_error",
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
            "latency": round(time.monotonic() - started, 2),
        }
