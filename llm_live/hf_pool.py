"""Hugging Face Spaces chat demos as a live guest pool of open LLMs."""

import asyncio
import re
from urllib.parse import urlsplit

import aiohttp

API = "https://huggingface.co/api/spaces"
SEARCH_TERMS = (
    "llm chat",
    "chat",
    "chatbot",
    "qwen chat",
    "qwen",
    "qwen2",
    "qwen3",
    "llama chat",
    "llama",
    "llama-3",
    "mistral chat",
    "mistral",
    "mixtral",
    "gemma chat",
    "gemma",
    "deepseek chat",
    "deepseek",
    "ai assistant",
    "assistant",
    "chat-ui",
    "openchat",
    "phi",
    "smollm",
    "glm",
    "yi",
    "internlm",
    "falcon",
    "zephyr",
    "hermes",
    "olmo",
    "granite",
    "nemotron",
    "tinyllama",
    "vicuna",
    "dolphin",
    "gpt",
    "ai chat",
    "llm",
    "rag chat",
    "langchain chat",
    "gradio chat",
    "ollama",
    "vllm",
    "open-webui",
    "tutor",
    "copilot",
)
MAX_SPACES = 4000
NON_TEXT = re.compile(
    r"\b(tts|voice|speech|audio|whisper|music|video|flux|sdxl|diffusion|"
    r"image[-_ ]?gen|text[-_ ]?to[-_ ]?image|ocr|caption|chatterbox|asr|"
    r"kokoro|bark|clone|dubbing|avatar|3d|mesh|draw|paint|inpaint|upscal)\b",
    re.IGNORECASE,
)
HF_SPACE_RE = re.compile(
    r"^https?://huggingface\.co/spaces/([^/?#]+)/([^/?#]+)", re.IGNORECASE
)


def space_url(space_id: str, subdomain: str | None = None) -> str:
    if subdomain:
        return f"https://{subdomain}.hf.space"
    slug = re.sub(r"[^a-z0-9]+", "-", space_id.lower()).strip("-")
    return f"https://{slug}.hf.space"


def canonicalize_url(url: str) -> str:
    """Normalize URLs and convert huggingface.co/spaces/* to direct .hf.space."""
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return ""
    m = HF_SPACE_RE.match(url)
    if m:
        return space_url(f"{m.group(1)}/{m.group(2)}")
    parts = urlsplit(url)
    if not parts.netloc:
        return ""
    clean = f"{parts.scheme}://{parts.netloc}{parts.path or '/'}"
    if parts.query:
        clean += f"?{parts.query}"
    return clean


async def fetch_spaces(max_spaces: int = MAX_SPACES) -> list[tuple[str, str]]:
    """Return (name, runtime_url) pairs for RUNNING text-chat HF Spaces."""
    seen = {}
    sem = asyncio.Semaphore(6)

    async def fetch_one(http, term, sort):
        async with sem:
            try:
                async with http.get(
                    API,
                    params=[
                        ("search", term),
                        ("limit", "250"),
                        ("sort", sort),
                        ("direction", "-1"),
                        ("expand[]", "runtime"),
                        ("expand[]", "subdomain"),
                        ("expand[]", "sdk"),
                    ],
                    timeout=aiohttp.ClientTimeout(total=20),
                ) as res:
                    if res.status != 200:
                        return []
                    return await res.json()
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return []

    async with aiohttp.ClientSession() as http:
        tasks = [
            fetch_one(http, term, sort)
            for term in SEARCH_TERMS
            for sort in ("trendingScore", "likes", "lastModified")
        ]
        for batch in await asyncio.gather(*tasks):
            for space in batch:
                space_id = space.get("id", "")
                if not space_id or space_id in seen:
                    continue
                stage = (space.get("runtime") or {}).get("stage")
                if stage != "RUNNING":
                    continue
                if space.get("sdk") not in ("gradio", "docker", "streamlit", None):
                    continue
                if NON_TEXT.search(space_id):
                    continue
                url = space_url(space_id, space.get("subdomain"))
                seen[space_id] = (
                    space_id.split("/")[-1].replace("-", " ").replace("_", " ").title(),
                    url,
                )
                if len(seen) >= max_spaces:
                    break
            if len(seen) >= max_spaces:
                break
    return list(seen.values())
