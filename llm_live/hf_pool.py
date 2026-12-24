"""Hugging Face Spaces chat demos as a live guest pool of open LLMs."""

import asyncio
import re
from urllib.parse import urlsplit

import aiohttp

API = "https://huggingface.co/api/spaces"
SEARCH_TERMS = (
    "llm chat",
    "chatbot",
    "qwen chat",
    "llama chat",
    "mistral chat",
    "gemma chat",
    "deepseek chat",
    "ai assistant",
    "chat-ui",
    "openchat",
)
MAX_SPACES = 500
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


async def fetch_spaces() -> list[tuple[str, str]]:
    """Return (name, runtime_url) pairs for RUNNING text-chat HF Spaces."""
    seen = {}
    async with aiohttp.ClientSession() as http:
        for term in SEARCH_TERMS:
            for sort in ("trendingScore", "likes"):
                if len(seen) >= MAX_SPACES:
                    break
                try:
                    async with http.get(
                        API,
                        params=[
                            ("search", term),
                            ("limit", "100"),
                            ("sort", sort),
                            ("direction", "-1"),
                            ("expand[]", "runtime"),
                            ("expand[]", "subdomain"),
                            ("expand[]", "sdk"),
                        ],
                        timeout=aiohttp.ClientTimeout(total=20),
                    ) as res:
                        if res.status != 200:
                            continue
                        spaces = await res.json()
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    continue
                for space in spaces:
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
                    if len(seen) >= MAX_SPACES:
                        break
    return list(seen.values())
