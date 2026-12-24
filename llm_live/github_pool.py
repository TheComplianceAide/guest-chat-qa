"""Discover live deployed web-chat demos from public GitHub repositories."""

import asyncio
import os
import re
from urllib.parse import urlsplit

import aiohttp

from .hf_pool import canonicalize_url

API = "https://api.github.com/search/repositories"
QUERIES = [
    "chatgpt web free",
    "ai chatbot demo",
    "llm chat ui",
    "free gpt chat",
    "open source ai chat",
    "gradio llm chatbot",
    "streamlit ai chatbot",
    "nextjs ai chatbot",
]
SKIP_HOSTS = {
    "github.com",
    "github.io",
    "npmjs.com",
    "www.npmjs.com",
    "pypi.org",
    "hub.docker.com",
    "youtube.com",
    "www.youtube.com",
    "youtu.be",
    "twitter.com",
    "x.com",
    "discord.gg",
    "discord.com",
    "t.me",
    "medium.com",
    "docs.python.org",
    "arxiv.org",
}
NON_CHAT = re.compile(
    r"(docs\.|documentation|blog\.|wiki\.|youtube|twitter|discord|telegram|patreon)",
    re.IGNORECASE,
)


async def fetch_github_demos(max_demos: int = 400) -> list[tuple[str, str]]:
    """Return (name, url) pairs for live deployed chat apps listed on GitHub."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "guest-chat-qa",
    }
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    seen = {}
    async with aiohttp.ClientSession(headers=headers) as http:
        for q in QUERIES:
            if len(seen) >= max_demos:
                break
            try:
                async with http.get(
                    API,
                    params={"q": q, "sort": "stars", "per_page": 100},
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as res:
                    if res.status == 403 or res.status == 429:
                        break
                    if res.status != 200:
                        continue
                    data = await res.json()
            except Exception:
                continue
            for repo in data.get("items", []):
                hp = canonicalize_url(repo.get("homepage") or "")
                if not hp or hp in seen:
                    continue
                host = urlsplit(hp).netloc.lower()
                if host in SKIP_HOSTS or NON_CHAT.search(hp):
                    continue
                name = (repo.get("name") or host).replace("-", " ").replace("_", " ").title()
                seen[hp] = (name[:60], hp)
                if len(seen) >= max_demos:
                    break
            await asyncio.sleep(0.4)
    return list(seen.values())
