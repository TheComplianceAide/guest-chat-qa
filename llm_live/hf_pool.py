"""Hugging Face Spaces chat demos as a large guest pool of open LLMs."""

import asyncio

import aiohttp

API = "https://huggingface.co/api/spaces"
SEARCH_TERMS = ("chat", "chatbot", "chat-ui", "assistant", "llm")
MAX_SPACES = 400


def space_url(space_id: str) -> str:
    return "https://" + space_id.replace("/", "-").lower() + ".hf.space"


async def fetch_spaces() -> list[tuple[str, str]]:
    """Return (name, runtime_url) pairs for public chat-flavored Spaces."""
    seen = {}
    async with aiohttp.ClientSession() as http:
        for term in SEARCH_TERMS:
            try:
                async with http.get(
                    API,
                    params={"search": term, "limit": 500, "sort": "trendingScore"},
                    timeout=aiohttp.ClientTimeout(total=30),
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
                url = space_url(space_id)
                seen[space_id] = (
                    space_id.split("/")[-1].replace("-", " ").title(),
                    url,
                )
                if len(seen) >= MAX_SPACES:
                    break
    return list(seen.values())
