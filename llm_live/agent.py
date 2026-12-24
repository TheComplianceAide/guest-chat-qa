"""Self-seeding agent: the relay's own LLM endpoint drives continuous discovery."""

import asyncio
import difflib
import json
import random
import re
from datetime import datetime, UTC
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

from config import SEARCH_QUERIES
from database import Database
from database import Chatbot
from searcher import Searcher
from url_filter import URLFilter

from .api_backends import discover_free_api_endpoints
from .hf_pool import canonicalize_url, fetch_spaces
from .relay import SiteSpec, spec_key

DISCOVERY_ANGLES = [
    "free no-login consumer AI web chat sites and playgrounds",
    "hosted Gradio, Streamlit, Chainlit, or Vercel open-source LLM chat demos",
    "specific open-weight model online chat demos (Qwen, DeepSeek, Llama, Gemma, Mistral, GLM, Nemotron, Olmo)",
    "privacy-first, anonymous, zero-registration AI chat frontends",
    "academic, research lab, or developer AI model playgrounds open to guests",
    "international and multilingual free AI web chat portals",
]

EXTRA_SEEDS_QUERIES = [
    "free AI chat online",
    "anonymous AI chatbot",
    "chat with Qwen online",
    "chat with DeepSeek free",
    "chat with Llama online",
    "chat with Gemma online",
    "chat with Mistral free",
    "site:streamlit.app AI chatbot",
    "site:vercel.app AI chat",
    "site:hf.space LLM chat",
    "site:netlify.app AI chat",
    "site:pages.dev AI chat",
    "open source LLM playground",
    "try AI assistant online",
    "no login AI chat",
    "free LLM chat demo",
    "webgpu LLM chat online",
    "free GPT chat online",
    "AI search chat free",
    "privacy AI chat guest",
]

_STOPWORDS = {"the", "a", "an", "to", "for", "with", "of", "in", "on", "and", "or", "no", "free"}


def _query_tokens(q: str) -> set[str]:
    toks = set(re.findall(r"[a-z0-9]+", q.lower()))
    return toks - _STOPWORDS or toks


def is_too_similar_query(candidate: str, history: list[str]) -> bool:
    """Reject exact repeats or near-rephrases of recently searched queries."""
    cand_low = " ".join(candidate.lower().split())
    cand_toks = _query_tokens(cand_low)
    if not cand_toks:
        return True
    for past in history:
        past_low = " ".join(past.lower().split())
        if cand_low == past_low:
            return True
        if difflib.SequenceMatcher(None, cand_low, past_low).ratio() > 0.66:
            return True
        past_toks = _query_tokens(past_low)
        union = cand_toks | past_toks
        if union and (len(cand_toks & past_toks) / len(union)) >= 0.62:
            return True
    return False


class AgentEngine:
    """Searches for new guest chats via its own /v1 endpoint, verifies, and logs."""

    def __init__(self, base_url: str, log_path: Path, relay=None, pool=None):
        self.relay = relay
        self.pool = pool or (relay.pool if relay else None)
        self.base_url = base_url.rstrip("/") + "/v1/chat/completions"
        self.log_path = log_path
        self.running = False
        self.task = None
        self.status = {
            "cycles": 0,
            "last_cycle": None,
            "found_total": 0,
            "verified_live_total": 0,
            "running": False,
            "last_queries": [],
            "last_verified": [],
            "last_error": None,
        }

    def log(self, entry):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as handle:
            handle.write(json.dumps({"at": datetime.now(UTC).isoformat(), **entry}) + "\n")

    async def ask(
        self,
        prompt: str,
        *,
        model: str = "guest-auto",
        temperature: float | None = None,
        timeout: int = 120,
    ):
        """One turn through the relay's own OpenAI-compatible endpoint."""
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            }
            if temperature is not None:
                payload["temperature"] = temperature
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    self.base_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as res:
                    if res.status != 200:
                        return None, f"http_{res.status}"
                    data = await res.json()
                    content = data["choices"][0]["message"]["content"]
                    via = data.get("system_fingerprint", "")
                    return content, via
        except Exception as exc:
            return None, f"{type(exc).__name__}"

    async def _propose_queries(
        self, known: list[str], recent_queries: list[str], cycle_num: int
    ) -> list[str]:
        angle = DISCOVERY_ANGLES[(cycle_num - 1) % len(DISCOVERY_ANGLES)]
        avoid_block = "\n".join(f"- {q}" for q in recent_queries[:12]) or "- (none yet)"
        prompt = (
            f"Focus angle for this round: {angle}.\n"
            "Propose 3 SHORT (2 to 5 words each), distinct web search queries to find "
            "live interactive AI chat web apps (not blogs/lists). Keep queries concise "
            "so search engines return plenty of results.\n"
            f"Already known sites: {', '.join(known[:6]) or 'ChatGPT, Gemini, Duck.ai'}.\n"
            f"DO NOT repeat or rephrase any of these recent queries:\n{avoid_block}\n\n"
            "Output EXACTLY 3 lines, each starting with 'QUERY: ' followed by the query."
        )
        raw, via = await self.ask(
            prompt, model="guest-fanout-3", temperature=0.9, timeout=120
        )
        if not raw:
            raw, via = await self.ask(
                prompt, model="guest-auto", temperature=0.9, timeout=120
            )
        queries = []
        seen_for_dedup = list(recent_queries[:30])
        for match in re.finditer(
            r"QUERY\s*:\s*(.+?)(?=\s+QUERY\s*:|\n|$)", raw or "", re.I
        ):
            q = match.group(1).strip().strip("\"'`-• ")
            words = q.split()
            if (
                6 <= len(q) <= 65
                and 2 <= len(words) <= 6
                and "http" not in q.lower()
                and not is_too_similar_query(q, seen_for_dedup)
            ):
                queries.append(q)
                seen_for_dedup.append(q)
        used_brain = bool(queries)
        if len(queries) < 3:
            fallback_pool = list(EXTRA_SEEDS_QUERIES) + list(SEARCH_QUERIES)
            random.shuffle(fallback_pool)
            for fb in fallback_pool:
                if fb not in queries and not is_too_similar_query(fb, seen_for_dedup):
                    queries.append(fb)
                    seen_for_dedup.append(fb)
                if len(queries) >= 3:
                    break
            # If even all fallbacks were used recently, allow fresh random pick
            while len(queries) < 3 and fallback_pool:
                pick = fallback_pool.pop()
                if pick not in queries:
                    queries.append(pick)
        self.log({
            "event": "queries",
            "cycle": cycle_num,
            "angle": angle,
            "via": via,
            "used_brain": used_brain,
            "queries": queries[:3],
            "brain_reply": (raw or "")[:240],
        })
        return queries[:3]

    async def _triage_candidates(self, candidates: list) -> list:
        """Batch-judge candidates in ONE relay call instead of one per URL."""
        if len(candidates) <= 4:
            return candidates
        batch = candidates[:15]
        lines = [
            f"{i + 1}. {c.title[:70]} | {c.url[:90]}"
            for i, c in enumerate(batch)
        ]
        prompt = (
            "Below are web search results. Pick ONLY the numbers of pages "
            "that look like live, interactive AI chatbot web apps a visitor "
            "can chat with without signing up (skip blogs, news, lists, docs).\n\n"
            + "\n".join(lines)
            + "\n\nReply with ONLY the chosen numbers separated by commas, "
            "e.g. 1, 3, 5 (or NONE)."
        )
        raw, via = await self.ask(prompt, model="guest-auto", timeout=100)
        chosen = []
        if raw and "NONE" not in raw.upper()[:12]:
            nums = {int(n) for n in re.findall(r"\b(\d{1,2})\b", raw)}
            chosen = [batch[i - 1] for i in sorted(nums) if 1 <= i <= len(batch)]
        self.log({
            "event": "triage",
            "via": via,
            "candidates": len(batch),
            "selected": len(chosen),
            "brain_reply": (raw or "")[:160],
        })
        # If brain returned nothing usable, fall back to top URLFilter-scored items
        return chosen[:10] if chosen else batch[:8]

    async def cycle(self):
        cycle_num = self.status["cycles"] + 1
        db = Database()
        searcher = Searcher(db)
        url_filter = URLFilter()

        # Step 0: If no verified-live endpoints exist yet, bootstrap by probing top pool sites.
        if self.relay and not self.pool.verified_live():
            boot = await self.relay.sweep(count=15, concurrency=5)
            self.log({"event": "bootstrap_sweep", "cycle": cycle_num, "stats": boot})

        # Step 1: Pull fresh RUNNING text-chat Hugging Face Spaces.
        hf_added = []
        if self.pool:
            try:
                for name, url in await fetch_spaces():
                    if self.pool.add(name, url, quality=25):
                        hf_added.append({"name": name, "url": url})
                if hf_added:
                    self.pool.save()
            except Exception as exc:
                self.log({"event": "hf_refresh_error", "error": str(exc)[:120]})
            # Refresh free zero-key HTTP API catalogs every 3 cycles
            if cycle_num % 3 == 1:
                try:
                    for item in await discover_free_api_endpoints():
                        self.pool.add_api(
                            item["name"],
                            item["url"],
                            item["model"],
                            api_key=item.get("api_key", ""),
                            api_key_env=item.get("api_key_env", ""),
                            quality=item.get("quality", 135),
                        )
                    self.pool.save()
                except Exception:
                    pass

        # Step 2: Ask the relay's own endpoint for diverse, non-repeating search queries.
        known = [s.name for s in (self.pool.verified_live()[:6] if self.pool else [])]
        recent_queries = [h.query for h in db.get_search_history(limit=35)]
        queries = await self._propose_queries(known, recent_queries, cycle_num)

        # Step 3: Search & pre-filter with URLFilter (skips blogs/news/non-http).
        raw_results = []
        seen_urls = set()
        for query in queries:
            for r in await searcher.search(query, max_results=10):
                canon = canonicalize_url(r.url)
                if not canon or canon in seen_urls or db.url_exists(canon):
                    continue
                if url_filter.is_blocked(canon):
                    continue
                seen_urls.add(canon)
                r.url = canon
                raw_results.append(r)

        # Prioritize by URLFilter score, then batch-triage with the relay LLM.
        raw_results.sort(key=lambda r: url_filter.score_url(r.url).score, reverse=True)
        self.log({
            "event": "search_done",
            "cycle": cycle_num,
            "raw_results": len(raw_results),
        })
        shortlist = await self._triage_candidates(raw_results)

        # Step 4: Live-probe triaged web candidates directly (ground-truth Paris+42).
        found = []
        verified = []
        if shortlist and self.relay:
            sem = asyncio.Semaphore(3)

            async def _test_web(r):
                async with sem:
                    name = (r.title or r.url)[:80]
                    spec = SiteSpec(name, r.url, quality=40)
                    try:
                        ok = await self.relay.probe(spec)
                    except Exception:
                        ok = False
                    if ok:
                        found.append({"url": r.url, "name": name})
                        verified.append({"url": r.url, "name": name})
                        db.add_chatbot(
                            Chatbot(
                                name=name,
                                url=r.url,
                                type="consumer",
                                is_accessible=True,
                                guest_status="verified",
                            )
                        )
                        if self.pool:
                            self.pool.add(name, r.url, quality=45)
                    else:
                        db.add_scanned_url(r.url, "none")

            await asyncio.gather(*(_test_web(r) for r in shortlist))
            if self.pool:
                self.pool.save()

        # Step 5: Concurrently live-probe up to 12 untested seeds from the pool.
        if self.relay and self.pool:
            untested = [
                s for s in self.pool.specs
                if not self.pool.health.get(spec_key(s), {}).get("last_status")
            ]
            # Prefer newly added HF Spaces + higher quality untested seeds
            untested.sort(key=lambda s: -s.quality)
            sem = asyncio.Semaphore(4)

            async def _probe_one(spec):
                async with sem:
                    try:
                        if await self.relay.probe(spec):
                            verified.append({"url": spec.url, "name": spec.name})
                    except Exception:
                        pass

            await asyncio.gather(*(_probe_one(s) for s in untested[:12]))
            self.pool.save()

        self.status["cycles"] += 1
        self.status["found_total"] += len(found) + len(hf_added)
        self.status["verified_live_total"] += len(verified)
        self.status["last_queries"] = queries
        self.status["last_verified"] = verified
        self.status["last_cycle"] = datetime.now(UTC).isoformat()
        self.log({
            "event": "cycle_done",
            "cycle": cycle_num,
            "queries": queries,
            "hf_added": len(hf_added),
            "crawled": len(shortlist),
            "found": found,
            "verified_live": verified,
            "pool_verified_count": len(self.pool.verified_live()) if self.pool else 0,
        })
        return {
            "queries": queries,
            "hf_added": len(hf_added),
            "found": found,
            "verified_live": verified,
        }

    async def loop(self, interval=1800):
        self.running = True
        self.status["running"] = True
        try:
            while self.running:
                try:
                    await self.cycle()
                    self.status["last_error"] = None
                except Exception as exc:
                    self.status["last_error"] = f"{type(exc).__name__}: {exc}"
                    self.log({"event": "error", "error": self.status["last_error"]})
                for _ in range(int(interval / 5)):
                    if not self.running:
                        break
                    await asyncio.sleep(5)
        finally:
            self.status["running"] = False

    def start(self, interval=1800):
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.loop(interval))

    def stop(self):
        self.running = False
