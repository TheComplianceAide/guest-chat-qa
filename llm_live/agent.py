"""Self-seeding agent: the relay's own endpoint drives continuous discovery."""

import asyncio
import json
import time
from datetime import datetime, UTC
from pathlib import Path

import aiohttp

from config import SEARCH_QUERIES
from crawler import Crawler
from database import Database
from detector import Detector
from searcher import Searcher


class AgentEngine:
    """Searches for new guest chats, judged and logged, on a loop."""

    def __init__(self, base_url: str, log_path: Path, pool=None):
        self.pool = pool
        self.base_url = base_url.rstrip("/") + "/v1/chat/completions"
        self.log_path = log_path
        self.running = False
        self.task = None
        self.status = {"cycles": 0, "last_cycle": None, "found_total": 0,
                       "running": False, "last_error": None}

    def log(self, entry):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as handle:
            handle.write(json.dumps({"at": datetime.now(UTC).isoformat(), **entry}) + "\n")

    async def ask(self, prompt: str, timeout=300):
        """One turn through the relay's own OpenAI-compatible endpoint."""
        async with aiohttp.ClientSession() as http:
            async with http.post(
                self.base_url,
                json={"model": "guest-fanout",
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as res:
                if res.status != 200:
                    return None
                data = await res.json()
                return data["choices"][0]["message"]["content"]

    async def cycle(self):
        db = Database()
        searcher = Searcher(db)
        detector = Detector(db, seed=False)
        stats = list(db.get_stats().get("scanned_by_type", {}).items())
        known = [b.name for b in db.get_all_chatbots()[:15] if b.name]

        prompt = (
            "You help discover public AI chatbot websites that work without "
            f"an account. Known ones include: {', '.join(known[:8])}. "
            "Web search dorks already used:\n" + "\n".join(SEARCH_QUERIES[:6])
            + "\n\nPropose 3 NEW diverse search queries (one per line, each "
            "prefixed with 'QUERY: ') likely to find chat demo pages not yet "
            "cataloged. "
            f"Database has {stats} prior scans."
        )
        raw = await self.ask(prompt)
        queries = []
        for line in (raw or "").splitlines():
            match = re.match(r"(?:query|QUERY)\s*:\s*(.+)", line.strip())
            if not match:
                continue
            q = match.group(1).strip()
            if 8 < len(q) < 120 and "http" not in q.lower() and len(q.split()) >= 2:
                queries.append(q)
        queries = queries[:3] or list(SEARCH_QUERIES)[:3]
        self.log({"event": "queries", "queries": queries, "brain_reply": (raw or "")[:200]})

        found = []
        async with Crawler(headless=True) as crawler:
            for query in queries:
                results = await searcher.search(query, max_results=10)
                for r in results:
                    if db.url_exists(r.url):
                        continue
                    verdict = await self.ask(
                        f"Is '{r.title}' ({r.url}) likely to be an interactive "
                        "AI chat page a visitor can use without signing in? "
                        "Answer with exactly one word: YES or NO."
                    )
                    self.log({"event": "judge", "url": r.url,
                              "verdict": (verdict or "")[:20]})
                    first = (verdict or "").strip().split()
                    if not first or first[0].upper() != "YES":
                        db.add_scanned_url(r.url, "none")
                        continue
                    crawl = await crawler.crawl(r.url)
                    if crawl.error:
                        db.add_scanned_url(r.url, "error", crawl.error)
                        continue
                    detection = detector.detect(crawl)
                    if detection.is_chatbot:
                        detector.save_detection(detection)
                        found.append({"url": crawl.final_url,
                                      "name": detection.page_title or r.title})
                        if self.pool:
                            self.pool.add(
                                detection.page_title or r.title,
                                crawl.final_url,
                                quality=20,
                            )
                            self.pool.save()
                    else:
                        db.add_scanned_url(crawl.final_url, "none")
        self.status["cycles"] += 1
        self.status["found_total"] += len(found)
        self.status["last_cycle"] = datetime.now(UTC).isoformat()
        self.log({"event": "cycle_done", "queries": queries, "found": found})
        return {"queries": queries, "found": found}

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
