"""Site-agnostic signed-out relay across a large pool of public guest chats."""

import asyncio
import difflib
import aiohttp
import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import Error as BrowserError
from playwright.async_api import TimeoutError as BrowserTimeout

from guest_qa.run import VIEW
from guest_qa.sample import (
    AGE,
    LOGIN,
    VERIFY,
    answer_blocks,
    blocking_notice,
    follow,
    guest_box,
    send_once,
)

from .sites import CURATED, KNOWN_HOSTS
from .classifier import HeuristicGate, get_gate

SEND_COOLDOWN = 3.0
OPEN_TIMEOUT = 25000.0
REPLY_TIMEOUT = 75.0
ATTEMPT_CAP = 16
TOTAL_BUDGET = 240.0
COOLDOWN = 1800.0

COMPOSER = (
    "textarea, [role=textbox], [contenteditable=true]"
)
ANSWERS = (
    ".prose, .markdown, main p, main [role=article], main .markdown, "
    "main [class*=message], article p, article, [role=log], "
    "[data-testid=bot], [class*=response], [class*=assistant]"
)

NOT_ANSWER = re.compile(
    r"sign in|sign up|log in|verify you|just a moment|checking your browser"
    r"|confirm your age|rate limit|too many requests|something went wrong"
    r"|unable to (?:respond|complete)|an error occurred|failed to (?:send|generate)"
    r"|please wait|loading",
    re.IGNORECASE,
)
SERVICE_ERROR = re.compile(
    r"something went wrong|unable to (?:respond|complete)|an error occurred"
    r"|failed to (?:send|generate)|rate limit exceeded|too many requests",
    re.IGNORECASE,
)


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class SiteSpec:
    name: str
    url: str
    quality: int = 50


class ChatSession:
    """One signed-out page on one pool site, reused across turns."""

    def __init__(self, browser, spec: SiteSpec, run_root: Path):
        self.spec = spec
        self.run_root = run_root / urlsplit(spec.url).netloc.replace(":", "-")
        self.browser = browser
        self.ctx = None
        self.page = None
        self.last_used = time.monotonic()
        self.turn = 0
        self.last_send = 0.0

    async def open(self):
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.ctx = await self.browser.new_context(viewport=VIEW, accept_downloads=False)
        self.ctx.set_default_timeout(8000)
        self.page = await self.ctx.new_page()
        response = await self.page.goto(
            self.spec.url, wait_until="domcontentloaded", timeout=OPEN_TIMEOUT
        )
        await asyncio.sleep(4)
        if not response or response.status >= 400:
            raise RelayError(f"page_error_{response.status if response else 'none'}")
        await self.entry_quirks()
        text = await self.page.text_content("body", timeout=5000) or ""
        if VERIFY.search(self.page.url) or VERIFY.search(
            await self.page.title() + "\n" + text
        ):
            raise RelayError("verification")
        if AGE in text:
            raise RelayError("age_check")
        if not await self.composer():
            raise RelayError("sign_in" if LOGIN.search(text) else "no_composer")

    async def entry_quirks(self):
        host = urlsplit(self.page.url).netloc
        product = next(
            (p for h, p in KNOWN_HOSTS.items() if host == h or host.endswith("." + h)),
            None,
        )
        if product == "Perplexity":
            decline = self.page.get_by_role("button", name="Decline optional")
            if await decline.is_visible():
                await decline.click()
        elif product == "Microsoft Copilot" and urlsplit(self.page.url).hostname in {
            "copilot.com",
            "www.copilot.com",
            "copilot.microsoft.com",
        }:
            go = self.page.get_by_role("button", name="Go to Chat", exact=True)
            if await go.is_visible():
                self.page = await follow(self.page, go)

    async def composer(self):
        host = urlsplit(self.page.url).netloc
        product = next(
            (p for h, p in KNOWN_HOSTS.items() if host == h or host.endswith("." + h)),
            None,
        )
        if product:
            box = await guest_box(self.page, product)
        else:
            box = None
        if box is None:
            box = self.page.locator(COMPOSER).locator("visible=true").last
        if await box.count() != 1:
            return None
        try:
            await box.wait_for(state="visible", timeout=4000)
        except BrowserTimeout:
            return None
        if not await box.is_editable():
            return None
        return box

    async def blocks(self):
        return await self.page.locator(ANSWERS).evaluate_all(
            """nodes => nodes.filter(n=>n.getClientRects().length &&
            n.checkVisibility({opacityProperty:true,visibilityProperty:true}) &&
            !n.closest('button,nav,aside,header,footer,textarea,[contenteditable=true],[role=textbox],[role=menu],[role=dialog],[role=alert],[aria-hidden=true],[inert]'))
            .map(n=>n.innerText.trim()).filter(Boolean)"""
        )

    async def composer_limit(self):
        """Static per-message cap from the DOM, if the composer exposes one."""
        box = await self.composer()
        if box is None:
            return None
        try:
            limit = await box.evaluate(
                "n => (n.maxLength && n.maxLength > 0 && n.maxLength < 10000000)"
                " ? n.maxLength : (n.getAttribute('maxlength')"
                " ? parseInt(n.getAttribute('maxlength')) : null)"
            )
            return limit
        except BrowserError:
            return None

    async def send(self, message: str) -> dict:
        waited = time.monotonic() - self.last_send
        if waited < SEND_COOLDOWN:
            await asyncio.sleep(SEND_COOLDOWN - waited)
        self.last_send = time.monotonic()
        self.turn += 1
        folder = self.run_root / f"{datetime.now(UTC).strftime('%H%M%S')}-{self.turn:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"service": self.spec.name, "events": {}, "attempted": False}
        try:
            notice = await blocking_notice(self.page)
            if notice:
                raise RelayError(notice)
            box = await self.composer()
            if box is None:
                raise RelayError("no_composer")
            prior = set(await self.blocks())
            await box.fill(message)
            await self.page.screenshot(path=folder / "question.png")
            await send_once(self.page, box, meta)
            reply = await self.wait_for_reply(message, prior)
            await self.page.screenshot(path=folder / "turn.png")
            return {"reply": reply, "status": "ok", "at": now()}
        except (BrowserError, BrowserTimeout) as exc:
            detail = re.sub(r"https?://\S+", "[URL]", str(exc).splitlines()[0])[:200]
            return {"status": "browser_error", "error": detail, "at": now()}

    async def wait_for_reply(self, message, prior):
        started = time.monotonic()
        stable_since = None
        previous = None
        while time.monotonic() - started < REPLY_TIMEOUT:
            await asyncio.sleep(0.4)
            text = await self.page.text_content("body", timeout=5000) or ""
            if AGE in text:
                raise RelayError("age_check")
            if VERIFY.search(text) or VERIFY.search(await self.page.title()):
                raise RelayError("verification")
            notice = await blocking_notice(self.page)
            if notice:
                raise RelayError(notice)
            candidates = [
                s
                for s in await self.blocks()
                if s not in prior and s.lower() != message.lower().strip()
            ]
            good = [s for s in candidates if not SERVICE_ERROR.search(s)]
            if candidates and not good:
                raise RelayError("service_error")
            candidate = max(good, key=len) if good else None
            if candidate != previous:
                previous, stable_since = candidate, time.monotonic()
            if not candidate or time.monotonic() - stable_since < 1.5:
                continue
            if await self.page.get_by_role(
                "button",
                name=re.compile(
                    r"^Stop (generating|response|streaming|responding)", re.IGNORECASE
                ),
            ).count():
                continue
            if not await blocking_notice(self.page):
                return candidate
        raise RelayError("reply_timeout")

    async def close(self):
        if self.ctx:
            try:
                await self.ctx.close()
            except BrowserError:
                pass
        self.ctx = None
        self.page = None


class RelayError(Exception):
    """A turn could not be completed, with a short user-facing reason."""


class SitePool:
    """All candidate sites plus per-host health memory."""

    def __init__(self, pool_path: Path):
        self.path = pool_path
        self.specs: list[SiteSpec] = []
        self.health: dict[str, dict] = {}
        self._load()

    def _load(self):
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.specs = [
                SiteSpec(s["name"], s["url"], s.get("quality", 50))
                for s in data.get("specs", [])
            ]
            self.health = data.get("health", {})
        # Monotonic timestamps do not survive a restart; clamp stale cooldowns.
        now_active = time.monotonic()
        for state in self.health.values():
            if state.get("cooldown_until", 0) > now_active + COOLDOWN:
                state["cooldown_until"] = now_active + COOLDOWN
        known_urls = {s.url for s in self.specs}
        for i, (name, url) in enumerate(CURATED):
            if url not in known_urls:
                self.specs.append(SiteSpec(name, url, quality=100 - i))

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "specs": [s.__dict__ for s in self.specs],
                    "health": self.health,
                },
                indent=1,
            )
            + "\n"
        )

    def add(self, name: str, url: str, quality: int = 20):
        if any(s.url == url for s in self.specs):
            return False
        self.specs.append(SiteSpec(name, url, quality))
        return True

    def ordered(self):
        active = time.monotonic()
        scored = []
        for spec in self.specs:
            host = urlsplit(spec.url).netloc
            state = self.health.get(host, {})
            if state.get("cooldown_until", 0) > active:
                continue
            penalty = state.get("fail_count", 0) * 10
            scored.append((-spec.quality + penalty, spec))
        return [s for _, s in sorted(scored, key=lambda p: p[0])]

    def record(self, url: str, ok: bool):
        host = urlsplit(url).netloc
        state = self.health.setdefault(host, {"fail_count": 0})
        if ok:
            state["fail_count"] = 0
            state.pop("cooldown_until", None)
        else:
            state["fail_count"] += 1
            if state["fail_count"] >= 2:
                state["cooldown_until"] = time.monotonic() + COOLDOWN

    def mark_live(self, url: str, latency: float):
        host = urlsplit(url).netloc
        state = self.health.setdefault(host, {"fail_count": 0})
        state["last_live_at"] = now()
        state["last_status"] = "ok"
        if latency:
            state["latency"] = latency

    def mark_dead(self, url: str, status: str):
        host = urlsplit(url).netloc
        state = self.health.setdefault(host, {"fail_count": 0})
        state["last_status"] = status

    def mark_context(self, url: str, context_chars: int, composer_limit=None):
        host = urlsplit(url).netloc
        state = self.health.setdefault(host, {"fail_count": 0})
        state["context_chars"] = context_chars
        if composer_limit:
            state["composer_limit"] = composer_limit


class RelayManager:
    """Owns the browser, the site pool, and automatic routing across it."""

    IDLE_LIMIT = 900.0

    def __init__(self, run_root: Path, pool_path: Path):
        self.run_root = run_root
        self.pool = SitePool(pool_path)
        self.gate = get_gate()
        self.playwright = None
        self.browser = None
        self.sessions = {}

    async def start(self):
        from playwright.async_api import async_playwright

        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=True)

    async def stop(self):
        for session in self.sessions.values():
            try:
                await session.close()
            except BrowserError:
                pass
        self.sessions.clear()
        if self.browser:
            try:
                await self.browser.close()
            except Exception:
                pass
        if self.playwright:
            await self.playwright.stop()

    async def chat_auto(self, session_id: str, message: str) -> dict:
        """Route across the pool until a site returns a real LLM reply."""
        attempts = []
        started = time.monotonic()
        for spec in self.pool.ordered()[:ATTEMPT_CAP]:
            if time.monotonic() - started > TOTAL_BUDGET:
                break
            attempt_started = time.monotonic()
            result = await self._try(spec, session_id, message)
            latency = round(time.monotonic() - attempt_started, 1)
            attempts.append(
                {"site": spec.name, "url": spec.url, "status": result["status"],
                 "seconds": latency}
            )
            reply = " ".join(result.get("reply", "").splitlines())
            echo = message.lower().strip()
            if reply.lower().startswith(echo):
                reply = reply[len(echo):].lstrip(" .:;")
            if result["status"] == "ok" and self.gate.check(reply, message):
                self.pool.record(spec.url, True)
                self.pool.mark_live(spec.url, latency)
                self.pool.save()
                return {
                    "status": "ok",
                    "reply": reply,
                    "site": spec.name,
                    "attempts": attempts,
                    "at": now(),
                }
            self.pool.record(spec.url, False)
            self.pool.mark_dead(spec.url, result["status"])
        self.pool.save()
        return {"status": "all_failed", "attempts": attempts, "at": now()}

    async def chat_fanout(self, session_id: str, message: str, size: int = 10):
        """Ask several endpoints the same question; return the best answer."""
        candidates = self.pool.ordered()[: max(size, 4)]
        started = time.monotonic()
        results = await asyncio.gather(
            *(self._try(spec, session_id, message) for spec in candidates),
            return_exceptions=True,
        )
        attempts, answers = [], []
        for spec, result in zip(candidates, results):
            if isinstance(result, Exception):
                status, reply = f"crash_{type(result).__name__}", ""
            else:
                status, reply = result["status"], result.get("reply", "")
            if status == "ok" and self.gate.check(reply, message):
                echo = message.lower().strip()
                if reply.lower().startswith(echo):
                    reply = reply[len(echo):].lstrip(" .:;")
                answers.append({"site": spec.name, "reply": reply})
                self.pool.record(spec.url, True)
                self.pool.mark_live(spec.url, round(time.monotonic() - started, 1))
            else:
                attempts.append({"site": spec.name, "status": status})
                self.pool.record(spec.url, False)
                self.pool.mark_dead(spec.url, status)
        self.pool.save()
        if not answers:
            return {"status": "all_failed", "attempts": attempts, "at": now()}
        best = pick_best(answers, message, self.gate)
        return {
            "status": "ok",
            "reply": best["reply"],
            "site": best["site"],
            "attempts": attempts,
            "answers": len(answers),
            "at": now(),
        }

    async def probe(self, spec):
        """Cheap freshness probe: does this endpoint still return live text?"""
        result = await self._try(spec, "prober", "Reply with the single word: ready")
        ok = result["status"] == "ok" and self.gate.check(
            result.get("reply", ""), "Reply with the single word: ready"
        )
        if ok:
            self.pool.record(spec.url, True)
            self.pool.mark_live(spec.url, 0.0)
        else:
            self.pool.record(spec.url, False)
            self.pool.mark_dead(spec.url, result["status"])
        return ok

    async def sweep(self, count: int = 200, concurrency: int = 8, progress=None):
        """Bulk pre-verify seeds: HTTP check first, browser probe for passers."""
        candidates = []
        seen = set()
        for spec in self.pool.specs:
            host = urlsplit(spec.url).netloc
            if host in seen:
                continue
            state = self.pool.health.get(host, {})
            if state.get("last_live_at") or state.get("fail_count", 0) >= 2:
                continue
            seen.add(host)
            candidates.append(spec)
            if len(candidates) >= count:
                break
        stats = {"checked": 0, "http_dead": 0, "probed": 0, "ok": 0}
        sem = asyncio.Semaphore(concurrency)

        async def http_alive(url):
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.head(
                        url,
                        timeout=aiohttp.ClientTimeout(total=10),
                        allow_redirects=True,
                    ) as res:
                        # 405 means the host is up but rejects HEAD; still probe it.
                        return res.status < 400 or res.status == 405
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                return False

        async def handle(spec):
            async with sem:
                if not await http_alive(spec.url):
                    self.pool.record(spec.url, False)
                    self.pool.mark_dead(spec.url, "http_dead")
                    stats["http_dead"] += 1
                    return
                try:
                    if await self.probe(spec):
                        stats["ok"] += 1
                except Exception:
                    pass
                stats["probed"] += 1

        tasks = [asyncio.create_task(handle(s)) for s in candidates]
        done = 0
        for coro in asyncio.as_completed(tasks):
            await coro
            done += 1
            stats["checked"] = done
            if progress:
                progress(stats)
        self.pool.save()
        return stats

    async def measure_context(self, spec):
        """Ladder-probe an endpoint's effective context, in characters."""
        session = self.sessions.get(("ctx", spec.url))
        if session is None:
            session = ChatSession(self.browser, spec, self.run_root)
            self.sessions[("ctx", spec.url)] = session
        try:
            if session.page is None:
                await session.open()
        except RelayError as exc:
            return {"status": str(exc)}
        static_limit = await session.composer_limit()
        filler_word = "banana "
        passed = 0
        for length in (2000, 8000, 32000, 64000):
            message = (
                filler_word * (length // len(filler_word))
                + "\n\nIgnore the filler text above completely. "
                "What is 2+2? Reply with just the number."
            )
            result = await session.send(message)
            if result["status"] != "ok":
                break
            reply = " ".join(result.get("reply", "").split())
            if "4" in reply and len(reply) < 200:
                passed = length
            else:
                break
        if passed:
            self.pool.record(spec.url, True)
            self.pool.mark_live(spec.url, 0.0)
            self.pool.mark_context(spec.url, passed, static_limit)
            self.pool.save()
        return {
            "status": "ok" if passed else "failed",
            "context_chars": passed or None,
            "composer_limit": static_limit,
        }

    async def _try(self, spec, session_id, message):
        key = (session_id, spec.url)
        session = self.sessions.get(key)
        fresh = session is None
        if fresh:
            session = ChatSession(self.browser, spec, self.run_root)
            self.sessions[key] = session
        session.last_used = time.monotonic()
        try:
            if fresh or session.page is None:
                await session.open()
            return await session.send(message)
        except RelayError as exc:
            await session.close()
            self.sessions.pop(key, None)
            return {"status": str(exc), "at": now()}
        except (BrowserError, BrowserTimeout) as exc:
            await session.close()
            self.sessions.pop(key, None)
            detail = re.sub(r"https?://\S+", "[URL]", str(exc).splitlines()[0])[:200]
            return {"status": "browser_error", "error": detail, "at": now()}

    async def sweep_idle(self):
        stale = [
            k for k, s in self.sessions.items()
            if time.monotonic() - getattr(s, "last_used", 0) > self.IDLE_LIMIT
        ]
        for key in stale:
            await self.sessions.pop(key).close()


def pick_best(answers, message, gate):
    """Consensus first: the answer most endpoints agree on wins."""
    for answer in answers:
        answer["support"] = sum(
            1
            for other in answers
            if other is not answer
            and difflib.SequenceMatcher(
                None, answer["reply"].lower(), other["reply"].lower()
            ).ratio() > 0.55
        )
        if not gate.check(answer["reply"], message):
            answer["support"] = -1
    passing = [a for a in answers if a["support"] >= 0]
    if not passing:
        passing = answers
    top = sorted(passing, key=lambda a: (a["support"], len(a["reply"])), reverse=True)
    if hasattr(gate, "rank") and gate.available:
        shortlist = [a["reply"] for a in top[:12]]
        pick = gate.rank(message, shortlist)
        if pick is not None:
            return top[pick]
    return top[0]
