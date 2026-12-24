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
from .api_backends import call_api_endpoint
from .hf_pool import canonicalize_url
from .classifier import (
    PROBE_PROMPT,
    clean_reply,
    get_gate,
    is_echo,
    verify_probe_reply,
)

SEND_COOLDOWN = 3.0
OPEN_TIMEOUT = 20000.0
REPLY_TIMEOUT = 65.0
PROBE_TIMEOUT = 35.0
ATTEMPT_CAP = 12
TOTAL_BUDGET = 240.0
COOLDOWN = 1800.0
FANOUT_CONCURRENCY = 6

COMPOSER = (
    "textarea, [role=textbox], [contenteditable=true]"
)
ASSISTANT_ANSWERS = (
    '[data-testid="bot"], [data-message-author-role="assistant"], '
    'model-response, message-content, .message.bot, .assistant-message, '
    '[class*="assistant-message"], [class*="bot-message"]'
)
ANSWERS = (
    ".prose, .markdown, main p, main [role=article], main .markdown, "
    "article p, article, [class*=response], [class*=assistant]"
)
EXCLUDE_ANCESTORS = (
    "button,nav,aside,header,footer,textarea,[contenteditable=true],"
    "[role=textbox],[role=menu],[role=dialog],[role=alert],[aria-hidden=true],[inert],"
    '[data-testid="user"],[data-message-author-role="user"],.message.user,'
    '.user-message,[class*="user-msg"],[class*="human-message"]'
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


def health_key(url: str, *, kind: str = "browser", model: str = "") -> str:
    """Stable per-endpoint key so multi-app domains do not collide."""
    canon = canonicalize_url(url) or url
    parts = urlsplit(canon)
    host = parts.netloc.lower()
    if kind == "api":
        return f"api:{host}:{model}"
    path = (parts.path or "/").rstrip("/")
    if path and host in {
        "huggingface.co",
        "github.io",
        "vercel.app",
        "streamlit.app",
        "onrender.com",
        "netlify.app",
    }:
        return f"{host}{path}"
    return host


def spec_key(spec: "SiteSpec") -> str:
    return health_key(spec.url, kind=spec.kind, model=spec.model)


def diverse_select(specs: list["SiteSpec"], count: int) -> list["SiteSpec"]:
    """Round-robin across distinct provider hosts so fanout never slams one host."""
    if count <= 1 or len(specs) <= 1:
        return specs[:count]
    buckets: dict[str, list[SiteSpec]] = {}
    order: list[str] = []
    for s in specs:
        host = urlsplit(s.url).netloc.lower()
        if host not in buckets:
            buckets[host] = []
            order.append(host)
        buckets[host].append(s)
    picked: list[SiteSpec] = []
    while len(picked) < count and order:
        next_order = []
        for host in order:
            if len(picked) >= count:
                break
            picked.append(buckets[host].pop(0))
            if buckets[host]:
                next_order.append(host)
        order = next_order
    return picked


@dataclass
class SiteSpec:
    name: str
    url: str
    quality: int = 50
    kind: str = "browser"  # "browser" | "api"
    model: str = ""
    api_key: str = ""
    api_key_env: str = ""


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
        self._lock = asyncio.Lock()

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
        js = f"""nodes => nodes.filter(n=>n.getClientRects().length &&
            n.checkVisibility({{opacityProperty:true,visibilityProperty:true}}) &&
            !n.closest({json.dumps(EXCLUDE_ANCESTORS)}))
            .map(n=>n.innerText.trim()).filter(Boolean)"""
        dedicated = await self.page.locator(ASSISTANT_ANSWERS).evaluate_all(js)
        if dedicated:
            return dedicated
        return await self.page.locator(ANSWERS).evaluate_all(js)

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

    async def _fallback_submit(self, box, message):
        """If Enter did not clear the composer, click a visible Submit/Send button."""
        await asyncio.sleep(0.45)
        try:
            current = await box.evaluate("n => (n.value ?? n.innerText ?? '').trim()")
        except BrowserError:
            return
        if not current or current.lower() != message.strip().lower():
            return
        btn = self.page.get_by_role(
            "button",
            name=re.compile(r"^(submit|send|ask|go|run|chat|arrow)", re.IGNORECASE),
        ).locator("visible=true").first
        try:
            if await btn.count() == 1 and await btn.is_enabled():
                await btn.click()
        except BrowserError:
            pass

    async def send(
        self, message: str, *, timeout: float = REPLY_TIMEOUT, screenshots: bool = True
    ) -> dict:
        async with self._lock:
            waited = time.monotonic() - self.last_send
            if waited < SEND_COOLDOWN:
                await asyncio.sleep(SEND_COOLDOWN - waited)
            self.last_send = time.monotonic()
            self.turn += 1
            folder = None
            if screenshots:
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
                if folder:
                    await self.page.screenshot(path=folder / "question.png")
                await send_once(self.page, box, meta)
                if meta.get("action") == "Enter":
                    await self._fallback_submit(box, message)
                reply = await self.wait_for_reply(message, prior, timeout=timeout)
                if folder:
                    await self.page.screenshot(path=folder / "turn.png")
                return {"reply": reply, "status": "ok", "at": now()}
            except (BrowserError, BrowserTimeout) as exc:
                detail = re.sub(r"https?://\S+", "[URL]", str(exc).splitlines()[0])[:200]
                return {"status": "browser_error", "error": detail, "at": now()}

    async def wait_for_reply(self, message, prior, *, timeout: float = REPLY_TIMEOUT):
        started = time.monotonic()
        stable_since = None
        previous = None
        while time.monotonic() - started < timeout:
            await asyncio.sleep(0.4)
            text = await self.page.text_content("body", timeout=5000) or ""
            if AGE in text:
                raise RelayError("age_check")
            if VERIFY.search(text) or VERIFY.search(await self.page.title()):
                raise RelayError("verification")
            notice = await blocking_notice(self.page)
            if notice:
                raise RelayError(notice)
            raw_blocks = await self.blocks()
            candidates = []
            for s in raw_blocks:
                if s in prior:
                    continue
                cleaned = clean_reply(s, message)
                if not cleaned or is_echo(cleaned, message):
                    continue
                candidates.append(cleaned)
            good = [s for s in candidates if not SERVICE_ERROR.search(s)]
            if candidates and not good:
                raise RelayError("service_error")
            candidate = good[-1] if good else None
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
                await asyncio.wait_for(self.ctx.close(), timeout=5.0)
            except Exception:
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
            seen_keys = set()
            for s in data.get("specs", []):
                kind = s.get("kind", "browser")
                model = s.get("model", "")
                url = s["url"].strip() if kind == "api" else canonicalize_url(s["url"])
                if not url:
                    continue
                key = (kind, url, model)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                self.specs.append(
                    SiteSpec(
                        s["name"],
                        url,
                        s.get("quality", 50),
                        kind=kind,
                        model=model,
                        api_key=s.get("api_key", ""),
                        api_key_env=s.get("api_key_env", ""),
                    )
                )
            self.health = data.get("health", {})
        # Drop legacy monotonic cooldowns (< 1e9) and clamp future ones to epoch time.
        now_epoch = time.time()
        for state in self.health.values():
            cd = state.get("cooldown_until", 0)
            if cd and (cd < 1_000_000_000 or cd > now_epoch + COOLDOWN):
                state.pop("cooldown_until", None)
        # Drop legacy shared huggingface.co poison entry if present
        self.health.pop("huggingface.co", None)
        known_urls = {s.url for s in self.specs if s.kind == "browser"}
        for i, (name, url) in enumerate(CURATED):
            canon = canonicalize_url(url) or url
            if canon not in known_urls:
                known_urls.add(canon)
                self.specs.append(SiteSpec(name, canon, quality=max(40, 100 - i)))

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = []
        for s in self.specs:
            d = dict(s.__dict__)
            # Never persist secret env keys into pool.json
            if d.get("api_key_env"):
                d["api_key"] = ""
            serialized.append(d)
        self.path.write_text(
            json.dumps(
                {
                    "specs": serialized,
                    "health": self.health,
                },
                indent=1,
            )
            + "\n"
        )

    def add(self, name: str, url: str, quality: int = 20):
        canon = canonicalize_url(url)
        if not canon or any(s.kind == "browser" and s.url == canon for s in self.specs):
            return False
        self.specs.append(SiteSpec(name, canon, quality))
        return True

    def add_api(
        self,
        name: str,
        url: str,
        model: str,
        *,
        api_key: str = "",
        api_key_env: str = "",
        quality: int = 135,
    ):
        url = (url or "").strip()
        model = (model or "").strip()
        if not url.startswith(("http://", "https://")) or not model:
            return False
        for existing in self.specs:
            if existing.kind == "api" and existing.url == url and existing.model == model:
                if api_key and not existing.api_key:
                    existing.api_key = api_key
                if api_key_env and not existing.api_key_env:
                    existing.api_key_env = api_key_env
                return False
        self.specs.append(
            SiteSpec(
                name=name,
                url=url,
                quality=quality,
                kind="api",
                model=model,
                api_key=api_key,
                api_key_env=api_key_env,
            )
        )
        return True

    def ordered(self, *, prefer_api: bool = False):
        now_epoch = time.time()
        scored = []
        for spec in self.specs:
            host = spec_key(spec)
            state = self.health.get(host, {})
            if state.get("cooldown_until", 0) > now_epoch:
                continue
            fails = state.get("fail_count", 0)
            verified = bool(state.get("verified_live"))
            latency = state.get("latency") or 30.0
            successes = state.get("success_count", 0)
            api_bias = 0 if (not prefer_api or spec.kind == "api") else 1
            if verified and fails == 0:
                key = (api_bias, 0, latency, -successes, -spec.quality)
            elif verified and fails == 1:
                key = (api_bias, 1, latency, -successes, -spec.quality)
            elif fails == 0 and spec.quality >= 50:
                key = (api_bias, 2, -spec.quality, 0, 0)
            elif fails == 0:
                key = (api_bias, 3, -spec.quality, 0, 0)
            else:
                key = (api_bias, 4, fails, -spec.quality, 0)
            scored.append((key, spec))
        return [s for _, s in sorted(scored, key=lambda p: p[0])]

    def verified_live(self):
        now_epoch = time.time()
        return [
            s for s in self.ordered()
            if self.health.get(spec_key(s), {}).get("verified_live")
            and self.health.get(spec_key(s), {}).get("cooldown_until", 0) <= now_epoch
        ]

    def record(self, url: str, ok: bool, *, key: str | None = None, short_cooldown: bool = False):
        host = key or health_key(url)
        state = self.health.setdefault(host, {"fail_count": 0})
        if ok:
            state["fail_count"] = 0
            state["success_count"] = state.get("success_count", 0) + 1
            state.pop("cooldown_until", None)
        else:
            if short_cooldown:
                # Rate-limit (429/402): cool briefly without destroying verified_live
                state["cooldown_until"] = time.time() + 60.0
            else:
                state["fail_count"] = state.get("fail_count", 0) + 1
                if state["fail_count"] >= 2:
                    state["cooldown_until"] = time.time() + COOLDOWN

    def mark_live(
        self,
        url: str,
        latency: float,
        *,
        key: str | None = None,
        verified: bool = False,
        sample: str = "",
    ):
        host = key or health_key(url)
        state = self.health.setdefault(host, {"fail_count": 0})
        state["last_live_at"] = now()
        state["last_status"] = "ok"
        if verified:
            state["verified_live"] = True
        if latency:
            state["latency"] = latency
        if sample:
            state["probe_sample"] = sample[:140]

    def mark_dead(self, url: str, status: str, *, key: str | None = None):
        host = key or health_key(url)
        state = self.health.setdefault(host, {"fail_count": 0})
        state["last_status"] = status
        if state.get("fail_count", 0) >= 3:
            state["verified_live"] = False

    def mark_context(self, url: str, context_chars: int, composer_limit=None, *, key: str | None = None):
        host = key or health_key(url)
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

    async def chat_auto(
        self,
        session_id: str,
        message: str,
        *,
        messages: list[dict] | None = None,
        tools: list | None = None,
        tool_choice=None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """Route across the pool until a site returns a real LLM reply."""
        attempts = []
        started = time.monotonic()
        for spec in diverse_select(self.pool.ordered(prefer_api=bool(tools)), ATTEMPT_CAP):
            if time.monotonic() - started > TOTAL_BUDGET:
                break
            attempt_started = time.monotonic()
            result = await self._try(
                spec,
                session_id,
                message,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency = round(time.monotonic() - attempt_started, 1)
            reply = clean_reply(result.get("reply", ""), message)
            has_tools = bool(result.get("tool_calls"))
            passed = result["status"] == "ok" and (
                has_tools or await self.gate.acheck(reply, message)
            )
            status = "ok" if passed else (
                "gate_rejected" if result["status"] == "ok" else result["status"]
            )
            attempts.append(
                {"site": spec.name, "url": spec.url, "status": status,
                 "seconds": latency}
            )
            sk = spec_key(spec)
            if passed:
                self.pool.record(spec.url, True, key=sk)
                self.pool.mark_live(spec.url, latency, key=sk, verified=True)
                self.pool.save()
                return {
                    "status": "ok",
                    "reply": reply,
                    "tool_calls": result.get("tool_calls"),
                    "site": spec.name,
                    "attempts": attempts,
                    "at": now(),
                }
            self.pool.record(
                spec.url,
                False,
                key=sk,
                short_cooldown=status.startswith("rate_limit_"),
            )
            self.pool.mark_dead(spec.url, status, key=sk)
        self.pool.save()
        return {"status": "all_failed", "attempts": attempts, "at": now()}

    async def chat_fanout(
        self,
        session_id: str,
        message: str,
        size: int = 10,
        *,
        messages: list[dict] | None = None,
        tools: list | None = None,
        tool_choice=None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        """Ask N endpoints in parallel and let the local classifier pick the best."""
        candidates = diverse_select(
            self.pool.ordered(prefer_api=bool(tools)), max(size, 1)
        )
        started = time.monotonic()
        sem = asyncio.Semaphore(FANOUT_CONCURRENCY)
        valid_tool_names = {
            t.get("function", {}).get("name", "")
            for t in (tools or [])
            if isinstance(t, dict)
        }

        async def run_one(spec):
            async with sem:
                t0 = time.monotonic()
                res = await self._try(
                    spec,
                    f"{session_id}-f",
                    message,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return res, round(time.monotonic() - t0, 1)

        results = await asyncio.gather(
            *(run_one(spec) for spec in candidates),
            return_exceptions=True,
        )
        attempts, answers = [], []
        for spec, result in zip(candidates, results):
            if isinstance(result, Exception):
                status, reply, tool_calls, latency = (
                    f"crash_{type(result).__name__}",
                    "",
                    None,
                    0.0,
                )
            else:
                res, latency = result
                status = res["status"]
                reply = clean_reply(res.get("reply", ""), message)
                tool_calls = _validate_tool_calls(res.get("tool_calls"), valid_tool_names)
            sk = spec_key(spec)
            if status == "ok" and tool_calls:
                answers.append(
                    {
                        "site": spec.name,
                        "reply": reply,
                        "tool_calls": tool_calls,
                        "judge_text": _format_tool_calls_for_judge(reply, tool_calls),
                    }
                )
                self.pool.record(spec.url, True, key=sk)
                self.pool.mark_live(spec.url, latency, key=sk, verified=True)
            elif status == "ok" and await self.gate.acheck(reply, message):
                answers.append(
                    {
                        "site": spec.name,
                        "reply": reply,
                        "tool_calls": None,
                        "judge_text": reply,
                    }
                )
                self.pool.record(spec.url, True, key=sk)
                self.pool.mark_live(spec.url, latency, key=sk, verified=True)
            else:
                eff_status = "gate_rejected" if status == "ok" else status
                attempts.append({"site": spec.name, "status": eff_status})
                self.pool.record(
                    spec.url,
                    False,
                    key=sk,
                    short_cooldown=eff_status.startswith("rate_limit_"),
                )
                self.pool.mark_dead(spec.url, eff_status, key=sk)
        self.pool.save()
        if not answers:
            return {"status": "all_failed", "attempts": attempts, "at": now()}
        best = await pick_best_async(answers, message, self.gate)
        return {
            "status": "ok",
            "reply": best["reply"],
            "tool_calls": best.get("tool_calls"),
            "site": best["site"],
            "attempts": attempts,
            "asked": len(candidates),
            "answers": len(answers),
            "at": now(),
        }

    async def probe(self, spec):
        """Ground-truth freshness probe: must answer Paris + 42 cleanly."""
        sk = spec_key(spec)
        if spec.kind == "api":
            res = await call_api_endpoint(
                spec.url,
                spec.model,
                [{"role": "user", "content": PROBE_PROMPT}],
                api_key=spec.api_key,
                api_key_env=spec.api_key_env,
                max_tokens=100,
                timeout=22.0,
            )
            reply = clean_reply(res.get("reply", ""), PROBE_PROMPT)
            ok = (
                res.get("status") == "ok"
                and verify_probe_reply(reply)
                and await self.gate.acheck(reply, PROBE_PROMPT)
            )
            if ok:
                self.pool.record(spec.url, True, key=sk)
                self.pool.mark_live(
                    spec.url, res.get("latency", 1.0), key=sk, verified=True, sample=reply
                )
            else:
                status = "probe_mismatch" if res.get("status") == "ok" else res.get("status", "api_error")
                self.pool.record(
                    spec.url,
                    False,
                    key=sk,
                    short_cooldown=status.startswith("rate_limit_"),
                )
                self.pool.mark_dead(spec.url, status, key=sk)
            return ok

        session = ChatSession(self.browser, spec, self.run_root)
        t0 = time.monotonic()

        async def _run():
            await session.open()
            static_limit = await session.composer_limit()
            result = await session.send(
                PROBE_PROMPT, timeout=PROBE_TIMEOUT, screenshots=False
            )
            return static_limit, result

        try:
            static_limit, result = await asyncio.wait_for(_run(), timeout=55.0)
        except RelayError as exc:
            self.pool.record(spec.url, False, key=sk)
            self.pool.mark_dead(spec.url, str(exc), key=sk)
            return False
        except asyncio.TimeoutError:
            self.pool.record(spec.url, False, key=sk)
            self.pool.mark_dead(spec.url, "probe_timeout", key=sk)
            return False
        except (BrowserError, BrowserTimeout):
            self.pool.record(spec.url, False, key=sk)
            self.pool.mark_dead(spec.url, "browser_error", key=sk)
            return False
        finally:
            await session.close()
        latency = round(time.monotonic() - t0, 1)
        reply = clean_reply(result.get("reply", ""), PROBE_PROMPT)
        ok = (
            result["status"] == "ok"
            and verify_probe_reply(reply)
            and await self.gate.acheck(reply, PROBE_PROMPT)
        )
        if ok:
            self.pool.record(spec.url, True, key=sk)
            self.pool.mark_live(spec.url, latency, key=sk, verified=True, sample=reply)
            if static_limit:
                self.pool.mark_context(spec.url, 0, static_limit, key=sk)
        else:
            status = "probe_mismatch" if result["status"] == "ok" else result["status"]
            self.pool.record(spec.url, False, key=sk)
            self.pool.mark_dead(spec.url, status, key=sk)
        return ok

    async def sweep(self, count: int = 200, concurrency: int = 8, progress=None):
        """Bulk pre-verify seeds: HTTP check first, browser probe for passers."""
        candidates = []
        seen = set()
        ranked_specs = sorted(self.pool.specs, key=lambda s: -s.quality)
        for spec in ranked_specs:
            hk = spec_key(spec)
            if hk in seen:
                continue
            state = self.pool.health.get(hk, {})
            if state.get("verified_live") or state.get("fail_count", 0) >= 2:
                continue
            seen.add(hk)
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
                if spec.kind != "api" and not await http_alive(spec.url):
                    sk = spec_key(spec)
                    self.pool.record(spec.url, False, key=sk)
                    self.pool.mark_dead(spec.url, "http_dead", key=sk)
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
            if done % 20 == 0:
                self.pool.save()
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

    async def _try(
        self,
        spec,
        session_id,
        message,
        *,
        messages: list[dict] | None = None,
        tools: list | None = None,
        tool_choice=None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        if spec.kind == "api":
            return await call_api_endpoint(
                spec.url,
                spec.model,
                messages or [{"role": "user", "content": message}],
                api_key=spec.api_key,
                api_key_env=spec.api_key_env,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=40.0,
            )
        key = (session_id, spec.url)
        session = self.sessions.get(key)
        fresh = session is None
        if fresh:
            session = ChatSession(self.browser, spec, self.run_root)
            self.sessions[key] = session
        session.last_used = time.monotonic()
        try:
            async def _run():
                if fresh or session.page is None:
                    await session.open()
                return await session.send(message)

            return await asyncio.wait_for(_run(), timeout=85.0)
        except RelayError as exc:
            await session.close()
            self.sessions.pop(key, None)
            return {"status": str(exc), "at": now()}
        except asyncio.TimeoutError:
            await session.close()
            self.sessions.pop(key, None)
            return {"status": "hard_timeout", "at": now()}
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


def _validate_tool_calls(tool_calls, valid_names: set[str]):
    """Keep only well-formed OpenAI tool calls with valid JSON arguments."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return None
    cleaned = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = (fn.get("name") or "").strip()
        if not name or (valid_names and name not in valid_names):
            continue
        args = fn.get("arguments", "{}")
        if isinstance(args, str):
            try:
                json.loads(args)
            except json.JSONDecodeError:
                continue
        cleaned.append(tc)
    return cleaned or None


def _format_tool_calls_for_judge(reply: str, tool_calls: list[dict]) -> str:
    parts = []
    for tc in tool_calls[:4]:
        fn = tc.get("function") or {}
        parts.append(f"[TOOL] {fn.get('name')}({str(fn.get('arguments', ''))[:260]})")
    prefix = f"{reply[:120]} " if reply else ""
    return (prefix + " ; ".join(parts)).strip()


async def pick_best_async(answers, message, gate):
    """Async consensus + local LLM ranking across up to 12 text/tool answers."""
    for answer in answers:
        jtext = answer.get("judge_text") or answer.get("reply") or ""
        answer["support"] = sum(
            1
            for other in answers
            if other is not answer
            and difflib.SequenceMatcher(
                None,
                jtext.lower()[:400],
                (other.get("judge_text") or other.get("reply") or "").lower()[:400],
            ).ratio() > 0.55
        )
    top = sorted(
        answers,
        key=lambda a: (
            a["support"],
            1 if a.get("tool_calls") else 0,
            len(a.get("judge_text") or a.get("reply") or ""),
        ),
        reverse=True,
    )
    if hasattr(gate, "arank") and gate.available and len(top) >= 2:
        shortlist = [a.get("judge_text") or a.get("reply") or "" for a in top[:12]]
        pick = await gate.arank(message, shortlist)
        if pick is not None:
            return top[pick]
    return top[0]
