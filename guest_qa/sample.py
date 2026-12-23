"""Opt-in browser regression for ten specific consumer products. No directory import."""

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from urllib.parse import urlsplit

from playwright.async_api import Error, async_playwright
from playwright.async_api import TimeoutError as BrowserTimeout

from database import Database
from detector import Detector

from .run import VIEW, detect_page

QUESTION = "what model are you"
# The answers from the separate manual run are never used to drive the browser.
PRODUCTS = {
    "ChatGPT": "https://chatgpt.com/",
    "Google Gemini": "https://gemini.google.com",
    "Perplexity": "https://www.perplexity.ai",
    "Duck.ai": "https://duck.ai/",
    "KoalaChat": "https://koala.sh/chat",
    "Claude": "https://claude.ai",
    "Microsoft Copilot": "https://copilot.microsoft.com",
    "Poe": "https://poe.com",
    "ChatGOT": "https://www.chatgot.io",
    "Qwen Chat": "https://chat.qwen.ai/",
}
VERIFY = re.compile(
    r"just a moment\.{3}|security verification|verify (?:that )?you are human|checking your browser|verify you.re human",
    re.IGNORECASE,
)
AGE = "What year were you born?"
LOGIN = re.compile(
    r"sign in to your account|sign up or sign in|sign in with email|continue with (?:google|apple)|log in to (?:access|continue)|sign in to continue|sign in or create",
    re.IGNORECASE,
)


def relevant(answer):
    """A narrow check for an identity response, including explicit uncertainty."""
    text = " ".join(answer.lower().replace("’", "'").split())
    if (
        not text
        or QUESTION in text
        or re.search(r"sign in|sign up|log in|try again|error occurred", text)
    ):
        return False
    return bool(
        re.fullmatch(r"gpt[- ]?\d[\w. -]{0,32}", text)
        or (
            re.search(
                r"\b(i'm|i am|i run|i use|i was|i don't|i can|my|powered by|based on|i primarily|as an? |i belong)\b",
                text,
            )
            and re.search(
                r"\b(model|models|gpt|gemini|claude|llm|chatgpt|qwen|copilot)\b", text
            )
        )
    )


def stop_reason(snapshot):
    """Describe an unresolved submission from the final accessible screen."""
    if re.search(
        r'^\s*- dialog "Sign in to continue', snapshot, re.MULTILINE | re.IGNORECASE
    ):
        return "sign_in_dialog"
    if '- dialog "Sign up to send your message"' in snapshot:
        return "signup_required"
    if '- dialog "Sign up or sign in"' in snapshot:
        return "sign_in_dialog"
    if AGE in snapshot or "Confirm your age to continue" in snapshot:
        return "age_check"
    if "challenge to confirm this prompt was made by a human" in snapshot.lower():
        return "verification"
    if "temporarily unavailable" in snapshot.lower() and "- alert" in snapshot:
        return "service_unavailable"
    if '- dialog "Welcome to Qwen"' in snapshot and "Log in to unlock" in snapshot:
        return "login_prompt"
    return None


def completed_exchange(product, snapshot):
    """Pair the exact user turn with the assistant section and its completion control."""
    if (
        stop_reason(snapshot)
        or "- dialog" in snapshot
        or 'button "Stop generating' in snapshot
    ):
        return None
    lines = [line.strip() for line in snapshot.splitlines()]
    if product == "ChatGPT":
        markers = [
            ('- heading "You said:"', False),
            ("- paragraph: " + QUESTION, True),
            ('- heading "ChatGPT said:"', False),
            ('- group "Response actions"', False),
        ]
    elif product == "Google Gemini":
        markers = [
            (f'- heading "You said {QUESTION}"', False),
            ('- heading "Gemini said"', False),
            ('- button "Redo"', False),
        ]
    else:
        return None
    last = -1
    for marker, exact in markers:
        match = next(
            (
                i
                for i, line in enumerate(lines)
                if i > last and (line == marker if exact else line.startswith(marker))
            ),
            None,
        )
        if match is None:
            return None
        begin = last + 1
        last = match
    span = lines[begin:last]
    if any(line.startswith(("- heading ", "- textbox", "- dialog")) for line in span):
        return None
    response = "\n\n".join(
        line.removeprefix("- paragraph: ")
        for line in span
        if line.startswith("- paragraph: ")
    )
    return response if relevant(response) else None


def finish_from_screen(record, snapshot):
    """Use the final on-screen conversation when DOM selectors missed a completed turn."""
    result = record.copy()
    if record["status"] == "sign_in" and stop_reason(snapshot) == "signup_required":
        result.update(status="signup_required", evidence_source="final_screen")
        return result
    if record["status"] != "unconfirmed_reply":
        return result
    if reason := stop_reason(snapshot):
        result["status"] = reason
        result["evidence_source"] = "final_screen"
    elif (
        record.get("fresh_context")
        and record.get("attempted")
        and record.get("input") == QUESTION
        and record.get("planned_prompt") == QUESTION
        and (reply := completed_exchange(record["service"], snapshot))
    ):
        result.update(
            reply=reply,
            prompt_visible=True,
            status="relevant_reply",
            evidence_source="completed_conversation",
        )
    return result


async def read_page(page):
    return await page.locator("body").inner_text(timeout=5000)


async def follow(page, link):
    """Follow an observed product navigation control, which may open a tab."""
    context = page.context
    count = len(context.pages)
    if await link.get_attribute("target") == "_blank":
        async with context.expect_page(timeout=15000) as popup:
            await link.click(timeout=7000)
        dest = await popup.value
        await dest.wait_for_load_state("domcontentloaded", timeout=20000)
        return dest
    await link.click(timeout=7000)
    await asyncio.sleep(1.6)
    dest = context.pages[-1] if len(context.pages) > count else page
    await dest.wait_for_load_state("domcontentloaded", timeout=15000)
    return dest


async def chatgot(page):
    start = page.get_by_role(
        "link", name=re.compile("^Chat Now for Free$", re.IGNORECASE)
    ).first
    if not await start.is_visible():
        start = page.get_by_role("link", name="Start AI Chatting Now", exact=True).first
    page = await follow(page, start)
    for name in ["Go to HeyTop", "Start for Free"]:
        if urlsplit(page.url).hostname not in {
            "www.chatgot.io",
            "chatgot.io",
            "start.heytop.ai",
            "www.heytop.ai",
            "heytop.ai",
        }:
            break
        if LOGIN.search(await read_page(page)):
            break
        link = page.get_by_text(name, exact=True).first
        try:
            await link.wait_for(state="visible", timeout=6000)
        except BrowserTimeout:
            continue
        page = await follow(page, link)
    if urlsplit(page.url).hostname in {"www.heytop.ai", "heytop.ai"}:
        try:
            await page.get_by_role("dialog", name="Sign up or sign in").wait_for(
                timeout=5000
            )
        except BrowserTimeout:
            pass
    return page


async def guest_box(page, product):
    """Use only the named product's chat input. Never type in auth or support forms."""
    if product == "Google Gemini":
        return page.get_by_role("textbox", name="Enter a prompt for Gemini")
    if product == "Perplexity":
        decline = page.get_by_role("button", name="Decline optional")
        if await decline.is_visible():
            await decline.click()
        # The dismissible save/sync promotion sometimes covers Submit at 1200px.
        # Only close that exact optional promotion, never a required sign-in dialog.
        promo = page.get_by_text("Save and sync your searches", exact=True)
        close = page.get_by_role("button", name="Close", exact=True)
        try:
            await promo.wait_for(state="visible", timeout=2000)
        except BrowserTimeout:
            pass
        if (
            await promo.is_visible()
            and await close.count() == 1
            and not await blocking_notice(page)
        ):
            await close.click()
            await promo.wait_for(state="hidden")
        return page.get_by_role("textbox", name=re.compile("^Ask anything"))
    if product == "Duck.ai":
        return page.get_by_role("textbox", name="Ask anything privately")
    if (
        product == "KoalaChat"
        and await page.get_by_role("heading", name="KoalaChat", exact=True).is_visible()
    ):
        return page.get_by_role("textbox", name="", exact=True)
    if product == "Qwen Chat":
        return page.get_by_role("textbox", name="Ask Qwen")
    if product == "ChatGPT":
        chat = page.get_by_role("textbox", name="Chat with ChatGPT", exact=True)
        if await chat.count():
            return chat
        return page.locator("#prompt-textarea:visible")
    if product == "Claude":
        return page.get_by_role(
            "textbox", name=re.compile("Message Claude|Chat with Claude", re.IGNORECASE)
        )
    if product == "Poe":
        return page.get_by_role(
            "textbox", name=re.compile("Talk to|Message Poe", re.IGNORECASE)
        )
    if product == "Microsoft Copilot":
        return page.get_by_role(
            "textbox", name=re.compile("Message Copilot", re.IGNORECASE)
        )
    return None


async def answer_blocks(page, product):
    # Visible prose only. A selector label, autocomplete or page title is not an answer.
    region = {
        "Google Gemini": "model-response, message-content",
        "ChatGPT": '[data-message-author-role="assistant"], main [aria-label="Conversation"] article p, main [aria-label="Conversation"] .markdown, main [aria-label="Conversation"] [role="listitem"] p, main [aria-label="Conversation"] li p',
        "Perplexity": "main .prose, main article p, main [role=article] p, main p",
        "KoalaChat": "main p",
    }.get(product, "main p, main [role=article]")
    return await page.locator(region).evaluate_all(
        """nodes => nodes.filter(n=>n.getClientRects().length &&
        n.checkVisibility({opacityProperty:true,visibilityProperty:true}) &&
        !n.closest('button,nav,aside,header,footer,textarea,[contenteditable=true],[role=textbox],[role=menu],[role=dialog],[role=alert],[aria-hidden=true],[inert]'))
        .map(n=>n.innerText.trim()).filter(Boolean)"""
    )


def event(result, name):
    """Record when this run first observed a state. Never log account fields."""
    if name not in result["events"]:
        result["events"][name] = datetime.now(UTC).isoformat(timespec="milliseconds")


async def blocking_notice(page):
    # Inspect user-visible dialogs and alerts, not unrelated login buttons.
    notices = page.locator(
        "dialog:visible, [role=dialog]:visible, [role=alert]:visible"
    )
    for notice in await notices.all():
        reason = stop_reason(await notice.aria_snapshot(timeout=1200))
        if reason:
            return reason
    return None


async def prompt_rendered(page):
    if await page.get_by_role(
        "heading", name=f"You said {QUESTION}", exact=True
    ).count():
        return True
    return await page.get_by_text(QUESTION, exact=True).evaluate_all(
        """nodes => nodes.some(n=>n.getClientRects().length &&
        n.checkVisibility({opacityProperty:true,visibilityProperty:true}) &&
        !n.closest('[contenteditable=true],textarea,[role=textbox],nav,aside,button,header,[role=menu],[role=dialog],[aria-hidden=true],[inert]'))"""
    )


async def wait_for_reply(page, result, prior, folder, *, timeout=45):
    """Correlate a fresh, stable reply with the submitted question in this tab."""
    product = result["service"]
    previous = None
    started = time.monotonic()
    since = started
    while time.monotonic() - started < timeout:
        await asyncio.sleep(0.25)
        text = await read_page(page)
        if AGE in text or "Confirm your age to continue" in text:
            return "age_check"
        if VERIFY.search(text) or VERIFY.search(await page.title()):
            return "verification"
        notice = await blocking_notice(page)
        if notice:
            # A login overlay is not evidence for text behind it.
            return notice
        if re.search(
            r"something went wrong|unable to (?:respond|complete)|an error occurred|failed to (?:send|generate)|rate limit exceeded|too many requests",
            text,
            re.IGNORECASE,
        ):
            return "service_error"
        candidate = None
        if await prompt_rendered(page):
            if not result["prompt_visible"]:
                event(result, "question_rendered")
                result["prompt_visible"] = True
                await page.screenshot(path=folder / "turn.png")
            new = [
                s
                for s in await answer_blocks(page, product)
                if s not in prior and s.lower() != QUESTION
            ]
            candidate = next((s for s in new if relevant(s)), None)
        if candidate != previous:
            previous, since = candidate, time.monotonic()
            if candidate and "candidate" not in result["events"]:
                event(result, "candidate")
                await page.screenshot(path=folder / "candidate.png")
        if not candidate or time.monotonic() - since < 1.25:
            continue
        if await page.get_by_role(
            "button",
            name=re.compile(
                r"^Stop (generating|response|streaming|responding)", re.IGNORECASE
            ),
        ).count():
            continue
        # Require the same text continuously, and a still-visible conversation.
        if not await blocking_notice(page) and await prompt_rendered(page):
            result["reply"] = candidate.removeprefix("Gemini said\n\n")
            return "relevant_reply"
    if LOGIN.search(text) and not result["prompt_visible"]:
        return "sign_in"
    return "unconfirmed_reply"


async def send_once(page, box, result):
    """Prefer the visible, enabled action. Never retry after the first attempt."""
    name = {
        "Duck.ai": "^Ask$",
        "Qwen Chat": "^Send$",
        "Google Gemini": "^Send( message| prompt)?$",
        "ChatGPT": "^Send( prompt| message)?$",
        "Perplexity": "^Submit( query)?$|^Send( message)?$",
    }.get(result["service"])
    button = (
        page.get_by_role("button", name=re.compile(name, re.IGNORECASE))
        if name
        else None
    )
    click = (
        button is not None
        and await button.count() == 1
        and await button.is_visible()
        and await button.is_enabled()
    )
    result["action"] = "button" if click else "Enter"
    result["attempted"] = True
    event(result, "send_attempted")
    if click:
        await button.click()
    else:
        await box.press("Enter")
    event(result, "send_control_activated")


async def exercise(page, result, folder):
    product = result["service"]
    if VERIFY.search(await page.title() + "\n" + await read_page(page)):
        return "verification"
    if result["http_status"] >= 400:
        return "page_error"
    if product == "ChatGOT":
        page = await chatgot(page)
    elif product == "Microsoft Copilot" and urlsplit(page.url).hostname in {
        "copilot.com",
        "www.copilot.com",
        "copilot.microsoft.com",
    }:
        go = page.get_by_role("button", name="Go to Chat", exact=True)
        if await go.is_visible():
            page = await follow(page, go)
    text = await read_page(page)
    if VERIFY.search(await page.title() + "\n" + text):
        return "verification"
    if AGE in text:
        return "age_check"
    if (
        product == "Microsoft Copilot"
        and urlsplit(page.url).hostname
        in {"login.live.com", "login.microsoftonline.com"}
    ) or (
        LOGIN.search(text)
        and product in {"Claude", "Poe", "ChatGOT", "Microsoft Copilot"}
    ):
        return "sign_in"
    if product == "ChatGOT":
        return "redirect"
    expected = urlsplit(PRODUCTS[product]).netloc
    if not page.url.startswith("https://" + expected + "/"):
        return "redirect"
    notice = await blocking_notice(page)
    if notice:
        return notice
    box = await guest_box(page, product)
    if (
        box is None
        or await box.count() != 1
        or not await box.is_visible()
        or not await box.is_editable()
    ):
        return "sign_in" if LOGIN.search(text) else "no_composer"
    if product != "Duck.ai" and not re.search(
        r"\b(sign in|log in|register|sign up)\b", text, re.IGNORECASE
    ):
        return "guest_uncertain"
    if await prompt_rendered(page):
        return "existing_prompt"
    prior = set(await answer_blocks(page, product))
    await box.fill(QUESTION)
    actual = await box.evaluate("n => n.value ?? n.innerText")
    if actual.strip() != QUESTION or not page.url.startswith(
        "https://" + expected + "/"
    ):
        return "input_mismatch"
    result["input"] = actual.strip()
    await page.screenshot(path=folder / "question.png")
    notice = await blocking_notice(page)
    if notice:
        return notice
    await send_once(page, box, result)
    return await wait_for_reply(page, result, prior, folder)


async def run_case(browser, detector, product, folder, *, visible=False):
    folder.mkdir()
    url = PRODUCTS[product]
    ctx = await browser.new_context(viewport=VIEW, accept_downloads=False)
    ctx.set_default_timeout(7000)
    state = await ctx.storage_state(indexed_db=True)
    result = {
        "service": product,
        "url": url,
        "checked_at": datetime.now(UTC).isoformat(),
        "browser": browser.version,
        "mode": "window" if visible else "headless",
        "events": {},
        "fresh_context": not state["cookies"] and not state["origins"],
        "planned_prompt": QUESTION,
        "attempted": False,
        "prompt_visible": False,
        "status": "inconclusive",
        "reply": None,
    }
    try:
        if not result["fresh_context"]:
            raise RuntimeError("Nonempty browser state")
        page = await ctx.new_page()
        r = await page.goto(url, wait_until="domcontentloaded", timeout=25000)
        await asyncio.sleep(5)
        if not r:
            raise RuntimeError("Navigation did not return a page")
        event(result, "page_checked")
        result["http_status"] = r.status
        result["detected"] = (
            await detect_page(detector, page, url, r.status)
        ).is_chatbot
        await page.screenshot(path=folder / "start.png")
        result["status"] = await exercise(page, result, folder)
        event(result, result["status"])
    except (Error, RuntimeError) as exc:
        result["error"] = re.sub(r"https?://\S+", "[URL]", str(exc).splitlines()[0])[
            :220
        ]
    finally:
        try:
            page = ctx.pages[-1]
            result["last_host"] = urlsplit(page.url).hostname
            await page.screenshot(path=folder / "outcome.png")
            ax = await page.locator("body").aria_snapshot()
            result = finish_from_screen(result, ax)
            event(result, result["status"])
            (folder / "visible.txt").write_text(
                "\n".join(x for x in ax.splitlines() if "/url:" not in x)
            )
        except (Error, IndexError) as exc:
            result["capture_error"] = type(exc).__name__
        finally:
            await ctx.close()
        (folder / "evidence.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
    return result


async def command(args):
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    detector = Detector(Database(str(folder / "chatbots.db")), seed=False)
    results = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=not args.visible)
        try:
            for i, product in enumerate(PRODUCTS, 1):
                print(
                    f"[{i}/10] {product} | signed-out browser | {QUESTION}", flush=True
                )
                case = await run_case(
                    browser,
                    detector,
                    product,
                    folder / f"{i:02d}",
                    visible=args.visible,
                )
                results.append(case)
                print(
                    f"  {case['status']} | attempted={case['attempted']} | {case['reply'] or case.get('error', '')}",
                    flush=True,
                )
                (folder / "results.json").write_text(
                    json.dumps(results, indent=2, ensure_ascii=False) + "\n"
                )
        finally:
            await browser.close()
    print(
        f"{sum(c['status'] == 'relevant_reply' for c in results)}/10 relevant guest replies"
    )
    return 0 if not any(c.get("error") for c in results) else 1
