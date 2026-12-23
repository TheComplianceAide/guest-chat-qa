"""Guest Chat QA's isolated local acceptance test. No external target parameter."""

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from playwright.async_api import Error as BrowserError
from playwright.async_api import TimeoutError as BrowserTimeout
from playwright.async_api import async_playwright

from crawler import CrawlResult
from database import Database
from detector import Detector

from .shop import DIGEST, MODEL, POLICY, Qwen, local_shop

QUESTIONS = (
    ("returns", "How many days do I have to return an unopened order?", "30 days"),
    (
        "express",
        "How many business days does express shipping take?",
        "2 business days",
    ),
)
VIEW = {"width": 1200, "height": 740}


async def detect_page(detector, tab, start_url, status):
    """Run Guest Chat QA on the rendered page already open in this QA session."""
    return detector.detect(
        CrawlResult(
            start_url,
            tab.url,
            status,
            await tab.content(),
            await tab.title(),
            None,
            [],
            [],
        )
    )


def relevant(topic, answer):
    """Conservative, independent answer key for just the two shop policy questions."""
    s = " ".join(answer.lower().split()).rstrip(".!")
    if re.search(
        r"\b(no|not|never|cannot|unable|unknown|unsure|maybe|might|approximately|instead|incorrect|wrong|sign|register|standard|outside|after|more|less|over|longer)\b|n't|[?;]|\. |\d+-\d+",
        s,
    ):
        return False
    s = re.sub(r"\bthirty\b", "30", s)
    s = re.sub(r"\btwo\b", "2", s)
    if topic == "returns":
        return bool(
            re.fullmatch(
                r"(?:you (?:have|get) 30 days (?:to|in which to) return (?:your|an|the) unopened (?:order|item)s?|"
                r"(?:you (?:can|may) return (?:your|an|the) unopened (?:order|item)s?|"
                r"unopened (?:orders|items) (?:can|may) be returned) (?:within|in) 30 days|"
                r"(?:the )?return (?:period|window) (?:for unopened (?:orders|items) )?is 30 days)"
                r"(?: (?:of|from) delivery)?",
                s,
            )
        )
    if topic == "express":
        return bool(
            re.fullmatch(
                r"(?:express (?:shipping|delivery) (?:takes|is|arrives in)|"
                r"(?:it takes )?)(?: )?2 business days(?: (?:for|with) express (?:delivery|shipping))?",
                s,
            )
            and "express" in s
        )
    return False


async def check(browser, folder, respondent, *, record=False, timeout=32000):
    folder.mkdir(parents=True, exist_ok=False)
    db = Database(str(folder / "chatbots.db"))
    detector = Detector(db, seed=False)
    real = isinstance(respondent, Qwen)
    evidence = {
        "checked_at": datetime.now(UTC).isoformat(),
        "scope": "local shop only",
        "model": MODEL if real else "negative control",
        "model_sha256": DIGEST if real else None,
        "policy": POLICY,
        "browser": browser.version,
        "status": "inconclusive",
        "guest": False,
        "turns": [],
        "blocked_requests": [],
        "errors": [],
    }
    async with local_shop(respondent, [q for _, q, _ in QUESTIONS]) as (url, requests):
        evidence.update(url=url, requests=requests)
        opts = (
            {"record_video_dir": str(folder), "record_video_size": VIEW}
            if record
            else {}
        )
        ctx = await browser.new_context(viewport=VIEW, service_workers="block", **opts)

        async def restrict(route):
            request = route.request
            if (request.method, request.url) in {("GET", url), ("POST", url + "/ask")}:
                await route.continue_()
            else:
                evidence["blocked_requests"].append(request.url)
                await route.abort()

        await ctx.route("**/*", restrict)
        tab = await ctx.new_page()
        tab.on("pageerror", lambda error: evidence["errors"].append(str(error)))
        video = tab.video

        async def mark(label=None, message=None, style=""):
            await tab.evaluate(
                """([id,text,style])=>{
              if(id)document.getElementById(id).className='ok';
              if(text){let s=document.getElementById('state');s.textContent=text;s.className=style;}
            }""",
                [label, message, style],
            )

        async def empty():
            state = await ctx.storage_state(indexed_db=True)
            return (
                not state["cookies"]
                and not state["origins"]
                and await tab.evaluate(
                    "()=>!sessionStorage.length && !localStorage.length"
                )
            )

        bot_id = None
        try:
            r = await tab.goto(url, wait_until="load")
            if not r or r.status != 200 or tab.url != url:
                raise RuntimeError("Local shop did not load")
            evidence["fresh_context"] = await empty()
            if not evidence["fresh_context"]:
                raise RuntimeError("Browser state was not empty")
            await mark("clean", "Checking the chat interface")
            await tab.locator("#model").evaluate(
                "(el, label)=>el.textContent=label", evidence["model"]
            )
            detected = await detect_page(detector, tab, url, r.status)
            evidence["widget_detected"] = detected.is_chatbot
            if not detected.is_chatbot:
                raise RuntimeError("Guest Chat QA did not recognize the local chat")
            # The platform is known for this bundled application. Don't display
            # an HTML signature such as "chat_input" as the model provider.
            detected.provider = evidence["model"]
            bot_id = detector.save_detection(
                detected, name="Seabrook Supply • local QA"
            )
            if db.get_chatbot_by_id(bot_id).guest_status != "untested":
                raise RuntimeError("Detection incorrectly verified access")
            await mark("widget", "Ready to ask as a guest")
            if record:
                await asyncio.sleep(1.0)
            for n, (topic, question, expected) in enumerate(QUESTIONS, 1):
                await mark(message=f"Checking answer {n} of {len(QUESTIONS)}")
                box = tab.get_by_role("textbox", name="Message")
                await box.press_sequentially(question, delay=43 if record else 0)
                if await box.input_value() != question:
                    raise RuntimeError("Question changed before submission")
                turn = {
                    "id": n,
                    "question": question,
                    "expected": expected,
                    "reply": None,
                    "relevant": False,
                }
                evidence["turns"].append(turn)
                start = time.monotonic()
                await tab.get_by_role("button", name="Send message").click()
                user = tab.locator(f'[data-kind="user"][data-turn="{n}"]')
                if not await user.is_visible() or await user.inner_text() != question:
                    raise RuntimeError("Sent message missing")
                answer = tab.locator(
                    f'[data-turn="{n}"]:is([data-kind="assistant"],[data-kind="signup"],[data-kind="error"])'
                )
                try:
                    await answer.wait_for(state="visible", timeout=timeout)
                except BrowserTimeout:
                    evidence["status"] = "no_reply"
                    break
                turn["elapsed_ms"] = round((time.monotonic() - start) * 1000)
                kind = await answer.get_attribute("data-kind")
                turn["kind"] = kind
                if kind != "assistant":
                    turn["notice"] = await answer.inner_text()
                    evidence["status"] = (
                        "signup_required" if kind == "signup" else "service_error"
                    )
                    break
                reply = await answer.inner_text()
                if (
                    len(requests) != n + 1
                    or requests[-1].get("turn") != n
                    or requests[-1].get("question") != question
                    or requests[-1].get("reply") != reply
                ):
                    raise RuntimeError("DOM / server mismatch")
                turn.update(reply=reply, relevant=relevant(topic, reply))
                print(
                    f"Guest > {question}\nBot   > {reply}\nMatch > {turn['relevant']}",
                    flush=True,
                )
                if not turn["relevant"]:
                    evidence["status"] = "unrelated_or_incorrect"
                    break
                await mark(topic)
                if record:
                    await asyncio.sleep(1.45)
            evidence["storage_empty_after"] = await empty()
            evidence["guest"] = (
                evidence["fresh_context"]
                and evidence["storage_empty_after"]
                and not any(e["credentials"] for e in requests)
                and not evidence["blocked_requests"]
                and not evidence["errors"]
                and len(requests) == 1 + len(evidence["turns"])
                and tab.url == url
                and all(t.get("kind") == "assistant" for t in evidence["turns"])
            )
            if (
                evidence["guest"]
                and len(evidence["turns"]) == len(QUESTIONS)
                and all(t["relevant"] for t in evidence["turns"])
            ):
                evidence["status"] = "verified" if real else "control_passed"
                await mark("guest", "2 of 2 answers verified", "ok")
            else:
                await mark(
                    message=evidence["status"].replace("_", " ").capitalize(),
                    style="bad",
                )
            if record:
                await asyncio.sleep(2.4)
        except (BrowserError, RuntimeError, OSError, ValueError) as exc:
            evidence["errors"].append(str(exc))
            evidence["status"] = "inconclusive"
        finally:
            try:
                await tab.screenshot(path=str(folder / "browser.png"), timeout=4000)
            finally:
                await ctx.close()
        if video:
            Path(await video.path()).rename(folder / "browser.webm")
    (folder / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
    )
    if bot_id is not None:
        db.record_local_test(bot_id, evidence)
        reopened = Database(str(folder / "chatbots.db"))
        saved = reopened.get_chatbot_by_id(bot_id)
        if (
            not saved
            or saved.guest_evidence != evidence
            or saved.guest_status != evidence["status"]
        ):
            raise RuntimeError("QA evidence did not survive database reopen")
        if reopened.get_stats()["accessible_count"] != int(
            evidence["status"] == "verified"
        ):
            raise RuntimeError("Guest reply count is inconsistent")
    return evidence


async def command(args):
    model = Qwen(args.model)
    dest = args.out / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=not args.visible)
        try:
            result = await check(browser, dest, model, record=args.record)
        finally:
            await browser.close()
    print(f"{result['status']} | {dest}")
    return 0 if result["status"] == "verified" else 1
