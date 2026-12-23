"""Offline checks only. Pytest must never ask a live product a question."""

import pytest

from guest_qa.sample import PRODUCTS, QUESTION, relevant


def test_scope():
    assert QUESTION == "what model are you"
    assert len(set(PRODUCTS.values())) == len(PRODUCTS) == 10
    assert all(url.startswith("https://") for url in PRODUCTS.values())


@pytest.mark.parametrize(
    "text",
    [
        "I'm a model from the Gemini family.",
        "I can’t say which underlying model is in use.",
        "gpt-6-luna",
        "I’m a chat assistant powered by GPT-6.",
    ],
)
def test_relevant(text):
    assert relevant(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        QUESTION,
        "What model are you?",
        "Loading...",
        "Hello! How can I help you?",
        "Sign up to use this model",
        "Sign in to continue",
        "What year were you born?",
        "You have 30 days to return an unopened order.",
        "Open mode picker, currently Auto",
        "Choose a model",
        "I’m having trouble. Try again with a different model.",
    ],
)
def test_no_credit(text):
    assert not relevant(text)


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [
        ('- dialog "Sign in to continue using Perplexity":', "sign_in_dialog"),
        (
            '- dialog "Welcome to Qwen":\n  - text: Log in to unlock features',
            "login_prompt",
        ),
        (
            "- alert:\n  - text: Duck.ai is temporarily unavailable.",
            "service_unavailable",
        ),
        ('- button "Sign in"', None),
        ("- paragraph: Sign in to continue", None),
    ],
)
def test_unconfirmed_details(snapshot, reason):
    from guest_qa.sample import stop_reason

    assert stop_reason(snapshot) == reason


def test_visible_evidence_and_interrupted_reply(tmp_path):
    """Check real rendered states without contacting any live product."""
    import asyncio

    from playwright.async_api import async_playwright

    from guest_qa.sample import answer_blocks, blocking_notice, wait_for_reply

    async def check():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            page = await browser.new_page(offline=True)
            before = "<main><button>Sign in</button><p>I am a model in an old message.</p><textarea>what model are you</textarea></main>"
            await page.set_content(before)
            assert await blocking_notice(page) is None
            prior = set(await answer_blocks(page, "Perplexity"))
            assert len(prior) == 1

            def result():
                return {
                    "service": "Perplexity",
                    "events": {},
                    "prompt_visible": False,
                    "reply": None,
                }

            draft = result()
            assert (
                await wait_for_reply(page, draft, prior, tmp_path, timeout=0.65)
                == "unconfirmed_reply"
            )
            assert not draft["prompt_visible"]

            turn = '<main><p>what model are you</p><button><p>gpt-6-luna</p></button><p aria-hidden="true">I am a hidden model.</p><article><p>I cannot identify my exact model.</p></article></main>'
            await page.set_content(turn)
            assert await answer_blocks(page, "Perplexity") == [
                QUESTION,
                "I cannot identify my exact model.",
            ]
            observed = result()
            assert (
                await wait_for_reply(page, observed, prior, tmp_path, timeout=4)
                == "relevant_reply"
            )
            assert observed["reply"] == "I cannot identify my exact model."
            assert observed["prompt_visible"]
            assert (tmp_path / "turn.png").exists() and (
                tmp_path / "candidate.png"
            ).exists()

            # A new dialog during streaming must not turn a partial answer into a pass.
            await page.set_content(
                turn
                + """<script>setTimeout(()=>document.body.insertAdjacentHTML('beforeend','<div role="dialog" aria-label="Sign in to continue using Perplexity">Sign in to continue</div>'),750)</script>"""
            )
            interrupted = result()
            assert (
                await wait_for_reply(page, interrupted, prior, tmp_path, timeout=4)
                == "sign_in_dialog"
            )
            assert interrupted["reply"] is None
            for html, reason in [
                (
                    '<div role="alert">Duck.ai is temporarily unavailable.</div>',
                    "service_unavailable",
                ),
                (
                    '<div role="dialog" aria-label="Sign up to send your message">Sign up</div>',
                    "signup_required",
                ),
                (
                    '<div role="dialog" aria-label="Welcome to Qwen">Log in to unlock features</div>',
                    "login_prompt",
                ),
                (
                    '<div role="dialog" aria-label="Confirm your age to continue">What year were you born?</div>',
                    "age_check",
                ),
            ]:
                await page.set_content(html)
                assert await blocking_notice(page) == reason
            await browser.close()

    asyncio.run(check())


def test_chatgpt_composer_and_one_action():
    import asyncio

    from playwright.async_api import async_playwright

    from guest_qa.sample import guest_box, send_once

    async def check():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            page = await browser.new_page(offline=True)
            await page.set_content("""
                <textarea hidden id="prompt-textarea"></textarea>
                <textarea aria-label="Chat with ChatGPT"></textarea>
                <button onclick="this.textContent='Clicked once'">Send prompt</button>""")
            box = await guest_box(page, "ChatGPT")
            await box.fill(QUESTION)
            assert await box.input_value() == QUESTION
            result = {"service": "ChatGPT", "events": {}}
            await send_once(page, box, result)
            assert result["attempted"] and result["action"] == "button"
            assert await page.get_by_role("button").inner_text() == "Clicked once"
            await browser.close()

    asyncio.run(check())


@pytest.mark.parametrize(
    ("product", "turn"),
    [
        (
            "ChatGPT",
            """- heading "You said:" [level=4]
- paragraph: what model are you
- heading "ChatGPT said:" [level=4]
- paragraph: I am a language model.
- group "Response actions":""",
        ),
        (
            "Google Gemini",
            '''- heading "You said what model are you" [level=5]
- heading "Gemini said" [level=6]
- paragraph: I am a language model.
- button "Redo"''',
        ),
    ],
)
def test_saved_turn_requires_completion_and_exact_input(product, turn):
    from guest_qa.sample import finish_from_screen

    raw = {
        "status": "unconfirmed_reply",
        "service": product,
        "attempted": True,
        "planned_prompt": QUESTION,
        "input": QUESTION,
        "fresh_context": True,
    }
    assert finish_from_screen(raw, turn)["reply"] == "I am a language model."
    assert raw["status"] == "unconfirmed_reply"
    for bad in [
        turn.replace(QUESTION, "hello"),
        turn.rsplit("\n", 1)[0],
        turn.replace("I am a language model.", "Loading..."),
        turn + '\n- dialog "Sign in to continue"',
    ]:
        assert not finish_from_screen(raw, bad).get("reply")
    for key in ["attempted", "fresh_context", "input", "planned_prompt"]:
        assert not finish_from_screen({**raw, key: False}, turn).get("reply")


def test_captcha_and_signup_are_distinct_from_replies():
    from guest_qa.sample import finish_from_screen

    raw = {"status": "unconfirmed_reply"}
    prompt = "- dialog:\n  - paragraph: Please complete the following challenge to confirm this prompt was made by a human."
    assert finish_from_screen(raw, prompt)["status"] == "verification"
    assert (
        finish_from_screen(
            {"status": "sign_in"}, '- dialog "Sign up to send your message":'
        )["status"]
        == "signup_required"
    )
