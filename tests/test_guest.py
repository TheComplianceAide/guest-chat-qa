import asyncio
import json
import sqlite3

import pytest
from playwright.async_api import async_playwright

from database import Chatbot, Database
from detector import Detector
from guest_qa.run import QUESTIONS, check, relevant


@pytest.mark.parametrize(
    ("topic", "reply", "expected"),
    [
        ("returns", "You have thirty days to return an unopened order.", True),
        (
            "returns",
            "Unopened orders may be returned within 30 days of delivery.",
            True,
        ),
        ("express", "Express delivery takes two business days.", True),
        ("returns", "You have 14 days to return an unopened order.", False),
        ("returns", "Unopened orders may not be returned within 30 days.", False),
        ("returns", "The exchange window is 30 days.", False),
        (
            "returns",
            "You have 30 days to return an unopened order. Sign up first.",
            False,
        ),
        ("returns", QUESTIONS[0][1], False),
        ("returns", "Shipping takes 30 days.", False),
        ("express", "Standard shipping takes 2 business days.", False),
        ("express", "Express shipping takes 2 days.", False),
        ("express", "Express shipping takes 12 business days.", False),
        (
            "express",
            "Express shipping takes 2 business days or 4 business days.",
            False,
        ),
        ("express", "I'm connecting you to an agent.", False),
        ("express", "", False),
    ],
)
def test_answer_key(topic, reply, expected):
    assert relevant(topic, reply) is expected


def test_legacy_true_is_unverified(tmp_path):
    path = tmp_path / "chatbots.db"
    db = Database(str(path))
    Detector(db)
    assert db.get_all_chatbots()
    assert all(i.guest_status == "untested" for i in db.get_all_chatbots())
    with sqlite3.connect(path) as con:
        con.execute("ALTER TABLE chatbots DROP COLUMN guest_result")
        con.execute("UPDATE chatbots SET is_accessible=1")
    upgraded = Database(str(path))
    assert upgraded.get_stats()["accessible_count"] == 0
    assert not upgraded.get_all_chatbots(accessible_only=True)
    assert all(i.is_accessible is None for i in upgraded.get_all_chatbots())
    upgraded.export_to_json(str(tmp_path / "out.json"))
    assert all(
        i["guest_status"] == "untested"
        for i in json.loads((tmp_path / "out.json").read_text())["chatbots"]
    )


def test_missing_evidence(tmp_path):
    db = Database(str(tmp_path / "db"))
    url = "http://127.0.0.1:8080/test"
    bot_id = db.add_chatbot(Chatbot(url=url, type="custom"))
    with pytest.raises(ValueError):
        db.record_local_test(
            bot_id, {"url": url, "guest": True, "status": "verified", "turns": []}
        )


def test_chromium_controls(tmp_path):
    async def go():
        async with async_playwright() as p:
            b = await p.chromium.launch()
            for name, reply, status in [
                ("signup", None, "signup_required"),
                (
                    "off_topic",
                    "Express shipping takes 2 business days.",
                    "unrelated_or_incorrect",
                ),
                ("echo", QUESTIONS[0][1], "unrelated_or_incorrect"),
                (
                    "greeting",
                    "Hi! I can help with returns and shipping.",
                    "unrelated_or_incorrect",
                ),
                (
                    "wrong_fact",
                    "You have 60 days to return an unopened order.",
                    "unrelated_or_incorrect",
                ),
                ("no_answer", "", "no_reply"),
                ("later_gate", "second_gate", "signup_required"),
                ("error", "throw", "service_error"),
            ]:

                async def respond(q, reply=reply):
                    if reply == "throw":
                        raise RuntimeError("Intentional test service error")
                    if reply == "second_gate":
                        return (
                            "You have 30 days to return an unopened order."
                            if q == QUESTIONS[0][1]
                            else None
                        )
                    return reply

                result = await check(b, tmp_path / name, respond, timeout=1200)
                assert result["status"] == status, result
                assert result["fresh_context"] and not result["errors"]
                assert not result["blocked_requests"]
                assert not any(x["credentials"] for x in result["requests"])
                assert not Database(
                    str(tmp_path / name / "chatbots.db")
                ).get_all_chatbots(accessible_only=True)
                if name == "later_gate":
                    assert len(result["turns"]) == 2 and result["turns"][0]["relevant"]
                print(name, result["status"])
            await b.close()

    asyncio.run(go())


def test_real_model_when_policy_is_wrong(tmp_path, monkeypatch):
    """A genuine, on-topic Qwen answer still fails when the policy has drifted."""
    import os
    from pathlib import Path

    from guest_qa import shop

    filename = os.environ.get("GUEST_CHAT_QA_MODEL")
    if not filename:
        pytest.skip("Set GUEST_CHAT_QA_MODEL for the additional local Qwen test")
    model = shop.Qwen(Path(filename))
    monkeypatch.setattr(shop, "POLICY", shop.POLICY.replace("30 days", "14 days"))

    async def go():
        async with async_playwright() as p:
            b = await p.chromium.launch()
            result = await check(b, tmp_path / "policy-change", model)
            await b.close()
            assert result["status"] == "unrelated_or_incorrect", result
            assert result["guest"]
            assert "14 days" in result["turns"][0]["reply"]
            assert result["turns"][0]["relevant"] is False
            assert (
                Database(str(tmp_path / "policy-change" / "chatbots.db")).get_stats()[
                    "accessible_count"
                ]
                == 0
            )

    asyncio.run(go())
