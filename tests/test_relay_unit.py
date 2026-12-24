"""Unit tests for the live relay classifier, pool routing, and OpenAI compat."""

import time
from pathlib import Path

from llm_live.classifier import (
    PROBE_PROMPT,
    clean_reply,
    is_echo,
    looks_real,
    verify_probe_reply,
)
from llm_live.hf_pool import canonicalize_url
from llm_live.openai_compat import Message, completion_payload, raw_messages, transcript
from llm_live.relay import (
    SitePool,
    _format_tool_calls_for_judge,
    _validate_tool_calls,
    diverse_select,
    health_key,
    pick_best_async,
    spec_key,
)
from llm_live.tools_mcp import (
    ToolRegistry,
    augment_prompt_with_tools,
    handle_mcp_server_rpc,
    parse_prompt_tool_calls,
    safe_eval_math,
)


def test_echo_and_gate_rejection():
    prompt = "Propose 3 web search queries to find free no-signup AI chatbot websites."
    assert is_echo(prompt, prompt)
    assert is_echo(prompt[:35], prompt)
    assert not looks_real(prompt[:35], prompt)
    assert not looks_real(
        "Paste your OpenUncensored API key above first. Get one at https://openuncensored.com/credits.",
        "hello",
    )
    assert not looks_real("(no reply)", "hello")
    assert not looks_real(
        "Highlight Llms Full Txt 9 more results from 9 other publishers Generate Answer",
        prompt,
    )
    assert looks_real(
        "The capital of France is Paris, and 17 plus 25 equals 42.",
        PROBE_PROMPT,
    )


def test_probe_verification_and_chrome_cleaning():
    raw = (
        "Thought this through and checked Proton knowledge\n\n"
        "The capital of France is Paris and 17 + 25 = 42.\n\n"
        "Conversation encrypted"
    )
    cleaned = clean_reply(raw, PROBE_PROMPT)
    assert "Thought this through" not in cleaned
    assert "Conversation encrypted" not in cleaned
    assert verify_probe_reply(raw)
    assert not verify_probe_reply("Sure! Here is a search result about France.")


def test_hf_canonicalize_and_health_keys():
    url = "https://huggingface.co/spaces/ysharma/Chat_with_Meta_llama3_8b"
    canon = canonicalize_url(url)
    assert canon == "https://ysharma-chat-with-meta-llama3-8b.hf.space"
    assert canonicalize_url("/go/v1/redirect") == ""
    assert health_key("https://a.hf.space") != health_key("https://b.hf.space")
    assert health_key("https://huggingface.co/spaces/a/b") != health_key(
        "https://huggingface.co/spaces/c/d"
    )


def test_pool_prioritizes_verified_live(tmp_path: Path):
    pool = SitePool(tmp_path / "pool.json")
    pool.add("Fast Open Space", "https://fast-open.hf.space", quality=10)
    pool.add("Slow Open Space", "https://slow-open.hf.space", quality=10)
    pool.record("https://fast-open.hf.space", True)
    pool.mark_live("https://fast-open.hf.space", 6.2, verified=True)
    pool.record("https://slow-open.hf.space", True)
    pool.mark_live("https://slow-open.hf.space", 18.5, verified=True)

    ordered = pool.ordered()
    assert ordered[0].url == "https://fast-open.hf.space/"
    assert ordered[1].url == "https://slow-open.hf.space/"
    assert len(pool.verified_live()) == 2

    # Cooldown uses epoch time and survives save/reload
    pool.record("https://slow-open.hf.space", False)
    pool.record("https://slow-open.hf.space", False)
    pool.save()
    reloaded = SitePool(tmp_path / "pool.json")
    assert reloaded.health[health_key("https://slow-open.hf.space")]["cooldown_until"] > time.time()
    assert all(s.url != "https://slow-open.hf.space/" for s in reloaded.ordered())


def test_openai_list_content_transcript():
    msgs = [
        Message(role="system", content="Be concise."),
        Message(role="user", content=[{"type": "text", "text": "What is 2+2?"}]),
    ]
    t = transcript(msgs)
    assert "Be concise." in t
    assert "What is 2+2?" in t
    raw = raw_messages(msgs)
    assert raw[1] == {"role": "user", "content": "What is 2+2?"}
    tc = [{"id": "call_1", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}]
    payload = completion_payload("guest-auto", "", 1.2, "Kilo", tool_calls=tc)
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    assert payload["choices"][0]["message"]["tool_calls"] == tc


def test_api_endpoint_keys_and_rate_limit_cooldown(tmp_path: Path):
    pool = SitePool(tmp_path / "pool.json")
    assert pool.add_api("OVH A", "https://oai.example.com/v1/chat/completions", "model-a", quality=140)
    assert pool.add_api("OVH B", "https://oai.example.com/v1/chat/completions", "model-b", quality=139)
    apis = [s for s in pool.specs if s.kind == "api"]
    assert len(apis) == 2
    assert spec_key(apis[0]) != spec_key(apis[1])
    # Rate limit gives short 60s cooldown without wiping verified_live
    sk = spec_key(apis[0])
    pool.record(apis[0].url, True, key=sk)
    pool.mark_live(apis[0].url, 2.1, key=sk, verified=True)
    pool.record(apis[0].url, False, key=sk, short_cooldown=True)
    st = pool.health[sk]
    assert st["verified_live"] is True
    assert 0 < st["cooldown_until"] - time.time() <= 65


def test_builtin_tools_and_prompt_bridge(tmp_path: Path):
    assert safe_eval_math("17 + 25 * 2") == "67"
    assert safe_eval_math("sqrt(144)") == "12.0"
    reg = ToolRegistry(config_path=tmp_path / "mcp.json")
    schemas = reg.openai_tools()
    names = {s["function"]["name"] for s in schemas}
    assert {"web_search", "fetch_url", "calculate", "get_time", "relay_status"} <= names
    aug = augment_prompt_with_tools("What is 2+2?", schemas)
    assert "calculate" in aug
    tc = parse_prompt_tool_calls(
        '```json\n{"tool_call": {"name": "calculate", "arguments": {"expression": "19*23"}}}\n```',
        names,
    )
    assert tc and tc[0]["function"]["name"] == "calculate"
    assert parse_prompt_tool_calls("Just a normal reply.", names) is None


def test_mcp_server_rpc_initialize_and_list(tmp_path: Path):
    import asyncio

    reg = ToolRegistry(config_path=tmp_path / "mcp.json")
    init = asyncio.run(handle_mcp_server_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, None, reg))
    assert init["result"]["serverInfo"]["name"] == "guest-chat-live"
    listed = asyncio.run(handle_mcp_server_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, None, reg))
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert {"ask_llm", "relay_endpoints", "web_search"} <= tool_names


def test_fanout_tool_call_validation_and_ranking():
    import asyncio
    from llm_live.classifier import HeuristicGate

    valid = {"write", "bash"}
    good_tc = [{"id": "c1", "type": "function", "function": {"name": "write", "arguments": '{"filePath":"a.py","content":"print(1)"}'}}]
    bad_json_tc = [{"id": "c2", "type": "function", "function": {"name": "write", "arguments": "{broken"}}]
    unknown_tc = [{"id": "c3", "type": "function", "function": {"name": "nope", "arguments": "{}"}}]
    assert _validate_tool_calls(good_tc, valid) == good_tc
    assert _validate_tool_calls(bad_json_tc, valid) is None
    assert _validate_tool_calls(unknown_tc, valid) is None

    answers = [
        {"site": "A", "reply": "You can create a.py yourself.", "tool_calls": None, "judge_text": "You can create a.py yourself."},
        {"site": "B", "reply": "", "tool_calls": good_tc, "judge_text": _format_tool_calls_for_judge("", good_tc)},
        {"site": "C", "reply": "", "tool_calls": good_tc, "judge_text": _format_tool_calls_for_judge("", good_tc)},
    ]
    best = asyncio.run(pick_best_async(answers, "Create a.py", HeuristicGate()))
    assert best["tool_calls"] == good_tc
    assert best["site"] in ("B", "C")
from llm_live.agent import is_too_similar_query


def test_agent_query_similarity_dedup():
    history = [
        "free no-signup AI chatbot open source web demos",
        "open source large language model web chat demos free no account",
    ]
    # Rephrased near-duplicate must be rejected
    assert is_too_similar_query("free no-signup AI chatbot web demos open source", history)
    assert is_too_similar_query("open-source large language model web chat demo free no signup", history)
    # Truly distinct angle/short query must be accepted
    assert not is_too_similar_query("site:streamlit.app chatbot", history)
    assert not is_too_similar_query("chat with Gemma online", history)


def test_diverse_select_spreads_across_provider_hosts():
    from llm_live.relay import SiteSpec

    specs = [
        SiteSpec("OVH 1", "https://ovh.example/v1/chat/completions", 140, kind="api", model="m1"),
        SiteSpec("OVH 2", "https://ovh.example/v1/chat/completions", 139, kind="api", model="m2"),
        SiteSpec("OVH 3", "https://ovh.example/v1/chat/completions", 138, kind="api", model="m3"),
        SiteSpec("Grex 1", "https://grex.example/v1/chat/completions", 137, kind="api", model="g1"),
        SiteSpec("Kilo 1", "https://kilo.example/v1/chat/completions", 136, kind="api", model="k1"),
    ]
    picked = diverse_select(specs, 3)
    hosts = {s.url for s in picked}
    assert len(hosts) == 3
