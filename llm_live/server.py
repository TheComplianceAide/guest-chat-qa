"""Local server for the live off-the-land LLM chat UI."""

import asyncio
import csv
import time
from urllib.parse import urlsplit
import uuid

from fastapi.responses import StreamingResponse
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from crawler import Crawler
from database import Database
from detector import Detector
from searcher import Searcher

from .api_backends import call_api_endpoint, discover_free_api_endpoints, save_custom_endpoint, KEYED_FREE_TIERS, STATIC_PUBLIC_APIS
from .github_pool import fetch_github_demos
from .hf_pool import canonicalize_url, fetch_spaces
from .relay import RelayManager, spec_key
from .agent import AgentEngine
from .tools_mcp import (
    ToolRegistry,
    augment_prompt_with_tools,
    handle_mcp_server_rpc,
    parse_prompt_tool_calls,
    run_tool_chat,
)
from .openai_compat import (
    CompletionRequest,
    chunk_payload,
    completion_payload,
    raw_messages,
    sse,
    transcript,
)

STATIC = Path(__file__).parent / "static"
RUNS = Path("llm-live-runs")
POOL = Path("llm_live/pool.json")
DISCOVER_URL_LIMIT = 8

app = FastAPI(title="Guest Chat Live")
relay = RelayManager(RUNS, POOL)
tools_registry = ToolRegistry(relay=relay)
agent = AgentEngine(
    "http://127.0.0.1:8618", Path("llm_live/agent_log.jsonl"), relay=relay, pool=relay.pool
)
_discover_lock = asyncio.Lock()
_pool_task = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(min_length=6, max_length=64)
    mode: str = Field(default="route", pattern="^(route|fanout)$")
    n: int = Field(default=10, ge=1, le=50)
    use_tools: bool = False


class MCPServerRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    transport: str = Field(default="http", pattern="^(http|stdio)$")
    url: str = ""
    command: str = ""
    args: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)


class DiscoverRequest(BaseModel):
    max_urls: int = Field(default=DISCOVER_URL_LIMIT, ge=1, le=25)


async def build_pool():
    """Merge free HTTP APIs, curated sites, CSV, HF Spaces, GitHub demos & DB."""
    before = len(relay.pool.specs)
    # 1. Free HTTP API endpoints (zero-key public + local Ollama/LM Studio + env-keyed + custom)
    try:
        api_items = await discover_free_api_endpoints()
        for item in api_items:
            relay.pool.add_api(
                item["name"],
                item["url"],
                item["model"],
                api_key=item.get("api_key", ""),
                api_key_env=item.get("api_key_env", ""),
                quality=item.get("quality", 135),
            )
        relay.pool.save()
        # Fast-probe unverified API endpoints immediately (~5-10s in parallel)
        api_specs = [
            s for s in relay.pool.specs
            if s.kind == "api" and not relay.pool.health.get(spec_key(s), {}).get("verified_live")
        ][:35]
        sem = asyncio.Semaphore(6)

        async def _probe_api(spec):
            async with sem:
                try:
                    await relay.probe(spec)
                except Exception:
                    pass

        if api_specs:
            await asyncio.gather(*(_probe_api(s) for s in api_specs))
            relay.pool.save()
    except Exception:
        pass

    # 2. CSV catalog (3,303 listings)
    csv_path = Path("data/All-listings.csv")
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                url = canonicalize_url(row.get("official_url") or "")
                name = (row.get("product") or url).strip()
                if url:
                    q = 15 if row.get("listing_type") == "Vendor listing" else 10
                    relay.pool.add(name, url, quality=q)

    # 3. Deep RUNNING Hugging Face Spaces + GitHub live demos in parallel
    hf_res, gh_res = await asyncio.gather(
        fetch_spaces(),
        fetch_github_demos(),
        return_exceptions=True,
    )
    if isinstance(hf_res, list):
        for name, url in hf_res:
            relay.pool.add(name, url, quality=25)
    if isinstance(gh_res, list):
        for name, url in gh_res:
            relay.pool.add(name, url, quality=20)

    # 4. Discovered SQLite chatbots
    db = Database()
    for bot in db.get_all_chatbots()[:500]:
        relay.pool.add(bot.name or bot.url, bot.url, quality=15)
    if len(relay.pool.specs) != before:
        relay.pool.save()


@app.on_event("startup")
async def start_relay():
    await relay.start()
    await tools_registry.start()
    global _pool_task
    _pool_task = asyncio.create_task(build_pool())
    asyncio.create_task(gardener())


@app.on_event("shutdown")
async def stop_relay():
    if _pool_task:
        _pool_task.cancel()
    agent.stop()
    if agent.task:
        agent.task.cancel()
    await tools_registry.stop()
    await relay.stop()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/pool")
def pool():
    verified = relay.pool.verified_live()
    return {
        "total": len(relay.pool.specs),
        "healthy": len(relay.pool.ordered()),
        "verified_live": len(verified),
        "api_total": sum(1 for s in relay.pool.specs if s.kind == "api"),
        "api_live": sum(1 for s in verified if s.kind == "api"),
    }


class CustomEndpointRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=8, max_length=300)
    model: str = Field(min_length=1, max_length=120)
    api_key: str = ""
    quality: int = Field(default=170, ge=1, le=200)


@app.post("/api/endpoints/custom")
async def add_custom_endpoint(request: CustomEndpointRequest):
    url = request.url.strip()
    if not url.endswith("/chat/completions") and url.endswith("/v1"):
        url = url + "/chat/completions"
    entry = {
        "name": request.name.strip(),
        "url": url,
        "model": request.model.strip(),
        "api_key": request.api_key.strip(),
        "quality": request.quality,
    }
    save_custom_endpoint(entry)
    relay.pool.add_api(
        entry["name"],
        entry["url"],
        entry["model"],
        api_key=entry["api_key"],
        quality=entry["quality"],
    )
    spec = next(
        (s for s in relay.pool.specs if s.kind == "api" and s.url == entry["url"] and s.model == entry["model"]),
        None,
    )
    ok = await relay.probe(spec) if spec else False
    relay.pool.save()
    return {"added": True, "verified_live": ok, "name": entry["name"]}


class ProbeRequest(BaseModel):
    count: int = Field(default=6, ge=1, le=25)


class ContextRequest(BaseModel):
    count: int = Field(default=3, ge=1, le=10)


@app.post("/api/probe")
async def probe_now(request: ProbeRequest):
    candidates = relay.pool.ordered()[: request.count]
    probed = ok = 0
    for spec in candidates:
        try:
            if await relay.probe(spec):
                ok += 1
            probed += 1
        except Exception:
            probed += 1
    relay.pool.save()
    return {"probed": probed, "ok": ok, "pool": len(relay.pool.specs)}


@app.post("/api/context-probe")
async def context_probe(request: ContextRequest):
    """Measure effective context on the top healthy endpoints."""
    specs = relay.pool.ordered()[: request.count]
    results = await asyncio.gather(
        *(relay.measure_context(s) for s in specs), return_exceptions=True
    )
    out = []
    for spec, res in zip(specs, results):
        if isinstance(res, Exception):
            out.append({"site": spec.name, "error": type(res).__name__})
        else:
            out.append({"site": spec.name, **res})
    return {"results": out}


class SweepRequest(BaseModel):
    count: int = Field(default=300, ge=1, le=5000)
    concurrency: int = Field(default=8, ge=1, le=16)


_sweep_task = None
_sweep_status = {"running": False, "stats": {}, "started_at": None}


@app.post("/api/sweep")
async def start_sweep(request: SweepRequest):
    global _sweep_task
    if _sweep_status["running"]:
        raise HTTPException(409, "A sweep is already running")

    async def run():
        _sweep_status.update(
            running=True, stats={}, started_at=time.time()
        )
        try:
            stats = await relay.sweep(
                request.count,
                request.concurrency,
                progress=lambda s: _sweep_status.update(stats=dict(s)),
            )
            _sweep_status["stats"] = stats
        finally:
            _sweep_status["running"] = False

    _sweep_task = asyncio.create_task(run())
    return {"started": True, "count": request.count}


@app.post("/api/agent/start")
async def agent_start():
    agent.start()
    return {"started": True, "status": agent.status}


@app.post("/api/agent/stop")
async def agent_stop():
    agent.stop()
    return {"started": False, "status": agent.status}


@app.get("/api/agent/status")
def agent_status():
    return agent.status


@app.get("/api/sweep/status")
def sweep_status():
    return _sweep_status


@app.get("/api/endpoints")
def endpoints(filter: str = "all"):
    now_epoch = time.time()
    rows = []
    for spec in relay.pool.specs:
        hk = spec_key(spec)
        state = relay.pool.health.get(hk, {})
        verified = bool(state.get("verified_live"))
        status = state.get("last_status")
        cooling = state.get("cooldown_until", 0) > now_epoch
        if filter == "live" and not verified:
            continue
        if filter == "api" and spec.kind != "api":
            continue
        if filter == "untested" and status is not None:
            continue
        if filter == "failed" and (status is None or verified):
            continue
        rows.append(
            {
                "name": spec.name,
                "url": spec.url,
                "kind": spec.kind,
                "model": spec.model,
                "quality": spec.quality,
                "verified_live": verified,
                "last_live_at": state.get("last_live_at"),
                "last_status": status,
                "latency": state.get("latency"),
                "fail_count": state.get("fail_count", 0),
                "success_count": state.get("success_count", 0),
                "cooling": cooling,
                "context_chars": state.get("context_chars"),
                "composer_limit": state.get("composer_limit"),
                "probe_sample": state.get("probe_sample"),
            }
        )
    rows.sort(
        key=lambda r: (
            not r["verified_live"],
            r["cooling"],
            r["latency"] if r["verified_live"] and r["latency"] else 999,
            -r["quality"],
        )
    )
    return {
        "endpoints": rows[:250],
        "total": len(relay.pool.specs),
        "matched": len(rows),
        "verified_live": len(relay.pool.verified_live()),
    }


async def probe_loop():
    """Keep endpoint freshness data current with cheap pings."""
    while True:
        try:
            await asyncio.sleep(1200)
            candidates = [
                s
                for s in relay.pool.ordered()
                if not relay.pool.health.get(urlsplit(s.url).netloc, {}).get(
                    "last_live_at"
                )
            ][:6]
            for spec in candidates:
                try:
                    await relay.probe(spec)
                except Exception:
                    pass
            relay.pool.save()
        except asyncio.CancelledError:
            return


GROW_EVERY = 12      # gardener cycles (~1 hour)
HF_EVERY = 72       # gardener cycles (~6 hours)
PRUNE_FAILS = 5


async def gardener():
    """Self-healing, self-building seed maintenance in the background."""
    cycle = 0
    while True:
        cycle += 1
        try:
            await relay.sweep_idle()
            # Heal: probe the least-recently-verified endpoints.
            candidates = [
                s
                for s in relay.pool.ordered()
                if not relay.pool.health.get(spec_key(s), {}).get(
                    "last_status"
                )
            ]
            if not candidates:
                oldest = sorted(
                    relay.pool.specs,
                    key=lambda s: relay.pool.health.get(
                        spec_key(s), {}
                    ).get("last_live_at", ""),
                )
                candidates = oldest
            for spec in candidates[:6]:
                try:
                    await relay.probe(spec)
                except Exception:
                    pass
            relay.pool.save()

            # Prune: drop endpoints that never came back.
            before = len(relay.pool.specs)
            relay.pool.specs = [
                s for s in relay.pool.specs
                if relay.pool.health.get(spec_key(s), {}).get(
                    "fail_count", 0
                ) < PRUNE_FAILS
                or s.quality >= 50
                or s.kind == "api"
            ]
            if len(relay.pool.specs) != before:
                relay.pool.save()

            # Build: discovery round about once an hour.
            if cycle % GROW_EVERY == 0 and not _discover_lock.locked():
                try:
                    await discover(DiscoverRequest(max_urls=8))
                except Exception:
                    pass

            # Refresh the Hugging Face catalog about every six hours.
            if cycle % HF_EVERY == 0:
                try:
                    for name, url in await fetch_spaces():
                        relay.pool.add(name, url, quality=25)
                    relay.pool.save()
                except Exception:
                    pass
        except asyncio.CancelledError:
            return
        except Exception:
            pass
        await asyncio.sleep(300)


@app.post("/api/chat")
async def chat(request: ChatRequest):
    started = time.monotonic()
    if request.use_tools:
        result = await run_tool_chat(
            relay, tools_registry, request.session_id, request.message
        )
    elif request.mode == "fanout":
        result = await relay.chat_fanout(
            request.session_id, request.message, size=request.n
        )
    else:
        result = await relay.chat_auto(request.session_id, request.message)
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


@app.get("/api/tools")
def list_tools():
    return tools_registry.describe()


@app.post("/api/mcp/servers")
async def add_mcp_server(request: MCPServerRequest):
    cfg = {"transport": request.transport}
    if request.transport == "http":
        if not request.url.startswith(("http://", "https://")):
            raise HTTPException(400, "HTTP MCP server requires a valid url")
        cfg["url"] = request.url.strip()
        if request.headers:
            cfg["headers"] = request.headers
    else:
        if not request.command.strip():
            raise HTTPException(400, "stdio MCP server requires a command")
        cfg["command"] = request.command.strip()
        cfg["args"] = request.args
    return await tools_registry.add_server(request.name, cfg)


@app.delete("/api/mcp/servers/{name}")
async def delete_mcp_server(name: str):
    removed = await tools_registry.remove_server(name)
    if not removed:
        raise HTTPException(404, "MCP server not found")
    return {"removed": True, "name": name}


@app.post("/mcp")
async def mcp_server_endpoint(request: Request):
    """Expose Guest Chat Live itself as a standard Streamable HTTP MCP server."""
    body = await request.json()
    if isinstance(body, list):
        return [await handle_mcp_server_rpc(item, relay, tools_registry) for item in body]
    return await handle_mcp_server_rpc(body, relay, tools_registry)


@app.post("/api/discover")
async def discover(request: DiscoverRequest):
    """One bounded discovery round: search, crawl, detect, merge into the pool."""
    if _discover_lock.locked():
        raise HTTPException(409, "A discovery round is already running")
    async with _discover_lock:
        db = Database()
        searcher = Searcher(db)
        detector = Detector(db)
        found, checked = [], 0
        async with Crawler(headless=True) as crawler:
            results = await searcher.search_for_chatbots_continuous(
                max_new_urls=max(request.max_urls, 10),
                round_num=int(time.time() // 3600) % 20 + 1,
            )
            for result in results[: request.max_urls]:
                checked += 1
                crawl = await crawler.crawl(result.url)
                if crawl.error:
                    db.add_scanned_url(result.url, "error", crawl.error)
                    continue
                detection = detector.detect(crawl)
                if detection.is_chatbot:
                    detector.save_detection(detection)
                    name = detection.page_title or result.url
                    if relay.pool.add(name, crawl.final_url, quality=20):
                        found.append({"name": name, "url": crawl.final_url})
                else:
                    db.add_scanned_url(crawl.final_url, "none")
        relay.pool.save()
        return {"checked": checked, "found": found, "pool": len(relay.pool.specs)}


def _direct_models() -> list[dict]:
    """Models available as direct pass-through (static public + env-keyed)."""
    models = []
    import os
    for item in STATIC_PUBLIC_APIS:
        models.append({
            "id": item["model"],
            "object": "model",
            "owned_by": item["name"].split()[0].lower(),
        })
    for label, env_var, url, model, _quality in KEYED_FREE_TIERS:
        if os.environ.get(env_var, "").strip():
            models.append({
                "id": model,
                "object": "model",
                "owned_by": label.split()[0].lower(),
            })
    return models


def _find_direct_backend(model_id: str):
    """Look up a direct backend by model id. Returns (url, model, api_key, api_key_env) or None."""
    import os
    for item in STATIC_PUBLIC_APIS:
        if item["model"] == model_id:
            return item["url"], item["model"], item.get("api_key", ""), ""
    for _label, env_var, url, model, _quality in KEYED_FREE_TIERS:
        if model == model_id and os.environ.get(env_var, "").strip():
            return url, model, "", env_var
    return None


@app.get("/v1/models")
def v1_models():
    data = [
        {"id": "guest-auto", "object": "model", "owned_by": "guest-relay"},
        {"id": "guest-fanout", "object": "model", "owned_by": "guest-relay"},
    ]
    seen = {d["id"] for d in data}
    for m in _direct_models():
        if m["id"] not in seen:
            data.append(m)
            seen.add(m["id"])
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def v1_chat(request: CompletionRequest):
    prompt = transcript(request.messages)
    if not prompt:
        raise HTTPException(400, "messages must not be empty")
    msgs = raw_messages(request.messages)
    prompt_for_browser = (
        augment_prompt_with_tools(prompt, request.tools) if request.tools else prompt
    )
    session_id = "api-" + uuid.uuid4().hex[:10]
    started = time.monotonic()

    # Direct pass-through for keyed backend models (e.g. codex-mini-latest, gpt-4o)
    backend = _find_direct_backend(request.model)
    if backend:
        url, model, api_key, api_key_env = backend
        result = await call_api_endpoint(
            url, model, msgs,
            api_key=api_key,
            api_key_env=api_key_env,
            tools=request.tools,
            tool_choice=request.tool_choice,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            timeout=120.0,
        )
        seconds = round(time.monotonic() - started, 1)
        if result.get("status") != "ok":
            raise HTTPException(502, detail={"status": result.get("status"),
                                             "error": result.get("error", "")})
        if request.stream:
            async def gen():
                tcs = result.get("tool_calls")
                text = result.get("reply") or ""
                yield sse(chunk_payload(request.model, "", role="assistant"))
                if text:
                    words = text.split(" ")
                    for i in range(0, len(words), 3):
                        chunk = " ".join(words[i : i + 3])
                        if i + 3 < len(words):
                            chunk += " "
                        yield sse(chunk_payload(request.model, chunk))
                if tcs:
                    yield sse(chunk_payload(request.model, "", tool_calls=tcs))
                    yield sse(chunk_payload(request.model, "", finish="tool_calls"))
                else:
                    yield sse(chunk_payload(request.model, "", finish="stop"))
                yield "data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        site = result.get("model_used") or model
        return completion_payload(request.model, result.get("reply", ""), seconds, site,
                                 tool_calls=result.get("tool_calls"))

    try:
        if request.model == "guest-fanout" or request.model.startswith("guest-fanout-"):
            size = request.fanout
            if request.model.startswith("guest-fanout-"):
                try:
                    size = max(1, min(50, int(request.model.split("-")[-1])))
                except ValueError:
                    pass
            result = await relay.chat_fanout(
                session_id,
                prompt_for_browser,
                size=size,
                messages=msgs,
                tools=request.tools,
                tool_choice=request.tool_choice,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            if result.get("status") == "ok":
                print(
                    f"[fanout] model={request.model} asked={result.get('asked')} "
                    f"answers={result.get('answers')} winner={result.get('site')} "
                    f"tools={bool(result.get('tool_calls'))}",
                    flush=True,
                )
        else:
            result = await relay.chat_auto(
                session_id,
                prompt_for_browser,
                messages=msgs,
                tools=request.tools,
                tool_choice=request.tool_choice,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            if (
                result.get("status") == "ok"
                and request.tools
                and not result.get("tool_calls")
            ):
                valid_names = {
                    t.get("function", {}).get("name", "")
                    for t in request.tools
                    if isinstance(t, dict)
                }
                parsed = parse_prompt_tool_calls(result.get("reply", ""), valid_names)
                if parsed:
                    result["tool_calls"] = parsed
                    result["reply"] = ""
    finally:
        # Clean up ephemeral stateless API browser contexts immediately
        for key in [k for k in list(relay.sessions) if k[0].startswith(session_id)]:
            sess = relay.sessions.pop(key, None)
            if sess:
                await sess.close()
    seconds = round(time.monotonic() - started, 1)
    if result.get("status") != "ok":
        raise HTTPException(502, detail={"status": result.get("status"),
                                         "attempts": result.get("attempts", [])})
    if request.stream:
        async def gen():
            tcs = result.get("tool_calls")
            text = result.get("reply") or ""
            yield sse(chunk_payload(request.model, "", role="assistant"))
            if text:
                words = text.split(" ")
                for i in range(0, len(words), 3):
                    chunk = " ".join(words[i : i + 3])
                    if i + 3 < len(words):
                        chunk += " "
                    yield sse(chunk_payload(request.model, chunk))
            if tcs:
                yield sse(chunk_payload(request.model, "", tool_calls=tcs))
                yield sse(chunk_payload(request.model, "", finish="tool_calls"))
            else:
                yield sse(chunk_payload(request.model, "", finish="stop"))
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return completion_payload(
        request.model,
        result.get("reply", ""),
        seconds,
        result["site"],
        tool_calls=result.get("tool_calls"),
    )


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
