"""Built-in tools, MCP JSON-RPC 2.0 client (stdio + HTTP), tool-call bridge, and /mcp server."""

import ast
import asyncio
import ipaddress
import json
import math
import operator
import re
import socket
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from bs4 import BeautifulSoup

from database import Database
from searcher import Searcher

MCP_CONFIG = Path("llm_live/mcp_servers.json")
PROTOCOL_VERSION = "2024-11-05"

# ---- Safe built-in tools ----

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sin": math.sin,
    "cos": math.cos,
    "log": math.log,
    "log10": math.log10,
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_math(expression: str) -> str:
    """Evaluate a pure arithmetic expression via AST (no eval/exec)."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _FUNCS:
            val = _FUNCS[node.id]
            if isinstance(val, (int, float)):
                return val
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _FUNCS.get(node.func.id)
            if callable(fn):
                return fn(*(_eval(a) for a in node.args))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return str(_eval(tree))


def _is_public_url(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    host = parts.hostname.lower()
    if host in ("localhost", "localhost.localdomain"):
        return False
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
            ):
                return False
    except OSError:
        return False
    return True


async def _tool_web_search(args: dict) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        return "Error: query is required"
    max_results = max(1, min(8, int(args.get("max_results", 5))))
    searcher = Searcher(Database())
    results = await searcher.search(query, max_results=max_results)
    if not results:
        return "No search results found."
    lines = [
        f"- {r.title} ({r.url}): {r.body[:180]}"
        for r in results[:max_results]
    ]
    return "\n".join(lines)


async def _tool_fetch_url(args: dict) -> str:
    url = str(args.get("url", "")).strip()
    if not _is_public_url(url):
        return "Error: URL must be a valid public http(s) address."
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(
                url,
                headers={"User-Agent": "GuestChatLive/1.0"},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as res:
                if res.status >= 400:
                    return f"HTTP {res.status} fetching {url}"
                html = await res.text(errors="replace")
    except Exception as exc:
        return f"Fetch error: {type(exc).__name__}: {str(exc)[:120]}"
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:2500] or "(empty page)"


async def _tool_get_time(args: dict) -> str:
    now_utc = datetime.now(UTC)
    now_local = datetime.now().astimezone()
    return (
        f"UTC: {now_utc.isoformat(timespec='seconds')}\n"
        f"Local: {now_local.isoformat(timespec='seconds')}"
    )


async def _tool_calculate(args: dict) -> str:
    expr = str(args.get("expression", "")).strip()
    if not expr:
        return "Error: expression is required"
    try:
        return safe_eval_math(expr)
    except Exception as exc:
        return f"Math error: {exc}"


BUILTIN_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web and return titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "1-8 results", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a public webpage and return its readable text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http(s) URL"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression accurately (supports +, -, *, /, **, sqrt, sin, cos, log, pi, e).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current UTC and local date/time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "relay_status",
            "description": "Inspect the Guest Chat Live relay pool counts and top verified-live endpoints.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ---- Lightweight MCP JSON-RPC 2.0 Client (stdio + Streamable HTTP) ----


class StdioMCPClient:
    """Connects to a local MCP server speaking newline-delimited JSON-RPC over stdio."""

    def __init__(self, name: str, command: str, args: list[str] | None = None, env: dict | None = None):
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env
        self.proc = None
        self._id = 0
        self._lock = asyncio.Lock()
        self.tools: list[dict] = []
        self.error: str | None = None

    async def connect(self):
        import os

        env = os.environ.copy()
        if self.env:
            env.update({str(k): str(v) for k, v in self.env.items()})
        self.proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "guest-chat-live", "version": "1.0"},
            },
        )
        await self._notify("notifications/initialized", {})
        res = await self._request("tools/list", {})
        self.tools = res.get("tools", []) if isinstance(res, dict) else []
        self.error = None
        return self.tools

    async def _notify(self, method: str, params: dict):
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self.proc.stdin.write(msg.encode())
        await self.proc.stdin.drain()

    async def _request(self, method: str, params: dict, timeout: float = 20.0):
        async with self._lock:
            if self.proc is None or self.proc.returncode is not None:
                raise RuntimeError("MCP stdio process not running")
            self._id += 1
            req_id = self._id
            msg = json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            ) + "\n"
            self.proc.stdin.write(msg.encode())
            await self.proc.stdin.drain()
            deadline = asyncio.get_event_loop().time() + timeout
            while True:
                rem = deadline - asyncio.get_event_loop().time()
                if rem <= 0:
                    raise asyncio.TimeoutError(f"MCP {method} timeout")
                raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=rem)
                if not raw:
                    raise RuntimeError("MCP stdio closed unexpectedly")
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if data.get("id") == req_id:
                    if "error" in data:
                        raise RuntimeError(str(data["error"]))
                    return data.get("result")

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        res = await self._request("tools/call", {"name": tool_name, "arguments": arguments})
        return _format_mcp_result(res)

    async def close(self):
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=3)
            except Exception:
                self.proc.kill()
        self.proc = None


class HttpMCPClient:
    """Connects to an MCP server over Streamable HTTP JSON-RPC 2.0."""

    def __init__(self, name: str, url: str, headers: dict | None = None):
        self.name = name
        self.url = url.strip()
        self.headers = headers or {}
        self.session_id: str | None = None
        self._id = 0
        self.tools: list[dict] = []
        self.error: str | None = None

    async def _post(self, payload: dict, timeout: float = 20.0):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        async with aiohttp.ClientSession() as http:
            async with http.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as res:
                sid = res.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                if res.status >= 400:
                    raise RuntimeError(f"HTTP {res.status}: {(await res.text())[:160]}")
                ct = res.headers.get("Content-Type", "")
                text = await res.text()
                if "text/event-stream" in ct:
                    for line in text.splitlines():
                        if line.startswith("data:"):
                            chunk = line[5:].strip()
                            if chunk and chunk != "[DONE]":
                                parsed = json.loads(chunk)
                                if "result" in parsed or "error" in parsed:
                                    if "error" in parsed:
                                        raise RuntimeError(str(parsed["error"]))
                                    return parsed.get("result")
                    return {}
                if not text.strip():
                    return {}
                data = json.loads(text)
                if "error" in data:
                    raise RuntimeError(str(data["error"]))
                return data.get("result")

    async def connect(self):
        self._id += 1
        await self._post(
            {
                "jsonrpc": "2.0",
                "id": self._id,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "guest-chat-live", "version": "1.0"},
                },
            }
        )
        try:
            await self._post(
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
            )
        except Exception:
            pass
        self._id += 1
        res = await self._post(
            {"jsonrpc": "2.0", "id": self._id, "method": "tools/list", "params": {}}
        )
        self.tools = res.get("tools", []) if isinstance(res, dict) else []
        self.error = None
        return self.tools

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        self._id += 1
        res = await self._post(
            {
                "jsonrpc": "2.0",
                "id": self._id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            },
            timeout=30.0,
        )
        return _format_mcp_result(res)

    async def close(self):
        return None


def _format_mcp_result(res) -> str:
    if not isinstance(res, dict):
        return str(res)
    content = res.get("content")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item))
        return "\n".join(parts)[:3000]
    return json.dumps(res)[:3000]


class ToolRegistry:
    """Manages built-in tools + connected external MCP servers."""

    def __init__(self, relay=None, config_path: Path = MCP_CONFIG):
        self.relay = relay
        self.config_path = config_path
        self.configs: dict[str, dict] = {}
        self.clients: dict[str, StdioMCPClient | HttpMCPClient] = {}
        self._load_configs()

    def _load_configs(self):
        if not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text())
            if isinstance(data, dict):
                self.configs = data
        except Exception:
            self.configs = {}

    def _save_configs(self):
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.configs, indent=2) + "\n")

    async def start(self):
        for name, cfg in list(self.configs.items()):
            await self._connect_one(name, cfg)

    async def stop(self):
        for client in list(self.clients.values()):
            try:
                await client.close()
            except Exception:
                pass
        self.clients.clear()

    async def _connect_one(self, name: str, cfg: dict):
        old = self.clients.pop(name, None)
        if old:
            await old.close()
        transport = cfg.get("transport", "http" if cfg.get("url") else "stdio")
        if transport == "http":
            client = HttpMCPClient(name, cfg["url"], cfg.get("headers"))
        else:
            client = StdioMCPClient(name, cfg["command"], cfg.get("args", []), cfg.get("env"))
        try:
            await client.connect()
        except Exception as exc:
            client.error = f"{type(exc).__name__}: {str(exc)[:140]}"
        self.clients[name] = client
        return client

    async def add_server(self, name: str, cfg: dict) -> dict:
        clean_name = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
        if not clean_name:
            raise ValueError("Server name required")
        self.configs[clean_name] = cfg
        self._save_configs()
        client = await self._connect_one(clean_name, cfg)
        return {
            "name": clean_name,
            "connected": client.error is None,
            "error": client.error,
            "tools": [t.get("name") for t in client.tools],
        }

    async def remove_server(self, name: str) -> bool:
        removed = self.configs.pop(name, None) is not None
        self._save_configs()
        client = self.clients.pop(name, None)
        if client:
            await client.close()
        return removed or client is not None

    def openai_tools(self) -> list[dict]:
        """Return all built-in + MCP tools in OpenAI function-calling schema."""
        tools = list(BUILTIN_SCHEMAS)
        for srv_name, client in self.clients.items():
            for t in client.tools:
                tname = t.get("name")
                if not tname:
                    continue
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"mcp__{srv_name}__{tname}",
                            "description": f"[MCP:{srv_name}] {t.get('description', '')}".strip(),
                            "parameters": t.get("inputSchema")
                            or {"type": "object", "properties": {}},
                        },
                    }
                )
        return tools

    def describe(self) -> dict:
        servers = []
        for name, cfg in self.configs.items():
            client = self.clients.get(name)
            servers.append(
                {
                    "name": name,
                    "transport": cfg.get("transport", "http" if cfg.get("url") else "stdio"),
                    "target": cfg.get("url") or f"{cfg.get('command', '')} {' '.join(cfg.get('args', []))}".strip(),
                    "connected": bool(client and client.error is None),
                    "error": client.error if client else "not connected",
                    "tools": [t.get("name") for t in (client.tools if client else [])],
                }
            )
        return {
            "builtin_tools": [t["function"]["name"] for t in BUILTIN_SCHEMAS],
            "mcp_servers": servers,
            "total_tools": len(self.openai_tools()),
        }

    async def execute(self, name: str, arguments: dict) -> str:
        if name == "web_search":
            return await _tool_web_search(arguments)
        if name == "fetch_url":
            return await _tool_fetch_url(arguments)
        if name == "calculate":
            return await _tool_calculate(arguments)
        if name == "get_time":
            return await _tool_get_time(arguments)
        if name == "relay_status":
            if not self.relay:
                return "Relay unavailable."
            live = self.relay.pool.verified_live()
            return json.dumps(
                {
                    "total_endpoints": len(self.relay.pool.specs),
                    "verified_live": len(live),
                    "top_live": [
                        {"name": s.name, "kind": s.kind, "model": s.model}
                        for s in live[:10]
                    ],
                },
                indent=1,
            )
        if name.startswith("mcp__"):
            parts = name.split("__", 2)
            if len(parts) == 3:
                srv_name, tool_name = parts[1], parts[2]
                client = self.clients.get(srv_name)
                if not client:
                    return f"Error: MCP server '{srv_name}' not connected"
                try:
                    return await client.call_tool(tool_name, arguments)
                except Exception as exc:
                    return f"MCP tool error: {type(exc).__name__}: {str(exc)[:180]}"
        return f"Error: unknown tool '{name}'"


# ---- Prompt-based tool-call fallback for browser/non-native models ----

TOOL_JSON_RE = re.compile(
    r"```(?:json)?\s*(\{[\s\S]*?\"tool_call\"[\s\S]*?\})\s*```|(\{\s*\"tool_call\"\s*:[\s\S]*?\}\s*\})",
    re.IGNORECASE,
)


def augment_prompt_with_tools(prompt: str, tools: list[dict]) -> str:
    """Inject tool instructions so even browser-only chats can emit tool calls."""
    if not tools:
        return prompt
    specs = []
    for t in tools[:20]:
        fn = t.get("function", {})
        specs.append(
            f"- {fn.get('name')}: {fn.get('description', '')} "
            f"params={json.dumps(fn.get('parameters', {}))}"
        )
    header = (
        "You have access to these tools:\n"
        + "\n".join(specs)
        + '\n\nIf you need to call a tool, reply ONLY with JSON in this exact format:\n'
        '{"tool_call": {"name": "<tool_name>", "arguments": { ... }}}\n'
        "Otherwise answer the user directly in plain text.\n\n"
    )
    return header + prompt


def parse_prompt_tool_calls(text: str, valid_names: set[str]) -> list[dict] | None:
    """Extract an OpenAI-formatted tool_calls list if the model emitted tool_call JSON."""
    if not text or "tool_call" not in text:
        return None
    match = TOOL_JSON_RE.search(text)
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    tc = parsed.get("tool_call")
    if not isinstance(tc, dict):
        return None
    name = str(tc.get("name", "")).strip()
    if valid_names and name not in valid_names:
        return None
    args = tc.get("arguments") or {}
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args)
    return [
        {
            "id": "call_" + uuid.uuid4().hex[:12],
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }
    ]


# ---- Agentic tool-calling loop for the local chat UI ----


async def run_tool_chat(
    relay,
    registry: ToolRegistry,
    session_id: str,
    message: str,
    *,
    max_turns: int = 5,
) -> dict:
    """Run think -> tool -> observe loop using built-in + connected MCP tools."""
    tools = registry.openai_tools()
    valid_names = {t["function"]["name"] for t in tools}
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to tools. "
                "Use tools whenever current facts, web pages, exact math, time, "
                "or MCP server capabilities are needed. Keep final answers clear and concise."
            ),
        },
        {"role": "user", "content": message},
    ]
    trace = []
    last_site = None
    attempts = []

    for _ in range(max_turns):
        flat = "\n".join(
            f"{m['role'].title()}: {m.get('content', '')}" for m in messages if m.get("content")
        )
        res = await relay.chat_auto(
            session_id,
            augment_prompt_with_tools(flat, tools),
            messages=messages,
            tools=tools,
        )
        attempts.extend(res.get("attempts", []))
        if res.get("status") != "ok":
            return {
                "status": res.get("status", "all_failed"),
                "attempts": attempts,
                "tool_trace": trace,
            }
        last_site = res.get("site")
        reply = res.get("reply") or ""
        tool_calls = res.get("tool_calls") or parse_prompt_tool_calls(reply, valid_names)
        if not tool_calls:
            return {
                "status": "ok",
                "reply": reply,
                "site": last_site,
                "attempts": attempts,
                "tool_trace": trace,
            }
        messages.append(
            {"role": "assistant", "content": reply, "tool_calls": tool_calls}
        )
        for call in tool_calls:
            fn = call.get("function") or {}
            tname = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except Exception:
                args = {}
            output = await registry.execute(tname, args)
            trace.append(
                {
                    "name": tname,
                    "arguments": args,
                    "result": output[:600],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", "call_0"),
                    "name": tname,
                    "content": output,
                }
            )

    return {
        "status": "ok",
        "reply": messages[-1].get("content", "Reached maximum tool turns."),
        "site": last_site or "tools",
        "attempts": attempts,
        "tool_trace": trace,
    }


# ---- Our relay exposed AS an MCP Server (POST /mcp, JSON-RPC 2.0) ----

SERVER_MCP_TOOLS = [
    {
        "name": "ask_llm",
        "description": "Ask the Guest Chat Live anonymous LLM pool a question (route or best-of-N fanout).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Question or instruction for the LLM"},
                "mode": {"type": "string", "enum": ["route", "fanout"], "default": "route"},
                "n": {"type": "integer", "description": "Fanout count (1-20)", "default": 5},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "relay_endpoints",
        "description": "List verified-live endpoints currently available in the Guest Chat Live pool.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "web_search",
        "description": "Search the public web through the relay.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
]


async def handle_mcp_server_rpc(body: dict, relay, registry: ToolRegistry) -> dict:
    """Handle a single JSON-RPC 2.0 request for our built-in /mcp server."""
    req_id = body.get("id")
    method = body.get("method", "")
    params = body.get("params") or {}

    def ok(result):
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code, message):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return ok(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "guest-chat-live", "version": "1.0.0"},
            }
        )
    if method == "notifications/initialized":
        return ok({})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": SERVER_MCP_TOOLS})
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        if name == "ask_llm":
            prompt = str(args.get("prompt", "")).strip()
            if not prompt:
                return err(-32602, "prompt is required")
            mode = args.get("mode", "route")
            n = max(1, min(20, int(args.get("n", 5))))
            sid = "mcp-" + uuid.uuid4().hex[:8]
            res = (
                await relay.chat_fanout(sid, prompt, size=n)
                if mode == "fanout"
                else await relay.chat_auto(sid, prompt)
            )
            if res.get("status") != "ok":
                return ok(
                    {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Relay failed: {res.get('status')}"}],
                    }
                )
            return ok(
                {
                    "content": [
                        {
                            "type": "text",
                            "text": f"[via {res.get('site')}]\n{res.get('reply', '')}",
                        }
                    ]
                }
            )
        if name == "relay_endpoints":
            limit = max(1, min(100, int(args.get("limit", 20))))
            live = relay.pool.verified_live()[:limit]
            payload = [
                {"name": s.name, "kind": s.kind, "model": s.model, "url": s.url}
                for s in live
            ]
            return ok({"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]})
        if name == "web_search":
            out = await _tool_web_search(args)
            return ok({"content": [{"type": "text", "text": out}]})
        return err(-32601, f"Unknown tool: {name}")
    return err(-32601, f"Method not found: {method}")
