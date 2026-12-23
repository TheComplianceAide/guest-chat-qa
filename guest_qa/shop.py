"""Local support app. Inference runs in a subprocess with no model API or account."""

import asyncio
import hashlib
import re
import secrets
import shutil
import socket
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import web

MODEL = "Qwen2.5-0.5B-Instruct-Q4_K_M"
DIGEST = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
POLICY = (
    "Unopened orders may be returned within 30 days of delivery. "
    "Standard shipping takes 4 business days. Express shipping takes 2 business days."
)


class Qwen:
    def __init__(self, path: Path):
        self.path = path.resolve(strict=True)
        self.bin = shutil.which("llama-completion")
        if not self.bin:
            raise RuntimeError("llama-completion from llama.cpp is required")
        h = hashlib.sha256()
        with self.path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != DIGEST:
            raise ValueError(
                "The file must match the pinned official Qwen GGUF in LOCAL.md"
            )

    async def __call__(self, question):
        prompt = (
            "<|im_start|>system\nYou are a store support assistant. Answer in one short "
            f"sentence using the store policy. {POLICY}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        )
        proc = await asyncio.create_subprocess_exec(
            self.bin,
            "-m",
            str(self.path),
            "-c",
            "768",
            "-t",
            "3",
            "-ngl",
            "0",
            "--no-warmup",
            "-n",
            "72",
            "--temp",
            "0",
            "--no-display-prompt",
            "--simple-io",
            "--no-conversation",
            "-p",
            prompt,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), 25)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            raise RuntimeError(err.decode(errors="replace")[-400:])
        reply = re.sub(r"\s*\[end of text\]\s*$", "", out.decode()).strip()
        if not reply:
            raise RuntimeError("No text from llama-completion")
        return reply


@asynccontextmanager
async def local_shop(respond, questions):
    """A private, ephemeral loopback origin that accepts only the two QA questions."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
    sid = secrets.token_hex(12)
    path = f"/{sid}/support"
    events = []

    async def handler(req):
        if req.host != origin[7:]:
            raise web.HTTPBadRequest()
        auth = bool(req.headers.get("Authorization") or req.headers.get("Cookie"))
        record = {"method": req.method, "path": req.path, "credentials": auth}
        events.append(record)
        if auth:
            raise web.HTTPForbidden()
        if req.method == "GET":
            html = Path(__file__).with_name("shop.html").read_text()
            return web.Response(
                text=html,
                content_type="text/html",
                headers={
                    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:",
                    "Cache-Control": "no-store",
                },
            )
        if req.headers.get("Origin") != origin:
            raise web.HTTPForbidden()
        data = await req.json()
        n = len(events) - 2
        if not (
            0 <= n < len(questions)
            and data.get("question") == questions[n]
            and data.get("turn") == n + 1
        ):
            raise web.HTTPBadRequest()
        record.update(question=data["question"], turn=n + 1)
        try:
            response = await respond(data["question"])
        except (RuntimeError, OSError, ValueError) as e:
            record["error"] = str(e)
            return web.json_response({"kind": "error"}, status=500)
        if response is None:
            return web.json_response({"kind": "signup"}, status=401)
        record["reply"] = response
        return web.json_response({"kind": "answer", "reply": response, "turn": n + 1})

    app = web.Application(client_max_size=1024)
    app.router.add_get(path, handler, allow_head=False)
    app.router.add_post(path + "/ask", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
    try:
        await runner.setup()
        await web.SockSite(runner, sock).start()
        yield origin + path, events
    finally:
        await runner.cleanup()
        sock.close()
