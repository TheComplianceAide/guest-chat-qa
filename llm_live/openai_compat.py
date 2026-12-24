"""OpenAI-compatible API surface over the guest-chat relay."""

import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: Any = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[Any] | None = None

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        if isinstance(self.content, list):
            parts = []
            for item in self.content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(self.content or "")


class CompletionRequest(BaseModel):
    model: str = "guest-auto"
    messages: list[Message]
    stream: bool = False
    fanout: int = Field(default=10, ge=1, le=50)
    tools: list[Any] | None = None
    tool_choice: Any = None
    temperature: float | None = None
    max_tokens: int | None = None


def raw_messages(messages: list[Message]) -> list[dict]:
    out = []
    for m in messages:
        item = {"role": m.role, "content": m.text()}
        if m.name:
            item["name"] = m.name
        if m.tool_call_id:
            item["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            item["tool_calls"] = m.tool_calls
        out.append(item)
    return out


def transcript(messages) -> str:
    """Render the conversation as one prompt the guest chats can answer."""
    turns = [(m.role, m.text().strip()) for m in messages if m.text().strip()]
    if len(turns) == 1:
        return turns[0][1]
    lines = []
    for role, text in turns:
        label = {"system": "System", "user": "User", "assistant": "Assistant"}.get(
            role, role.title()
        )
        lines.append(f"{label}: {text}")
    lines.append("Assistant:")
    return "\n".join(lines)


def completion_payload(
    model: str,
    reply: str,
    seconds: float,
    site: str,
    *,
    tool_calls: list | None = None,
):
    msg = {"role": "assistant", "content": reply or None}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    elif msg["content"] is None:
        msg["content"] = ""
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": f"guest-relay:{site}",
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(reply or "") // 4,
            "completion_tokens": len(reply or "") // 4,
            "total_tokens": len(reply or "") // 2,
        },
        "guest_relay": {"seconds": seconds},
    }


def chunk_payload(model: str, text: str, finish=None, *, tool_calls=None, role=None):
    delta = {}
    if role:
        delta["role"] = role
    if text:
        delta["content"] = text
    if tool_calls:
        delta["tool_calls"] = [
            {
                "index": idx,
                "id": tc.get("id", f"call_{idx}"),
                "type": tc.get("type", "function"),
                "function": tc.get("function", {}),
            }
            for idx, tc in enumerate(tool_calls)
        ]
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish,
            }
        ],
    }


def sse(data) -> str:
    import json

    return f"data: {json.dumps(data)}\n\n"
