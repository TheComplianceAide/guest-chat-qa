"""OpenAI-compatible API surface over the guest-chat relay."""

import time
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: str = ""


class CompletionRequest(BaseModel):
    model: str = "guest-auto"
    messages: list[Message]
    stream: bool = False
    fanout: int = Field(default=10, ge=1, le=50)


def transcript(messages) -> str:
    """Render the conversation as one prompt the guest chats can answer."""
    turns = [m for m in messages if m.content.strip()]
    if len(turns) == 1:
        return turns[0].content.strip()
    lines = []
    for m in turns:
        label = "User" if m.role == "user" else "Assistant"
        lines.append(f"{label}: {m.content.strip()}")
    lines.append("Assistant:")
    return "\n".join(lines)


def completion_payload(model: str, reply: str, seconds: float, site: str):
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": f"guest-relay:{site}",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(reply) // 4,
            "completion_tokens": len(reply) // 4,
            "total_tokens": len(reply) // 2,
        },
        "guest_relay": {"seconds": seconds},
    }


def chunk_payload(model: str, text: str, finish=None):
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": text} if text else {},
                "finish_reason": finish,
            }
        ],
    }


def sse(data) -> str:
    import json

    return f"data: {json.dumps(data)}\n\n"
