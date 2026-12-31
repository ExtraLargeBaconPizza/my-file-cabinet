from __future__ import annotations

import json
from typing import Any, Mapping

from backend.rag.events import EVENT_NAMES, RagEvent


def format_sse(name: str, data: Mapping[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(dict(data), ensure_ascii=False, default=str)}\n\n"


def parse_sse_frame(chunk: str) -> RagEvent | None:
    if not isinstance(chunk, str) or not chunk.startswith("event: "):
        return None
    head, _, payload = chunk.partition("\ndata: ")
    name = head.split("event: ", 1)[1].strip()
    if name not in EVENT_NAMES:
        return None
    text = payload.strip()
    if not text:
        return RagEvent(name, {})
    try:
        data = json.loads(text)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return RagEvent(name, data)


def coerce_event(item: RagEvent | str) -> RagEvent:
    if isinstance(item, RagEvent):
        return item
    if isinstance(item, str):
        parsed = parse_sse_frame(item)
        if parsed is not None:
            return parsed
    raise TypeError(f"Unsupported stream item: {type(item).__name__}")
