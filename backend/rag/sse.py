from __future__ import annotations

import json
from typing import Any, Mapping


def format_sse(name: str, data: Mapping[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(dict(data), ensure_ascii=False, default=str)}\n\n"
