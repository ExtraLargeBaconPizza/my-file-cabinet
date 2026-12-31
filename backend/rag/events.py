from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EVENT_NAMES = frozenset(
    {
        "route",
        "scope",
        "status",
        "thinking",
        "token",
        "citations",
        "retrieval",
        "verification",
        "confidence",
        "sql",
        "sql_attempt",
        "sql_diagnostics",
        "sql_result",
        "done",
    }
)


@dataclass(frozen=True)
class RagEvent:
    """A typed chat SSE event with an explicit name and payload."""

    name: str
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in EVENT_NAMES:
            raise ValueError(f"Unknown RAG event: {self.name!r}")
        if not isinstance(self.data, dict):
            object.__setattr__(self, "data", dict(self.data))

    def to_payload(self) -> dict[str, Any]:
        return dict(self.data)

    def to_sse(self) -> str:
        from backend.rag.sse import format_sse

        return format_sse(self.name, self.data)

    def with_data(self, **updates: Any) -> "RagEvent":
        return RagEvent(self.name, {**self.data, **updates})
