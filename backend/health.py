from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

_MAX_ERROR_CHARS = 1000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ComponentHealth:
    """Thread-safe record of component degradation surfaced in diagnostics."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._components: dict[str, dict[str, Any]] = {}

    def record_ok(self, component: str) -> None:
        with self._lock:
            self._components[str(component)] = {
                "ok": True,
                "error": None,
                "fatal": False,
                "updated_at": _utc_now(),
            }

    def record_failure(self, component: str, error: str | BaseException, *, fatal: bool = False) -> None:
        message = str(error) if error is not None else "unknown error"
        if len(message) > _MAX_ERROR_CHARS:
            message = message[:_MAX_ERROR_CHARS] + "..."
        with self._lock:
            self._components[str(component)] = {
                "ok": False,
                "error": message,
                "fatal": bool(fatal),
                "updated_at": _utc_now(),
            }

    def clear(self, component: str | None = None) -> None:
        with self._lock:
            if component is None:
                self._components.clear()
            else:
                self._components.pop(str(component), None)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {name: dict(entry) for name, entry in self._components.items()}

    def is_healthy(self, component: str | None = None) -> bool:
        with self._lock:
            if component is not None:
                entry = self._components.get(str(component))
                return True if entry is None else bool(entry["ok"])
            return all(bool(entry["ok"]) for entry in self._components.values())

    def failures(self) -> list[str]:
        with self._lock:
            return [name for name, entry in self._components.items() if not entry["ok"]]


_HEALTH = ComponentHealth()


def get_component_health() -> ComponentHealth:
    return _HEALTH
