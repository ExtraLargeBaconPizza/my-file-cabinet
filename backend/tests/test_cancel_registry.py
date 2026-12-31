from __future__ import annotations

import asyncio
import inspect

from backend.health import ComponentHealth
from backend.runtime import AppRuntime, CancelRegistry, get_cancel_registry, set_runtime


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_cancel_registry_add_is_cancelled_and_discard():
    registry = CancelRegistry()
    assert registry.is_cancelled("req-1") is False
    registry.add("req-1")
    assert registry.is_cancelled("req-1") is True
    registry.discard("req-1")
    assert registry.is_cancelled("req-1") is False
    assert len(registry) == 0


def test_cancel_registry_evicts_oldest_without_clearing_live_requests():
    registry = CancelRegistry(max_size=3)
    for i in range(1, 5):
        registry.add(f"req-{i}")
    assert len(registry) == 3
    assert registry.is_cancelled("req-1") is False
    assert registry.is_cancelled("req-2") is True
    assert registry.is_cancelled("req-3") is True
    assert registry.is_cancelled("req-4") is True

    # Refreshing an existing entry moves it to the most-recent position.
    registry.add("req-2")
    registry.add("req-5")
    assert registry.is_cancelled("req-2") is True
    assert registry.is_cancelled("req-3") is False
    assert registry.is_cancelled("req-5") is True


def test_cancel_registry_expires_entries():
    clock = _FakeClock()
    registry = CancelRegistry(ttl_seconds=10.0, clock=clock)
    registry.add("req-1")
    clock.advance(5.0)
    assert registry.is_cancelled("req-1") is True
    clock.advance(6.0)
    assert registry.is_cancelled("req-1") is False
    assert len(registry) == 0


def test_runtime_cancel_registry_is_used_when_installed():
    registry = CancelRegistry()
    runtime = AppRuntime(component_health=ComponentHealth(), cancel_registry=registry)
    previous = set_runtime(runtime)
    try:
        assert get_cancel_registry() is registry
    finally:
        set_runtime(previous)
    fallback = get_cancel_registry()
    assert isinstance(fallback, CancelRegistry)
    fallback.clear()


def test_chat_cancel_endpoint_uses_runtime_registry_and_session_routes_are_sync(monkeypatch):
    from backend.api import chat as chat_api

    registry = CancelRegistry()
    monkeypatch.setattr(chat_api, "get_cancel_registry", lambda: registry)
    result = asyncio.run(chat_api.cancel_chat(chat_api.CancelChatRequest(request_id="req-9")))
    assert result == {"ok": True}
    assert registry.is_cancelled("req-9") is True

    assert not inspect.iscoroutinefunction(chat_api.chat_sessions)
    assert not inspect.iscoroutinefunction(chat_api.chat_session_detail)
    assert not inspect.iscoroutinefunction(chat_api.remove_chat_session)
