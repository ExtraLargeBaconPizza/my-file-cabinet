from __future__ import annotations

import asyncio
from types import SimpleNamespace

from backend.health import ComponentHealth
from backend.runtime import AppRuntime, set_runtime


def _fakes(order: list[str], *, bad_ingestion_start: bool = False, bad_watchdog_start: bool = False, bad_watchdog_stop: bool = False, bad_ingestion_stop: bool = False):
    class Ingestion:
        def start(self):
            if bad_ingestion_start:
                raise RuntimeError("ingestion start boom")
            order.append("ingestion.start")

        def stop(self):
            if bad_ingestion_stop:
                raise RuntimeError("ingestion stop boom")
            order.append("ingestion.stop")

    class Watchdog:
        def start(self):
            if bad_watchdog_start:
                raise RuntimeError("watchdog start boom")
            order.append("watchdog.start")

        async def stop(self):
            if bad_watchdog_stop:
                raise RuntimeError("watchdog stop boom")
            order.append("watchdog.stop")

    class Supervisor:
        def stop(self):
            order.append("inference.stop")

    class Inference:
        def __init__(self):
            self.supervisor = Supervisor()

    return Ingestion(), Inference(), Watchdog()


def test_runtime_start_stop_order_and_health():
    order: list[str] = []
    ingestion, inference, watchdog = _fakes(order)
    health = ComponentHealth()
    runtime = AppRuntime(
        component_health=health,
        ingestion_manager=ingestion,
        inference_manager=inference,
        watchdog=watchdog,
    )
    runtime.prepare_storage = lambda: order.append("storage.prepare")

    asyncio.run(runtime.start())
    assert order == ["storage.prepare", "ingestion.start", "watchdog.start"]
    snapshot = health.snapshot()
    assert snapshot["ingestion.manager"]["ok"] is True
    assert snapshot["watchdog"]["ok"] is True

    asyncio.run(runtime.stop())
    assert order == ["storage.prepare", "ingestion.start", "watchdog.start", "watchdog.stop", "ingestion.stop", "inference.stop"]


def test_runtime_start_and_stop_are_idempotent():
    order: list[str] = []
    ingestion, inference, watchdog = _fakes(order)
    runtime = AppRuntime(ingestion_manager=ingestion, inference_manager=inference, watchdog=watchdog)
    runtime.prepare_storage = lambda: order.append("storage.prepare")

    asyncio.run(runtime.start())
    asyncio.run(runtime.start())
    assert order == ["storage.prepare", "ingestion.start", "watchdog.start"]

    asyncio.run(runtime.stop())
    asyncio.run(runtime.stop())
    assert order == ["storage.prepare", "ingestion.start", "watchdog.start", "watchdog.stop", "ingestion.stop", "inference.stop"]


def test_runtime_records_start_failures_and_stop_continues():
    order: list[str] = []
    ingestion, inference, watchdog = _fakes(
        order,
        bad_ingestion_start=True,
        bad_watchdog_start=True,
        bad_watchdog_stop=True,
        bad_ingestion_stop=True,
    )
    health = ComponentHealth()
    runtime = AppRuntime(
        component_health=health,
        ingestion_manager=ingestion,
        inference_manager=inference,
        watchdog=watchdog,
    )
    runtime.prepare_storage = lambda: order.append("storage.prepare")

    asyncio.run(runtime.start())
    snapshot = health.snapshot()
    assert snapshot["ingestion.manager"]["ok"] is False
    assert "ingestion start boom" in snapshot["ingestion.manager"]["error"]
    assert snapshot["watchdog"]["ok"] is False
    assert "watchdog start boom" in snapshot["watchdog"]["error"]

    asyncio.run(runtime.stop())
    assert order == ["storage.prepare", "inference.stop"]


def test_module_accessors_return_runtime_managers_when_installed():
    from backend.hardware import watchdog as watchdog_module
    from backend.inference import manager as inference_manager
    from backend.ingestion import manager as ingestion_manager

    ingestion = object()
    inference = object()
    watchdog = object()
    runtime = AppRuntime(
        ingestion_manager=ingestion,
        inference_manager=inference,
        watchdog=watchdog,
    )
    previous = set_runtime(runtime)
    try:
        assert ingestion_manager.get_ingestion_manager() is ingestion
        assert inference_manager.get_inference_manager() is inference
        assert watchdog_module.get_spillover_watchdog() is watchdog
    finally:
        set_runtime(previous)


def test_module_accessors_fall_back_to_module_singletons(monkeypatch):
    from backend import runtime as runtime_module
    from backend.hardware import watchdog as watchdog_module
    from backend.inference import manager as inference_manager
    from backend.ingestion import manager as ingestion_manager

    monkeypatch.setattr(runtime_module, "current_runtime", lambda: None)
    ingestion_sentinel = object()
    inference_sentinel = object()
    watchdog_sentinel = object()
    monkeypatch.setattr(ingestion_manager, "_MANAGER", ingestion_sentinel)
    monkeypatch.setattr(inference_manager, "_MANAGER", inference_sentinel)
    monkeypatch.setattr(watchdog_module, "_WATCHDOG", watchdog_sentinel)

    assert ingestion_manager.get_ingestion_manager() is ingestion_sentinel
    assert inference_manager.get_inference_manager() is inference_sentinel
    assert watchdog_module.get_spillover_watchdog() is watchdog_sentinel


def test_create_app_accepts_injected_runtime():
    from backend import main as main_module

    runtime = AppRuntime()
    app = main_module.create_app(runtime)
    assert app.state.runtime is runtime


def test_planned_chat_model_missing_detects_absent_file(monkeypatch):
    from backend import runtime as runtime_module
    from backend.hardware import planner

    monkeypatch.setattr(planner, "cached_hardware_plan", lambda: {"llm": {"filename": "planned.gguf", "local_path": None}})
    assert runtime_module._planned_chat_model_missing() is True
    monkeypatch.setattr(planner, "cached_hardware_plan", lambda: {"llm": {"filename": "planned.gguf", "local_path": "C:/models/planned.gguf"}})
    assert runtime_module._planned_chat_model_missing() is False


def test_prepare_storage_keeps_onboarding_complete_when_model_installed(monkeypatch):
    from backend import runtime as runtime_module

    class _Conn:
        def execute(self, *args, **kwargs):
            return SimpleNamespace(fetchone=lambda: (0,))

        def close(self) -> None:
            pass

    settings = {"onboarding_complete": True}
    monkeypatch.setattr(runtime_module, "init_sqlite", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "init_duckdb", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "init_lancedb", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "ensure_chunks_table_healthy", lambda *a, **k: True)
    monkeypatch.setattr(runtime_module, "reconcile_tabular_catalog", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "get_connection", lambda *a, **k: _Conn())
    monkeypatch.setattr(runtime_module, "get_setting", lambda conn, key, default=None: settings.get(key, default))
    monkeypatch.setattr(runtime_module, "set_setting", lambda conn, key, value: settings.__setitem__(key, value))

    runtime = runtime_module.AppRuntime(component_health=ComponentHealth())

    monkeypatch.setattr(runtime_module, "_planned_chat_model_missing", lambda: False)
    runtime.prepare_storage()
    assert settings["onboarding_complete"] is True

    monkeypatch.setattr(runtime_module, "_planned_chat_model_missing", lambda: True)
    runtime.prepare_storage()
    assert settings["onboarding_complete"] is False
