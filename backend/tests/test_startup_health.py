from __future__ import annotations

import asyncio
from types import SimpleNamespace

from backend import main as main_module
from backend.health import ComponentHealth


class _FakeIngestion:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class _FakeWatchdog:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


class _FakeInference:
    def __init__(self) -> None:
        self.supervisor = SimpleNamespace(stop=lambda: setattr(self, "supervisor_stopped", True))
        self.supervisor_stopped = False
        self.warmed = 0
        self.setup = 0

    def ensure_running(self) -> None:
        self.warmed += 1

    async def ensure_setup_started(self) -> None:
        self.setup += 1


class _FakeConn:
    def execute(self, *args, **kwargs):
        return SimpleNamespace(fetchone=lambda: (0,))

    def close(self) -> None:
        pass


def test_lifespan_logs_and_records_storage_failure(monkeypatch):
    health = ComponentHealth()
    ingestion = _FakeIngestion()
    watchdog = _FakeWatchdog()
    inference = _FakeInference()

    def fail_health(*args, **kwargs):
        raise RuntimeError("lance broken")

    monkeypatch.setattr(main_module, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(main_module, "get_component_health", lambda: health)
    monkeypatch.setattr(main_module, "get_connection", lambda *a, **k: _FakeConn())
    monkeypatch.setattr(main_module, "init_sqlite", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "init_lancedb", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "ensure_chunks_table_healthy", fail_health)
    monkeypatch.setattr(main_module, "recreate_chunks_table", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "open_chunks_table", lambda *a, **k: SimpleNamespace(count_rows=lambda: 0))
    monkeypatch.setattr(main_module, "reset_inventory_for_reindex", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "init_duckdb", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "reconcile_tabular_catalog", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "get_setting", lambda *a, **k: 2)
    monkeypatch.setattr(main_module, "set_setting", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "FORCE_ONBOARDING_ON_LAUNCH", False)
    monkeypatch.setattr(main_module, "get_ingestion_manager", lambda: ingestion)
    monkeypatch.setattr(main_module, "get_spillover_watchdog", lambda: watchdog)
    monkeypatch.setattr(main_module, "get_inference_manager", lambda: inference)

    async def run() -> ComponentHealth:
        async with main_module.lifespan(main_module.app):
            for _ in range(200):
                snap = health.snapshot()
                if "inference.warmup" in snap and "inference.setup" in snap:
                    break
                await asyncio.sleep(0.01)
        return health

    health = asyncio.run(run())
    snapshot = health.snapshot()

    assert snapshot["storage.chunks"]["ok"] is False
    assert "lance broken" in snapshot["storage.chunks"]["error"]
    assert snapshot["storage.chunk_migration"]["ok"] is True
    assert snapshot["storage.tabular_catalog"]["ok"] is True
    assert snapshot["ingestion.manager"]["ok"] is True
    assert snapshot["watchdog"]["ok"] is True
    assert snapshot["inference.warmup"]["ok"] is True
    assert snapshot["inference.setup"]["ok"] is True
    assert ingestion.started and ingestion.stopped
    assert watchdog.started and watchdog.stopped
    assert inference.supervisor_stopped


def test_startup_failure_in_ingestion_and_watchdog_is_recorded(monkeypatch):
    health = ComponentHealth()
    inference = _FakeInference()

    class _BrokenIngestion:
        def start(self) -> None:
            raise RuntimeError("watcher exploded")

        def stop(self) -> None:
            pass

    class _BrokenWatchdog:
        def start(self) -> None:
            raise RuntimeError("watchdog exploded")

        async def stop(self) -> None:
            pass

    def fail_health(*args, **kwargs):
        return True

    monkeypatch.setattr(main_module, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(main_module, "get_component_health", lambda: health)
    monkeypatch.setattr(main_module, "get_connection", lambda *a, **k: _FakeConn())
    monkeypatch.setattr(main_module, "init_sqlite", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "init_lancedb", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "ensure_chunks_table_healthy", fail_health)
    monkeypatch.setattr(main_module, "recreate_chunks_table", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "open_chunks_table", lambda *a, **k: SimpleNamespace(count_rows=lambda: 0))
    monkeypatch.setattr(main_module, "reset_inventory_for_reindex", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "init_duckdb", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "reconcile_tabular_catalog", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "get_setting", lambda *a, **k: 2)
    monkeypatch.setattr(main_module, "set_setting", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "FORCE_ONBOARDING_ON_LAUNCH", False)
    monkeypatch.setattr(main_module, "get_ingestion_manager", lambda: _BrokenIngestion())
    monkeypatch.setattr(main_module, "get_spillover_watchdog", lambda: _BrokenWatchdog())
    monkeypatch.setattr(main_module, "get_inference_manager", lambda: inference)

    async def run() -> None:
        async with main_module.lifespan(main_module.app):
            await asyncio.sleep(0.02)

    asyncio.run(run())
    snapshot = health.snapshot()
    assert snapshot["ingestion.manager"]["ok"] is False
    assert "watcher exploded" in snapshot["ingestion.manager"]["error"]
    assert snapshot["watchdog"]["ok"] is False
    assert "watchdog exploded" in snapshot["watchdog"]["error"]


def test_diagnostics_includes_component_health(monkeypatch):
    from backend.api import system as system_api
    from backend.hardware import probe
    from backend.ingestion import embeddings, manager as ingestion_manager
    from backend.rag import retriever as retriever_module

    health = ComponentHealth()
    health.record_failure("storage.chunks", "broken")

    class _BadConn:
        def execute(self, *args, **kwargs):
            raise RuntimeError("no db")

        def close(self) -> None:
            pass

    fake_mgr = SimpleNamespace(
        status=lambda: {},
        progress=lambda: {},
        watcher=SimpleNamespace(jobs=SimpleNamespace(stats=lambda: {})),
    )
    monkeypatch.setattr(system_api, "get_component_health", lambda: health)
    monkeypatch.setattr(system_api, "get_inference_manager", lambda: SimpleNamespace(status=lambda: {}))
    monkeypatch.setattr(system_api, "get_connection", lambda: _BadConn())
    monkeypatch.setattr(ingestion_manager, "get_ingestion_manager", lambda: fake_mgr)
    monkeypatch.setattr(probe, "probe_hardware", lambda: (_ for _ in ()).throw(RuntimeError("no gpu")))
    monkeypatch.setattr(embeddings, "embedding_status", lambda: {})
    monkeypatch.setattr(retriever_module, "reranker_status", lambda: {})

    result = system_api._build_diagnostics()
    assert result["health"]["storage.chunks"]["ok"] is False
    assert result["health"]["storage.chunks"]["error"] == "broken"
