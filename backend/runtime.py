from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

from backend.config import FORCE_ONBOARDING_ON_LAUNCH
from backend.health import ComponentHealth, get_component_health
from backend.storage.duckdb_store import init_duckdb
from backend.storage.lancedb_store import (
    ensure_chunks_table_healthy,
    init_lancedb,
    open_chunks_table,
)
from backend.storage.sqlite_store import (
    get_connection,
    get_setting,
    init_sqlite,
    reset_inventory_for_reindex,
    set_setting,
)
from backend.storage.tabular_catalog import reconcile_tabular_catalog

logger = logging.getLogger(__name__)


def _planned_chat_model_missing() -> bool:
    try:
        from backend.hardware.planner import cached_hardware_plan

        llm = (cached_hardware_plan() or {}).get("llm") or {}
        filename = str(llm.get("filename") or "")
        return bool(filename and not llm.get("local_path"))
    except Exception:
        logger.exception("Could not check planned chat model availability")
        return False


class CancelRegistry:
    """Bounded, expiring registry of cancelled chat request ids."""

    def __init__(
        self,
        *,
        max_size: int = 1024,
        ttl_seconds: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_size = max(1, int(max_size))
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, float] = OrderedDict()

    def _prune_locked(self) -> None:
        now = self._clock()
        expired = [key for key, expires_at in self._entries.items() if expires_at <= now]
        for key in expired:
            self._entries.pop(key, None)

    def add(self, request_id: str) -> None:
        key = str(request_id)
        if not key:
            return
        with self._lock:
            self._prune_locked()
            self._entries[key] = self._clock() + self._ttl_seconds
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def discard(self, request_id: str) -> None:
        with self._lock:
            self._entries.pop(str(request_id), None)

    def is_cancelled(self, request_id: str) -> bool:
        key = str(request_id)
        with self._lock:
            self._prune_locked()
            return key in self._entries

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def prune(self) -> None:
        with self._lock:
            self._prune_locked()

    def __len__(self) -> int:
        with self._lock:
            self._prune_locked()
            return len(self._entries)


class AppRuntime:
    """Owns process-level services and their start/stop ordering."""

    def __init__(
        self,
        *,
        component_health: ComponentHealth | None = None,
        cancel_registry: CancelRegistry | None = None,
        ingestion_manager: Any = None,
        inference_manager: Any = None,
        watchdog: Any = None,
    ) -> None:
        self.component_health = component_health if component_health is not None else get_component_health()
        self.cancel_registry = cancel_registry if cancel_registry is not None else CancelRegistry()
        self._lock = threading.RLock()
        self._ingestion_manager = ingestion_manager
        self._inference_manager = inference_manager
        self._watchdog = watchdog
        self._started = False

    @property
    def ingestion_manager(self):
        with self._lock:
            if self._ingestion_manager is None:
                from backend.ingestion.manager import IngestionManager

                self._ingestion_manager = IngestionManager()
            return self._ingestion_manager

    @property
    def inference_manager(self):
        with self._lock:
            if self._inference_manager is None:
                from backend.inference.manager import InferenceManager

                self._inference_manager = InferenceManager()
            return self._inference_manager

    @property
    def watchdog(self):
        with self._lock:
            if self._watchdog is None:
                from backend.hardware.watchdog import SpilloverWatchdog

                self._watchdog = SpilloverWatchdog()
            return self._watchdog

    def prepare_storage(self) -> None:
        health = self.component_health
        try:
            init_sqlite()
            init_duckdb()
            init_lancedb()
            health.record_ok("storage.migrations")
        except Exception as exc:
            health.record_failure("storage.migrations", exc, fatal=True)
            logger.exception("Storage migrations failed")
            raise

        try:
            if not ensure_chunks_table_healthy():
                logger.warning("Chunk table was rebuilt; scheduling full reindex")
                reset_inventory_for_reindex()
            else:
                conn = get_connection()
                try:
                    indexed = int(conn.execute("SELECT COUNT(*) FROM file_inventory WHERE ingestion_status IN ('indexed','warning')").fetchone()[0] or 0)
                finally:
                    conn.close()
                if indexed > 0:
                    try:
                        chunk_count = int(open_chunks_table().count_rows())
                    except Exception as exc:
                        logger.debug("Could not count chunk rows during health check: %s", exc)
                        chunk_count = -1
                    if chunk_count == 0:
                        logger.warning("Chunk table is empty despite indexed files; scheduling reindex")
                        reset_inventory_for_reindex()
            health.record_ok("storage.chunks")
        except Exception as exc:
            health.record_failure("storage.chunks", exc)
            logger.exception("Chunk table health check failed")

        try:
            reconcile_tabular_catalog()
            health.record_ok("storage.tabular_catalog")
        except Exception as exc:
            health.record_failure("storage.tabular_catalog", exc)
            logger.exception("Tabular catalog reconciliation failed")

        if FORCE_ONBOARDING_ON_LAUNCH:
            conn = get_connection()
            try:
                set_setting(conn, "onboarding_complete", False)
            finally:
                conn.close()
        else:
            conn = get_connection()
            try:
                if get_setting(conn, "onboarding_complete", False) and _planned_chat_model_missing():
                    set_setting(conn, "onboarding_complete", False)
                    logger.warning("Planned chat model file is missing; returning to model setup")
            finally:
                conn.close()

    async def start(self) -> None:
        with self._lock:
            if self._started:
                return
        logger.info("Starting backend runtime")
        self.prepare_storage()

        try:
            self.ingestion_manager.start()
            self.component_health.record_ok("ingestion.manager")
        except Exception as exc:
            self.component_health.record_failure("ingestion.manager", exc)
            logger.exception("Failed to start ingestion manager")

        try:
            self.watchdog.start()
            self.component_health.record_ok("watchdog")
        except Exception as exc:
            self.component_health.record_failure("watchdog", exc)
            logger.exception("Failed to start spillover watchdog")

        with self._lock:
            self._started = True

    async def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            watchdog = self._watchdog
            ingestion = self._ingestion_manager
            inference = self._inference_manager
            self._started = False

        if watchdog is not None:
            try:
                await watchdog.stop()
            except Exception:
                logger.exception("Failed to stop spillover watchdog")
        if ingestion is not None:
            try:
                ingestion.stop()
            except Exception:
                logger.exception("Failed to stop ingestion manager")
        if inference is not None:
            try:
                inference.supervisor.stop()
            except Exception:
                logger.exception("Failed to stop inference supervisor")
        logger.info("MyFileCabiNet backend stopped")


_RUNTIME: AppRuntime | None = None
_FALLBACK_CANCEL_REGISTRY = CancelRegistry()


def current_runtime() -> AppRuntime | None:
    return _RUNTIME


def set_runtime(runtime: AppRuntime | None) -> AppRuntime | None:
    global _RUNTIME
    previous = _RUNTIME
    _RUNTIME = runtime
    return previous


def get_cancel_registry() -> CancelRegistry:
    runtime = _RUNTIME
    if runtime is not None:
        return runtime.cancel_registry
    return _FALLBACK_CANCEL_REGISTRY
