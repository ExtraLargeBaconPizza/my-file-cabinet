from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.chat import router as chat_router
from backend.api.dev import router as dev_router
from backend.api.files import router as files_router
from backend.api.ingestion import router as ingestion_router
from backend.api.system import router as system_router
from backend.config import FORCE_ONBOARDING_ON_LAUNCH
from backend.health import get_component_health
from backend.logging_config import configure_logging
from backend.hardware.watchdog import get_spillover_watchdog
from backend.ingestion.manager import get_ingestion_manager
from backend.inference.manager import get_inference_manager
from backend.storage.duckdb_store import init_duckdb
from backend.storage.tabular_catalog import reconcile_tabular_catalog
from backend.storage.lancedb_store import ensure_chunks_table_healthy, init_lancedb, open_chunks_table, recreate_chunks_table
from backend.storage.sqlite_store import get_connection, get_setting, init_sqlite, reset_inventory_for_reindex, set_setting


logger = logging.getLogger(__name__)


def _log_task_failure(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    try:
        exc = task.exception()
    except Exception:
        return
    if exc is not None:
        logger.error("Background task %s failed", task.get_name(), exc_info=exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    health = get_component_health()
    logger.info("Starting MyFileCabiNet backend")

    init_sqlite()
    init_lancedb()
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
        conn = get_connection()
        try:
            chunk_version = int(get_setting(conn, "chunk_format_version", 1) or 1)
        finally:
            conn.close()
        if chunk_version < 2:
            logger.info("Upgrading chunk format version %s -> 2; scheduling reindex", chunk_version)
            recreate_chunks_table()
            reset_inventory_for_reindex()
            conn = get_connection()
            try:
                set_setting(conn, "chunk_format_version", 2)
            finally:
                conn.close()
        health.record_ok("storage.chunk_migration")
    except Exception as exc:
        health.record_failure("storage.chunk_migration", exc)
        logger.exception("Chunk format migration failed")

    init_duckdb()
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

    try:
        get_ingestion_manager().start()
        health.record_ok("ingestion.manager")
    except Exception as exc:
        health.record_failure("ingestion.manager", exc)
        logger.exception("Failed to start ingestion manager")

    try:
        get_spillover_watchdog().start()
        health.record_ok("watchdog")
    except Exception as exc:
        health.record_failure("watchdog", exc)
        logger.exception("Failed to start spillover watchdog")

    async def _warm_local_model() -> None:
        try:
            await asyncio.to_thread(get_inference_manager().ensure_running)
            health.record_ok("inference.warmup")
        except Exception as exc:
            health.record_failure("inference.warmup", exc)
            logger.exception("Local model warm-up failed")

    async def _ensure_required_setup() -> None:
        try:
            await get_inference_manager().ensure_setup_started()
            health.record_ok("inference.setup")
        except Exception as exc:
            health.record_failure("inference.setup", exc)
            logger.exception("Model setup check failed")

    warm_task = asyncio.create_task(_warm_local_model(), name="warm-local-model")
    setup_task = asyncio.create_task(_ensure_required_setup(), name="ensure-model-setup")
    warm_task.add_done_callback(_log_task_failure)
    setup_task.add_done_callback(_log_task_failure)
    try:
        yield
    finally:
        if warm_task and not warm_task.done():
            warm_task.cancel()
            with suppress(BaseException):
                await warm_task
        if setup_task and not setup_task.done():
            setup_task.cancel()
            with suppress(BaseException):
                await setup_task
        try:
            await get_spillover_watchdog().stop()
        except Exception:
            logger.exception("Failed to stop spillover watchdog")
        try:
            get_ingestion_manager().stop()
        except Exception:
            logger.exception("Failed to stop ingestion manager")
        mgr = get_inference_manager()
        mgr.supervisor.stop()
        logger.info("MyFileCabiNet backend stopped")


def create_app() -> FastAPI:
    app = FastAPI(title="MyFileCabiNet Backend", version="0.4.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:1420", "http://127.0.0.1:1420", "tauri://localhost"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    app.include_router(system_router)
    app.include_router(ingestion_router)
    app.include_router(chat_router)
    app.include_router(files_router)
    app.include_router(dev_router)
    return app


app = create_app()
