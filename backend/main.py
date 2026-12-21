from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.chat import router as chat_router
from backend.api.dev import router as dev_router
from backend.api.files import router as files_router
from backend.api.ingestion import router as ingestion_router
from backend.api.system import router as system_router
from backend.config import FORCE_ONBOARDING_ON_LAUNCH
from backend.hardware.watchdog import get_spillover_watchdog
from backend.ingestion.manager import get_ingestion_manager
from backend.inference.manager import get_inference_manager
from backend.storage.duckdb_store import init_duckdb
from backend.storage.tabular_catalog import reconcile_tabular_catalog
from backend.storage.lancedb_store import ensure_chunks_table_healthy, init_lancedb, open_chunks_table, recreate_chunks_table
from backend.storage.sqlite_store import get_connection, get_setting, init_sqlite, reset_inventory_for_reindex, set_setting


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_sqlite()
    init_lancedb()
    try:
        if not ensure_chunks_table_healthy():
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
                except Exception:
                    chunk_count = -1
                if chunk_count == 0:
                    reset_inventory_for_reindex()
    except Exception:
        pass
    try:
        conn = get_connection()
        try:
            chunk_version = int(get_setting(conn, "chunk_format_version", 1) or 1)
        finally:
            conn.close()
        if chunk_version < 2:
            recreate_chunks_table()
            reset_inventory_for_reindex()
            conn = get_connection()
            try:
                set_setting(conn, "chunk_format_version", 2)
            finally:
                conn.close()
    except Exception:
        pass
    init_duckdb()
    try:
        reconcile_tabular_catalog()
    except Exception:
        pass
    if FORCE_ONBOARDING_ON_LAUNCH:
        conn = get_connection()
        try:
            set_setting(conn, "onboarding_complete", False)
        finally:
            conn.close()
    try:
        get_ingestion_manager().start()
    except Exception:
        pass
    try:
        get_spillover_watchdog().start()
    except Exception:
        pass

    async def _warm_local_model() -> None:
        try:
            await asyncio.to_thread(get_inference_manager().ensure_running)
        except Exception:
            pass

    async def _ensure_required_setup() -> None:
        try:
            await get_inference_manager().ensure_setup_started()
        except Exception:
            pass

    warm_task = asyncio.create_task(_warm_local_model())
    setup_task = asyncio.create_task(_ensure_required_setup())
    yield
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
        pass
    try:
        get_ingestion_manager().stop()
    except Exception:
        pass
    mgr = get_inference_manager()
    mgr.supervisor.stop()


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
