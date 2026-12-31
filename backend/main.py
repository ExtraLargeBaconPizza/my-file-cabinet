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
from backend.health import get_component_health
from backend.logging_config import configure_logging
from backend.runtime import AppRuntime, set_runtime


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
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        runtime = AppRuntime(component_health=get_component_health())
        app.state.runtime = runtime
    previous_runtime = set_runtime(runtime)
    health = runtime.component_health
    logger.info("Starting MyFileCabiNet backend")
    try:
        await runtime.start()

        async def _warm_local_model() -> None:
            try:
                await asyncio.to_thread(runtime.inference_manager.ensure_running)
                health.record_ok("inference.warmup")
            except Exception as exc:
                health.record_failure("inference.warmup", exc)
                logger.exception("Local model warm-up failed")

        async def _ensure_required_setup() -> None:
            try:
                await runtime.inference_manager.ensure_setup_started()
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
            await runtime.stop()
    finally:
        set_runtime(previous_runtime)


def create_app(runtime: AppRuntime | None = None) -> FastAPI:
    app = FastAPI(title="MyFileCabiNet Backend", version="0.4.0", lifespan=lifespan)
    if runtime is not None:
        app.state.runtime = runtime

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
