from __future__ import annotations

import asyncio
import json
import platform
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from backend.config import effective_config
from backend.health import get_component_health
from backend.hardware.planner import build_hardware_plan
from backend.hardware.probe import hardware_report_to_dict, load_model_catalog, probe_hardware
from backend.hardware.watchdog import get_spillover_watchdog
from backend.inference.manager import get_inference_manager
from backend.storage.sqlite_store import get_connection, get_setting, set_setting

router = APIRouter(prefix="/api/system", tags=["system"])


class ModelDownloadRequest(BaseModel):
    repo_id: str | None = None
    filename: str | None = None
    url: str | None = None
    total_bytes: int = 0
    expected_sha256: str | None = None
    model_id: str | None = None


def _find_catalog_model(filename: str) -> dict[str, Any] | None:
    catalog = load_model_catalog()
    models = catalog.get("models") or {}
    for section in ("chat", "embedding", "reranker", "vlm"):
        entries = models.get(section) or []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if entry.get("filename") == filename:
                return entry
            for variant in entry.get("quantizations") or []:
                if not isinstance(variant, dict):
                    continue
                if variant.get("filename") == filename:
                    return {**entry, **variant}
                if any(isinstance(item, dict) and item.get("filename") == filename for item in variant.get("files") or []):
                    return {**entry, **variant}
    return None


@router.get("/config")
def get_config():
    return effective_config()


@router.get("/hardware")
def get_hardware():
    report = probe_hardware()
    catalog = load_model_catalog()
    plan = build_hardware_plan(report, catalog)
    return {
        "hardware": hardware_report_to_dict(report),
        "hardware_plan": plan,
    }


@router.get("/models/status")
def get_models_status():
    mgr = get_inference_manager()
    return mgr.status()


@router.get("/models/download/status")
def get_model_download_status():
    return get_inference_manager().downloader.snapshot()


@router.post("/models/setup")
async def start_model_setup():
    snapshot = await get_inference_manager().start_setup()
    return {"ok": True, **snapshot}


@router.get("/models/setup/status")
def get_model_setup_status():
    return get_inference_manager().downloader.snapshot()


@router.post("/models/download")
async def start_model_download(req: ModelDownloadRequest | None = Body(default=None)):
    payload = req or ModelDownloadRequest()
    mgr = get_inference_manager()
    catalog_model = await asyncio.to_thread(_find_catalog_model, payload.filename) if payload.filename else None
    repo_id = payload.repo_id or (catalog_model or {}).get("repo_id")
    filename = payload.filename or (catalog_model or {}).get("filename")
    total_bytes = int(payload.total_bytes or (catalog_model or {}).get("size_bytes") or 0)
    expected_sha256 = payload.expected_sha256 or (catalog_model or {}).get("sha256")
    if not filename or (not repo_id and not payload.url):
        def _planned_llm_config() -> dict[str, Any]:
            report = probe_hardware()
            catalog = load_model_catalog()
            plan = build_hardware_plan(report, catalog)
            return plan.get("llm") or {}

        llm = await asyncio.to_thread(_planned_llm_config)
        filename = filename or llm.get("filename")
        repo_id = repo_id or llm.get("repo_id")
        total_bytes = int(total_bytes or llm.get("size_bytes") or 0)
        expected_sha256 = expected_sha256 or llm.get("sha256")
    if not filename or (not repo_id and not payload.url):
        raise HTTPException(status_code=400, detail="No downloadable model is configured for this device")
    model_id = payload.model_id or (catalog_model or {}).get("name") or filename.removesuffix(".gguf").lower()
    snapshot = await mgr.start_download(
        filename=filename,
        repo_id=repo_id,
        url=payload.url,
        total_bytes=total_bytes,
        expected_sha256=expected_sha256,
        model_id=model_id,
    )
    return {"ok": True, **snapshot}


@router.get("/models/download/progress")
async def model_download_progress():
    downloader = get_inference_manager().downloader

    async def gen():
        try:
            async for snapshot in downloader.events():
                yield f"data: {json.dumps(snapshot)}\n\n"
        except asyncio.CancelledError:
            return

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/alerts")
def get_alerts():
    wd = get_spillover_watchdog()
    return {"alerts": wd.alerts(), "metrics": wd.metrics()}


@router.get("/alerts/events")
async def alerts_events():
    wd = get_spillover_watchdog()

    async def gen():
        last = None
        while True:
            payload = {"alerts": wd.alerts(), "metrics": wd.metrics()}
            cur = json.dumps(payload, sort_keys=True)
            if cur != last:
                yield f"event: alerts\ndata: {cur}\n\n"
                last = cur
            await asyncio.sleep(3)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/alerts/optimize")
async def optimize_memory():
    wd = get_spillover_watchdog()
    return await wd.optimize_memory()


@router.get("/indexing/status")
def indexing_status():
    return _indexing_capabilities()


def _indexing_capabilities() -> dict[str, Any]:
    from backend.ingestion.embeddings import embedding_status
    from backend.ingestion.modes import get_indexing_mode, mode_hash_workers, mode_worker_count
    from backend.ingestion.ocr import detect_ocr_backend, ocr_version
    from backend.ingestion.vlm import get_default_vlm_captioner, vlm_version_for_captioner

    captioner = get_default_vlm_captioner()
    ocr_backend = detect_ocr_backend()
    return {
        "indexing_mode": get_indexing_mode(),
        "workers": mode_worker_count(),
        "hash_workers": mode_hash_workers(),
        "ocr": {
            "available": ocr_backend is not None,
            "backend": ocr_backend or "none",
            "version": ocr_version(),
        },
        "vlm": {
            "available": captioner.is_available(),
            "version": vlm_version_for_captioner(captioner),
        },
        "embedding": embedding_status(),
    }


def _build_diagnostics() -> dict[str, Any]:
    from backend.ingestion.manager import get_ingestion_manager

    mgr = get_ingestion_manager()
    try:
        indexing = mgr.status()
    except Exception as e:
        indexing = {"error": str(e)}
    try:
        progress = mgr.progress()
    except Exception as e:
        progress = {"error": str(e)}
    try:
        jobs = mgr.watcher.jobs.stats()
    except Exception:
        jobs = {}
    conn = get_connection()
    try:
        folder_rows = conn.execute(
            """
            SELECT w.id, w.path, COUNT(i.file_id) AS total,
                   COALESCE(SUM(CASE WHEN i.ingestion_status='indexed' THEN 1 ELSE 0 END), 0) AS indexed,
                   COALESCE(SUM(CASE WHEN i.ingestion_status='warning' THEN 1 ELSE 0 END), 0) AS warning,
                   COALESCE(SUM(CASE WHEN i.ingestion_status='error' THEN 1 ELSE 0 END), 0) AS error
            FROM watched_folders w
            LEFT JOIN file_inventory i ON i.folder_id = w.id
            GROUP BY w.id, w.path
            ORDER BY w.id DESC
            """
        ).fetchall()
        folders = [dict(r) for r in folder_rows]
        status_rows = conn.execute("SELECT ingestion_status, COUNT(*) AS n FROM file_inventory GROUP BY ingestion_status").fetchall()
        inventory_by_status = {str(r["ingestion_status"]): int(r["n"]) for r in status_rows}
        type_rows = conn.execute("SELECT file_type, COUNT(*) AS n FROM file_inventory GROUP BY file_type ORDER BY n DESC LIMIT 30").fetchall()
        inventory_by_type = {str(r["file_type"] or "unknown"): int(r["n"]) for r in type_rows}
        conn.close()
    except Exception:
        folders = []
        inventory_by_status = {}
        inventory_by_type = {}
        try:
            conn.close()
        except Exception:
            pass
    try:
        from backend.hardware.probe import hardware_report_to_dict

        hardware = hardware_report_to_dict(probe_hardware())
    except Exception as e:
        hardware = {"error": str(e)}
    try:
        models = get_inference_manager().status()
    except Exception as e:
        models = {"error": str(e)}
    try:
        from backend.ingestion.embeddings import embedding_status
        from backend.rag.retriever import reranker_status

        retrieval = {"embedding": embedding_status(), "reranker": reranker_status()}
    except Exception as e:
        retrieval = {"error": str(e)}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": {"system": platform.system(), "release": platform.release(), "python": platform.python_version()},
        "capabilities": _indexing_capabilities(),
        "indexing": {
            "status": indexing,
            "progress": progress,
            "jobs": jobs,
            "warnings": list((indexing.get("warnings") or []) if isinstance(indexing, dict) else [])[:200],
            "last_error": indexing.get("last_error") if isinstance(indexing, dict) else None,
        },
        "folders": folders,
        "inventory": {"by_status": inventory_by_status, "by_type": inventory_by_type},
        "hardware": hardware,
        "models": models,
        "retrieval": retrieval,
        "health": get_component_health().snapshot(),
    }


@router.get("/diagnostics")
def diagnostics():
    return _build_diagnostics()


@router.get("/diagnostics/export")
def export_diagnostics():
    payload = json.dumps(_build_diagnostics(), ensure_ascii=False, indent=2, default=str)
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="myfilecabinet-diagnostics.json"'},
    )


@router.get("/settings")
def get_settings():
    conn = get_connection()
    try:
        from backend.ingestion.modes import get_indexing_mode

        return {
            "onboarding_complete": get_setting(conn, "onboarding_complete", False),
            "user_profile": get_setting(conn, "user_profile", ""),
            "model_source_dir": get_setting(conn, "model_source_dir", None),
            "indexing_mode": get_indexing_mode(),
        }
    finally:
        conn.close()


@router.post("/settings")
def update_settings(payload: dict[str, Any] = Body(default_factory=dict)):
    from backend.ingestion.modes import VALID_INDEXING_MODES, mode_worker_count, set_indexing_mode

    new_mode: str | None = None
    if "indexing_mode" in payload:
        value = str(payload.get("indexing_mode") or "").strip().lower()
        if value not in VALID_INDEXING_MODES:
            raise HTTPException(status_code=400, detail=f"Invalid indexing mode. Choose one of: {', '.join(VALID_INDEXING_MODES)}")
        new_mode = value
    conn = get_connection()
    try:
        for key in ("onboarding_complete", "user_profile", "model_source_dir"):
            if key in payload:
                set_setting(conn, key, payload[key])
        result = {
            "ok": True,
            "onboarding_complete": get_setting(conn, "onboarding_complete", False),
            "user_profile": get_setting(conn, "user_profile", ""),
            "model_source_dir": get_setting(conn, "model_source_dir", None),
        }
    finally:
        conn.close()
    if new_mode is not None:
        set_indexing_mode(new_mode)
        result["indexing_mode"] = new_mode
        try:
            from backend.ingestion.manager import get_ingestion_manager

            get_ingestion_manager().controller.set_max_workers(mode_worker_count())
        except Exception:
            pass
    else:
        from backend.ingestion.modes import get_indexing_mode

        result["indexing_mode"] = get_indexing_mode()
    return result


@router.post("/cache/clear")
def clear_cache():
    # Clears chat history/summaries and ingestion warnings; keeps indexed documents/folders.
    conn = get_connection()
    try:
        conn.execute("DELETE FROM chat_messages")
        conn.execute("DELETE FROM chat_session_summaries")
        conn.execute("DELETE FROM chat_sessions")
        conn.commit()
    finally:
        conn.close()
    try:
        from backend.ingestion.manager import get_ingestion_manager
        mgr = get_ingestion_manager()
        mgr._warnings.clear()  # noqa: SLF001
        mgr._last_error = None  # noqa: SLF001
    except Exception:
        pass
    return {"ok": True}
