from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.ingestion.filters import iter_allowed_files
from backend.ingestion.manager import get_ingestion_manager
from backend.storage.purger import canonical_path, purge_folder
from backend.storage.sqlite_store import add_watched_folder, get_connection, list_watched_folders

router = APIRouter(prefix="/api", tags=["ingestion"])


class FolderAddRequest(BaseModel):
    path: str


class FolderBatchRequest(BaseModel):
    paths: list[str]


class FolderRemoveRequest(BaseModel):
    path: str


def _norm_path(path: str | os.PathLike[str]) -> str:
    raw = str(path or "")
    if raw.startswith("\\\\?\\"):
        raw = raw[4:]
    try:
        raw = os.path.abspath(raw)
    except Exception:
        pass
    return os.path.normcase(raw).rstrip("\\/")


def _within_norm(path_norm: str, folder_norm: str) -> bool:
    if not folder_norm:
        return False
    return path_norm == folder_norm or path_norm.startswith(folder_norm + os.sep)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_FOLDER_STATS_SQL = (
    "SELECT COUNT(*), "
    "COALESCE(SUM(CASE WHEN ingestion_status='error' THEN 1 ELSE 0 END), 0), "
    "COALESCE(SUM(CASE WHEN ingestion_status='warning' THEN 1 ELSE 0 END), 0) "
    "FROM file_inventory "
)


def _folder_scope(row: dict) -> tuple[str, list]:
    folder_id = row.get("id")
    folder_norm = _norm_path(row.get("path", ""))
    prefix = _escape_like(folder_norm + os.sep) + "%" if folder_norm else ""
    if folder_id is not None and prefix:
        return "(folder_id = ? OR (folder_id IS NULL AND lower(path) LIKE ? ESCAPE '\\'))", [int(folder_id), prefix]
    if folder_id is not None:
        return "folder_id = ?", [int(folder_id)]
    if prefix:
        return "(folder_id IS NULL AND lower(path) LIKE ? ESCAPE '\\')", [prefix]
    return "1 = 0", []


def _folder_stats_for_row(conn, row: dict) -> dict:
    scope, params = _folder_scope(row)
    stats = {
        "indexed_count": 0,
        "has_error": False,
        "has_warning": False,
        "error_count": 0,
        "warning_count": 0,
        "last_error": None,
    }
    try:
        result = conn.execute(_FOLDER_STATS_SQL + "WHERE " + scope, params).fetchone()
        if result is not None:
            total = int(result[0] or 0)
            errors = int(result[1] or 0)
            warnings = int(result[2] or 0)
            stats.update({
                "indexed_count": total,
                "has_error": errors > 0,
                "has_warning": warnings > 0,
                "error_count": errors,
                "warning_count": warnings,
            })
        if stats["error_count"] > 0:
            err_row = conn.execute(
                "SELECT error_message FROM file_inventory WHERE " + scope
                + " AND ingestion_status = 'error' AND error_message IS NOT NULL AND error_message != '' "
                "ORDER BY updated_at DESC LIMIT 1",
                params,
            ).fetchone()
            if err_row is not None:
                stats["last_error"] = str(err_row[0])
    except Exception:
        pass
    return stats


def _has_allowed_file(path: str) -> bool:
    try:
        return next(iter_allowed_files(path), None) is not None
    except Exception:
        return False


def _folder_with_count(row: dict, mgr=None, *, file_count: int | None = None, stats: dict | None = None) -> dict:
    path = row.get("path", "")
    if stats is None:
        conn = get_connection()
        try:
            stats = _folder_stats_for_row(conn, row)
        finally:
            conn.close()
    indexed_count = int(stats.get("indexed_count", 0) or 0)
    has_error = bool(stats.get("has_error"))
    has_warning = bool(stats.get("has_warning"))
    if file_count is None:
        file_count = indexed_count
    status = "error" if has_error else "warning" if has_warning else "synced"
    if mgr is not None:
        try:
            ctrl = mgr.controller.status()
            if ctrl.get("status") in ("indexing", "paused"):
                active = str(ctrl.get("active_folder") or "")
                if active and canonical_path(active) == canonical_path(path):
                    status = "paused" if ctrl.get("status") == "paused" else "indexing"
        except Exception:
            pass
    return {
        **row,
        "file_count": file_count,
        "indexed_count": indexed_count,
        "error_count": int(stats.get("error_count", 0) or 0),
        "warning_count": int(stats.get("warning_count", 0) or 0),
        "last_error": stats.get("last_error"),
        "status": status,
    }


@router.get("/folders")
def get_folders():
    mgr = get_ingestion_manager()
    conn = get_connection()
    try:
        rows = list_watched_folders(conn)
        stats_by_id = {int(row.get("id") or 0): _folder_stats_for_row(conn, row) for row in rows}
    finally:
        conn.close()
    tracker_map = {
        canonical_path(item.get("path", "")): int(item.get("file_count", 0))
        for item in mgr.tracker.stats().get("folders", [])
    }
    folders: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        path = row.get("path", "")
        key = canonical_path(path)
        if key in seen:
            continue
        seen.add(key)
        fid = int(row.get("id") or 0)
        stats = stats_by_id.get(fid, {})
        tracked = tracker_map.get(key)
        indexed = int(stats.get("indexed_count", 0) or 0)
        file_count = tracked if tracked is not None and tracked > 0 else indexed
        folders.append(_folder_with_count(row, mgr, file_count=file_count, stats=stats))
    return {"folders": folders}


@router.post("/folders")
def post_folder(req: FolderAddRequest):
    path = str(Path(req.path).expanduser().resolve())
    p = Path(path)
    if not p.exists() or not p.is_dir():
        raise HTTPException(status_code=400, detail="Folder does not exist or is not a directory")
    if not _has_allowed_file(path):
        raise HTTPException(status_code=400, detail="This folder is empty or has no supported documents yet.")
    conn = get_connection()
    try:
        # avoid duplicate watched folder rows for same canonical path
        existing = None
        for row in list_watched_folders(conn):
            if canonical_path(row.get("path", "")) == canonical_path(path):
                existing = row
                break
        row = existing or add_watched_folder(conn, path)
        stats = _folder_stats_for_row(conn, row)
    finally:
        conn.close()
    mgr = get_ingestion_manager()
    mgr.tracker.add_paths([path], defer_counts=True)
    mgr.watcher.refresh_watches()
    mgr.watcher.start_scan()
    return {"folder": _folder_with_count(row, mgr, stats=stats), "progress": mgr.progress()}


@router.post("/folders/batch")
def post_folders_batch(req: FolderBatchRequest):
    paths: list[str] = []
    empty_paths: list[str] = []
    seen: set[str] = set()
    for raw in req.paths:
        path = str(Path(raw).expanduser().resolve())
        p = Path(path)
        if not p.exists() or not p.is_dir():
            raise HTTPException(status_code=400, detail=f"Folder does not exist or is not a directory: {path}")
        key = canonical_path(path)
        if key in seen:
            continue
        seen.add(key)
        if not _has_allowed_file(path):
            empty_paths.append(path)
        paths.append(path)
    if not paths:
        raise HTTPException(status_code=400, detail="No folder paths provided")
    if empty_paths:
        names = ", ".join(Path(item).name or item for item in empty_paths)
        raise HTTPException(status_code=400, detail=f"No supported documents found in: {names}. Choose a folder with files to process.")
    rows: list[dict] = []
    stats_by_id: dict[int, dict] = {}
    conn = get_connection()
    try:
        existing = {canonical_path(r.get("path", "")): r for r in list_watched_folders(conn)}
        for path in paths:
            key = canonical_path(path)
            row = existing.get(key) or add_watched_folder(conn, path)
            rows.append(row)
            stats_by_id[int(row.get("id") or 0)] = _folder_stats_for_row(conn, row)
    finally:
        conn.close()
    mgr = get_ingestion_manager()
    progress = mgr.tracker.add_paths(paths, defer_counts=True)
    mgr.watcher.refresh_watches()
    mgr.watcher.start_scan()
    return {
        "folders": [
            _folder_with_count(row, mgr, stats=stats_by_id.get(int(row.get("id") or 0), {}))
            for row in rows
        ],
        "progress": progress,
    }


@router.delete("/folders/{folder_id}")
def delete_folder(folder_id: int):
    mgr = get_ingestion_manager()
    result = purge_folder(folder_id, watcher=mgr.watcher)
    path = result.get("path")
    if path:
        try:
            mgr.tracker.remove_path(path)
        except Exception:
            pass
    mgr.watcher.refresh_watches()
    return {"ok": True, **result}


@router.post("/folders/remove")
def remove_folder_by_path(req: FolderRemoveRequest):
    target = canonical_path(req.path)
    conn = get_connection()
    match_id: int | None = None
    try:
        for row in list_watched_folders(conn):
            if canonical_path(row.get("path", "")) == target:
                match_id = int(row["id"])
                break
    finally:
        conn.close()
    if match_id is None:
        return {"ok": True, "status": "not_found", "removed_files": 0, "removed_chunks": 0, "dropped_tables": []}
    return delete_folder(match_id)


@router.post("/folders/{folder_id}/rescan")
def rescan_folder(folder_id: int):
    mgr = get_ingestion_manager()
    ctrl = mgr.controller.status()
    if ctrl.get("status") in ("indexing", "paused") or bool(getattr(mgr.watcher, "_scan_running", False)):
        raise HTTPException(status_code=409, detail="Wait for the current processing job to finish or stop it before rescanning.")
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM watched_folders WHERE id = ?", (int(folder_id),)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Folder not found")
        folder = dict(row)
        # Reset all known inventory rows under this folder so reprocessing is deterministic.
        folder_rows = conn.execute("SELECT path FROM file_inventory").fetchall()
        path_norm = _norm_path(folder.get("path", ""))
        target_paths = [str(r["path"]) for r in folder_rows if _within_norm(_norm_path(r["path"]), path_norm)]
    finally:
        conn.close()

    from backend.ingestion.service import purge_file
    from backend.ingestion.utils import normalize_windows_path

    folder_path = str(folder.get("path", ""))
    try:
        mgr.watcher.clear_warnings_under(folder_path)
    except Exception:
        pass
    try:
        mgr._warnings = []
        mgr._last_error = None
    except Exception:
        pass
    try:
        mgr.controller.remove_queued_under(folder_path)
    except Exception:
        pass
    try:
        mgr.watcher._debouncer.remove_under(folder_path)
    except Exception:
        pass

    files: list[tuple[str, str, str]] = []
    disk_keys: set[str] = set()
    for p in iter_allowed_files(folder_path):
        normalized = normalize_windows_path(str(p))
        files.append((normalized, "reindex", folder_path))
        disk_keys.add(canonical_path(normalized))

    stale_paths = [p for p in target_paths if canonical_path(p) not in disk_keys]
    reset = 0
    for target_path in stale_paths:
        try:
            res = purge_file(
                target_path,
                sqlite_path=mgr.watcher.sqlite_path,
                lancedb_dir=mgr.watcher.lancedb_dir,
                duckdb_path=mgr.watcher.duckdb_path,
            )
            if res.get("status") in {"deleted", "missing"}:
                reset += 1
        except Exception:
            continue
    try:
        mgr.tracker.add_paths([folder_path], counts={folder_path: len(files)})
    except Exception:
        pass
    mgr.watcher.refresh_watches()
    if files:
        try:
            mgr.watcher.start_batched_batch(files, action="reindex", active_folder=folder_path)
        except Exception:
            mgr.watcher.start_scan()
    else:
        try:
            mgr.watcher.reset_progress_stats()
        except Exception:
            pass
    return {
        "ok": True,
        "reset_files": reset,
        "queued_files": len(files),
        "folder": _folder_with_count(folder, mgr),
    }


@router.post("/folders/{folder_id}/retry-failed")
def retry_failed_folder(folder_id: int):
    mgr = get_ingestion_manager()
    ctrl = mgr.controller.status()
    if ctrl.get("status") in ("indexing", "paused") or bool(getattr(mgr.watcher, "_scan_running", False)):
        raise HTTPException(status_code=409, detail="Wait for the current processing job to finish or stop it before retrying failed files.")
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM watched_folders WHERE id = ?", (int(folder_id),)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Folder not found")
        folder = dict(row)
        folder_path = str(folder.get("path", ""))
        folder_norm = _norm_path(folder_path)
        rows = conn.execute("SELECT path FROM file_inventory WHERE ingestion_status = 'error'").fetchall()
    finally:
        conn.close()
    items = [
        (str(r["path"]), "reindex", folder_path)
        for r in rows
        if _within_norm(_norm_path(r["path"]), folder_norm)
    ]
    if not items:
        return {"ok": True, "queued_files": 0}
    try:
        mgr.watcher.clear_warnings_under(folder_path)
    except Exception:
        pass
    try:
        mgr.watcher._debouncer.remove_under(folder_path)
    except Exception:
        pass
    mgr.watcher.start_batched_batch(items, action="reindex", active_folder=folder_path)
    return {"ok": True, "queued_files": len(items)}


@router.post("/ingestion/reembed")
def reembed_documents():
    from backend.ingestion.embeddings import current_embedding_version

    mgr = get_ingestion_manager()
    ctrl = mgr.controller.status()
    if ctrl.get("status") in ("indexing", "paused") or bool(getattr(mgr.watcher, "_scan_running", False)):
        raise HTTPException(status_code=409, detail="Wait for the current processing job to finish or stop it before re-embedding.")
    current_version = current_embedding_version()
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT path, embedding_version FROM file_inventory WHERE ingestion_status IN ('indexed', 'warning')"
        ).fetchall()
    finally:
        conn.close()
    watched = mgr.watcher.watched_paths()
    items: list[tuple[str, str, str]] = []
    for row in rows:
        if str(row["embedding_version"] or "") == current_version:
            continue
        path = str(row["path"])
        norm = _norm_path(path)
        folder = next((root for root in watched if _within_norm(norm, _norm_path(root))), "")
        items.append((path, "reindex", folder))
    if not items:
        return {"ok": True, "queued_files": 0, "embedding_version": current_version}
    mgr.watcher.start_batched_batch(items, action="reindex", active_folder=items[0][2])
    return {"ok": True, "queued_files": len(items), "embedding_version": current_version}


@router.get("/ingestion/status")
def ingestion_status():
    mgr = get_ingestion_manager()
    return mgr.status()


@router.get("/ingestion/warnings")
def ingestion_warnings():
    mgr = get_ingestion_manager()
    s = mgr.status()
    return {"warnings": s.get("warnings", [])}


@router.post("/ingestion/pause")
async def pause_ingestion():
    mgr = get_ingestion_manager()
    snapshot = mgr.pause_indexing()
    return {"ok": True, **snapshot}


@router.post("/ingestion/resume")
async def resume_ingestion():
    mgr = get_ingestion_manager()
    snapshot = mgr.resume_indexing()
    return {"ok": True, **snapshot}


@router.post("/ingestion/cancel")
async def cancel_ingestion():
    mgr = get_ingestion_manager()
    snapshot = mgr.cancel_indexing()
    return {"ok": True, **snapshot}


@router.get("/ingestion/progress")
async def ingestion_progress():
    mgr = get_ingestion_manager()
    q = await mgr.event_bus.subscribe()

    def snapshot() -> dict:
        return mgr.progress()

    async def gen():
        try:
            yield f"data: {json.dumps(snapshot())}\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=2.0)
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({**snapshot(), 'event': 'heartbeat'})}\n\n"
                    continue
                yield f"data: {json.dumps({**snapshot(), 'event': event.type})}\n\n"
        except asyncio.CancelledError:
            return
        finally:
            await mgr.event_bus.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/ingestion/events")
async def ingestion_events():
    mgr = get_ingestion_manager()
    q = await mgr.event_bus.subscribe()

    async def gen():
        try:
            snapshot = await asyncio.to_thread(mgr.status)
            yield f"data: {json.dumps({'type': 'snapshot', 'data': snapshot})}\n\n"
            while True:
                event = await q.get()
                payload = {"type": event.type, "data": event.data, "ts": event.ts}
                yield f"data: {json.dumps(payload)}\n\n"
        except asyncio.CancelledError:
            return
        finally:
            await mgr.event_bus.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream")
