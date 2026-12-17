from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from backend.ingestion.reconciler import ReconcileAction, ReconcileResult, Reconciler
from backend.ingestion.service import delete_file_record, index_file
from backend.ingestion.utils import normalize_windows_path


def _apply_action(action: ReconcileAction, *, folder_path: str, folder_id: int | None, sqlite_path: Path | None, lancedb_dir: Path | None, duckdb_path: Path | None, embedder=None, vlm_captioner=None) -> dict[str, Any]:
    if action.action == "NEW":
        return index_file(action.path, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, watched_roots=[folder_path], embedder=embedder, vlm_captioner=vlm_captioner,
                          folder_id=folder_id, file_size_bytes=action.file_size_bytes, mtime_epoch=action.mtime_epoch, file_hash=action.sha256, reason="new")
    if action.action == "MODIFIED":
        return index_file(action.path, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, watched_roots=[folder_path], embedder=embedder, vlm_captioner=vlm_captioner,
                          folder_id=folder_id, file_size_bytes=action.file_size_bytes, mtime_epoch=action.mtime_epoch, file_hash=action.sha256, reason="modified")
    if action.action == "DELETED":
        return delete_file_record(action.path, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, file_id=action.file_id)
    return {"status": "unchanged", "path": action.path, "file_id": action.file_id}


def summarize_reconcile(result: ReconcileResult, folder_norm: str) -> dict[str, Any]:
    changed = [a for a in result.actions if a.action in ("NEW", "MODIFIED", "DELETED")]
    return {
        "status": "ok",
        "folder_path": folder_norm,
        "scanned": result.scanned,
        "added": result.new,
        "updated": result.modified,
        "deleted": result.deleted,
        "unchanged": result.unchanged,
        "changed": len(changed),
        "summary": result.summary(),
    }


def delta_items(result: ReconcileResult, folder_path: str) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    for action in result.actions:
        if action.action == "DELETED":
            items.append((action.path, "delete", folder_path))
        elif action.action in ("NEW", "MODIFIED"):
            items.append((action.path, "upsert", folder_path))
    return items


def sync_folder(folder_path: str, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None,
                embedder=None, vlm_captioner=None, progress_cb: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    folder_norm = normalize_windows_path(folder_path)
    reconciler = Reconciler(sqlite_path=sqlite_path)
    result = reconciler.reconcile_folder(folder_norm)
    changed = [a for a in result.actions if a.action in ("NEW", "MODIFIED", "DELETED")]
    summary = summarize_reconcile(result, folder_norm)
    if progress_cb:
        if changed:
            progress_cb({"type": "reconcile", "message": result.summary(), **summary})
        else:
            progress_cb({"type": "reconcile", "message": "All files up to date", **summary, "idle": True})
    results: list[dict[str, Any]] = []
    for i, action in enumerate(changed, start=1):
        if progress_cb:
            progress_cb({"type": "delta", "message": f"{action.action.lower()}: {Path(action.path).name}", "current": i, "total": len(changed), "action": action.action, "path": action.path})
        res = _apply_action(action, folder_path=folder_norm, folder_id=result.folder_id, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, embedder=embedder, vlm_captioner=vlm_captioner)
        results.append(res)
    summary["results"] = results
    return summary
