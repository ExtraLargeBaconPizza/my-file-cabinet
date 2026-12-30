from __future__ import annotations

import concurrent.futures
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from backend.ingestion.embeddings import current_embedding_version
from backend.ingestion.extraction_cache import EXTRACTOR_VERSION
from backend.ingestion.filters import iter_allowed_files
from backend.ingestion.utils import normalize_windows_path, sha256_file, wait_for_file_readable
from backend.storage.purger import canonical_path, path_is_within
from backend.storage.sqlite_store import (
    _sync_files_row,
    _utc_now,
    get_connection,
    list_watched_folders,
    update_file_scan_state,
)


class ReconcileAborted(Exception):
    pass


@dataclass
class ReconcileAction:
    action: str  # NEW|MODIFIED|DELETED|UNCHANGED
    path: str
    file_id: int | None = None
    file_size_bytes: int | None = None
    mtime_epoch: float | None = None
    sha256: str | None = None
    reason: str = ""


@dataclass
class ReconcileResult:
    folder_id: int | None
    folder_path: str
    actions: list[ReconcileAction] = field(default_factory=list)
    scanned: int = 0
    new: int = 0
    modified: int = 0
    deleted: int = 0
    unchanged: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        return f"Reconciled: {self.scanned} files ({self.modified} updated, {self.new} added, {self.deleted} deleted)"


def _stat_file(path: Path) -> tuple[int, float]:
    st = path.stat()
    return int(st.st_size), float(st.st_mtime)


def _hash_file(path: str) -> tuple[str | None, str | None]:
    try:
        wait_for_file_readable(path)
        return sha256_file(path), None
    except Exception as e:
        return None, str(e)


def _hash_workers() -> int:
    try:
        configured = int(os.environ.get("BRIEFCASE_HASH_WORKERS", "0") or "0")
    except Exception:
        configured = 0
    if configured > 0:
        return min(8, configured)
    from backend.ingestion.modes import mode_hash_workers

    return mode_hash_workers()


class Reconciler:
    def __init__(self, *, sqlite_path: Path | None = None):
        self.sqlite_path = sqlite_path

    def _conn(self):
        return get_connection(self.sqlite_path) if self.sqlite_path else get_connection()

    def _resolve_folder_id(self, conn, folder_path: str) -> int | None:
        target = canonical_path(folder_path)
        for row in list_watched_folders(conn):
            if canonical_path(row.get("path", "")) == target:
                return int(row["id"])
        return None

    def reconcile_folder(
        self,
        folder_path: str,
        *,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> ReconcileResult:
        folder_norm = normalize_windows_path(folder_path)
        conn = self._conn()
        dirty = 0
        try:
            folder_id = self._resolve_folder_id(conn, folder_norm)
            rows = conn.execute("SELECT * FROM file_inventory").fetchall()
            by_path: dict[str, dict[str, Any]] = {}
            for row in rows:
                d = dict(row)
                p = canonical_path(d.get("path", ""))
                if path_is_within(p, folder_norm):
                    by_path[p] = d
            result = ReconcileResult(folder_id=folder_id, folder_path=folder_norm)
            seen: set[str] = set()
            now = _utc_now()
            current_embedding = current_embedding_version()
            current_extractor = EXTRACTOR_VERSION
            files: list[Path] = []

            def _on_discover(count: int) -> None:
                if progress_cb:
                    progress_cb({"phase": "discovering", "discovered": count, "scanned": 0, "total": None, "current_file": None})

            def _on_discover_error(path_value, error) -> None:
                result.errors.append((str(path_value), str(error)))

            for discovered_path in iter_allowed_files(folder_norm, on_progress=_on_discover, on_error=_on_discover_error):
                files.append(discovered_path)
            total = len(files)
            if progress_cb:
                progress_cb({"phase": "scanning", "scanned": 0, "total": total, "current_file": None})

            completed = 0
            actions_by_index: dict[int, ReconcileAction] = {}

            def _check_continue() -> None:
                if should_continue is not None and not should_continue():
                    raise ReconcileAborted()

            def _commit_if_needed(*, force: bool = False) -> None:
                nonlocal dirty
                if dirty and (force or dirty >= 200):
                    conn.commit()
                    dirty = 0

            def _emit(current_file: str | None) -> None:
                if progress_cb:
                    progress_cb({"phase": "scanning", "scanned": completed, "total": total, "current_file": current_file})

            def _apply_hash(index: int, disk_path: str, key: str, size_bytes: int, mtime_epoch: float, existing: dict[str, Any] | None, previously_indexed: bool, digest: str) -> None:
                nonlocal dirty, completed
                if existing is not None:
                    same_embedding = str(existing.get("embedding_version") or "") == current_embedding
                    same_extractor = str(existing.get("extractor_version") or "") == current_extractor
                    if previously_indexed and existing.get("sha256") and str(existing.get("sha256")) == digest and same_embedding and same_extractor:
                        conn.execute(
                            "UPDATE file_inventory SET file_size_bytes=?, mtime_epoch=?, modified_at=?, last_scanned_at=?, file_name=?, file_type=?, folder_id=COALESCE(?, folder_id), status='synced', updated_at=? WHERE file_id=?",
                            (size_bytes, mtime_epoch, time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(mtime_epoch)), now, Path(disk_path).name, Path(disk_path).suffix.lower().lstrip("."), folder_id, now, int(existing["file_id"])),
                        )
                        _sync_files_row(conn, int(existing["file_id"]))
                        dirty += 1
                        _commit_if_needed()
                        actions_by_index[index] = ReconcileAction("UNCHANGED", disk_path, int(existing["file_id"]), size_bytes, mtime_epoch, digest, "hash_match")
                        result.unchanged += 1
                    else:
                        if previously_indexed and existing.get("sha256") and str(existing.get("sha256")) == digest:
                            reason = "embedding_changed" if not same_embedding else "extractor_changed"
                        else:
                            reason = "hash_changed" if existing.get("sha256") else "missing_hash"
                        actions_by_index[index] = ReconcileAction("MODIFIED", disk_path, int(existing["file_id"]), size_bytes, mtime_epoch, digest, reason)
                        result.modified += 1
                else:
                    actions_by_index[index] = ReconcileAction("NEW", disk_path, None, size_bytes, mtime_epoch, digest, "new")
                    result.new += 1
                completed += 1
                _emit(disk_path)

            workers = _hash_workers()
            pending: dict[concurrent.futures.Future, tuple[int, str, str, int, float, dict[str, Any] | None, bool]] = {}
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hash")
            try:
                for index, path in enumerate(files, start=1):
                    _check_continue()
                    disk_path = normalize_windows_path(path)
                    key = canonical_path(disk_path)
                    seen.add(key)
                    result.scanned += 1
                    try:
                        size_bytes, mtime_epoch = _stat_file(Path(disk_path))
                    except Exception as e:
                        result.errors.append((disk_path, str(e)))
                        completed += 1
                        _emit(disk_path)
                        continue
                    existing = by_path.get(key)
                    if existing is not None:
                        ex_size = existing.get("file_size_bytes")
                        ex_mtime = existing.get("mtime_epoch")
                        ex_status = str(existing.get("ingestion_status") or "")
                        previously_indexed = ex_status in ("indexed", "warning")
                        same_embedding = str(existing.get("embedding_version") or "") == current_embedding
                        same_extractor = str(existing.get("extractor_version") or "") == current_extractor
                        if (
                            previously_indexed
                            and same_embedding
                            and same_extractor
                            and ex_size is not None
                            and ex_mtime is not None
                            and int(ex_size) == int(size_bytes)
                            and float(ex_mtime) == float(mtime_epoch)
                        ):
                            update_file_scan_state(
                                conn,
                                int(existing["file_id"]),
                                mtime_epoch=mtime_epoch,
                                file_size_bytes=size_bytes,
                                last_scanned_at=now,
                                status="synced",
                                commit=False,
                            )
                            dirty += 1
                            _commit_if_needed()
                            actions_by_index[index] = ReconcileAction("UNCHANGED", disk_path, int(existing["file_id"]), size_bytes, mtime_epoch, existing.get("sha256"), "stat_match")
                            result.unchanged += 1
                            completed += 1
                            _emit(disk_path)
                            continue
                    future = executor.submit(_hash_file, disk_path)
                    pending[future] = (index, disk_path, key, size_bytes, mtime_epoch, existing, previously_indexed if existing is not None else False)

                for future in concurrent.futures.as_completed(pending):
                    _check_continue()
                    index, disk_path, key, size_bytes, mtime_epoch, existing, previously_indexed = pending[future]
                    digest, error = future.result()
                    if digest is None:
                        result.errors.append((disk_path, error or "hash failed"))
                        completed += 1
                        _emit(disk_path)
                        continue
                    _apply_hash(index, disk_path, key, size_bytes, mtime_epoch, existing, previously_indexed, digest)
            except ReconcileAborted:
                for future in pending:
                    future.cancel()
                raise
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
                _commit_if_needed(force=True)

            for _, action in sorted(actions_by_index.items()):
                result.actions.append(action)

            # Stage 3: orphans
            for key, existing in by_path.items():
                if key in seen:
                    continue
                result.actions.append(ReconcileAction("DELETED", str(existing.get("path")), int(existing["file_id"]), reason="missing_from_disk"))
                result.deleted += 1
            return result
        finally:
            try:
                conn.commit()
            except Exception:
                pass
            conn.close()
