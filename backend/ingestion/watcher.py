from __future__ import annotations

import asyncio
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from backend.ingestion.controller import IngestionController
from backend.ingestion.embeddings import resolve_embedder
from backend.ingestion.filters import is_allowed_file, iter_allowed_files
from backend.ingestion.indexer import ChunkWriteBatcher
from backend.ingestion.jobs import IngestionJobStore
from backend.ingestion.reconciler import ReconcileAborted, Reconciler
from backend.ingestion.service import ingest_file, purge_file
from backend.ingestion.sync import delta_items, summarize_reconcile
from backend.ingestion.utils import normalize_windows_path
from backend.storage.sqlite_store import get_connection, list_watched_folders


LOCK_RETRY_MAX_ATTEMPTS = 6
LOCK_RETRY_BASE_DELAY_SECONDS = 1.0
LOCK_RETRY_MAX_DELAY_SECONDS = 30.0


def compute_lock_retry_delay(attempt: int, *, base_delay: float = LOCK_RETRY_BASE_DELAY_SECONDS, max_delay: float = LOCK_RETRY_MAX_DELAY_SECONDS) -> float:
    attempt = max(1, int(attempt))
    return min(float(max_delay), float(base_delay) * (2 ** (attempt - 1)))


def is_file_lock_error(error: str | Exception | None) -> bool:
    text = str(error or "").lower()
    tokens = (
        "permissionerror",
        "permission denied",
        "winerror 32",
        "sharing violation",
        "being used by another process",
        "locked",
        "resource temporarily unavailable",
        "errno 13",
        "errno 11",
    )
    return any(token in text for token in tokens)


def format_file_error(path: str, error: str) -> str:
    detail = " ".join(str(error or "ingestion error").split()).strip()
    if len(detail) > 400:
        detail = detail[:397] + "..."
    return f"Could not process {Path(path).name}: {detail}"


@dataclass
class IngestionEvent:
    type: str
    data: dict[str, Any]
    ts: float = field(default_factory=time.time)


class IngestionEventBus:
    def __init__(self) -> None:
        self._subscribers: list[asyncio.Queue] = []
        self._loops: dict[int, asyncio.AbstractEventLoop] = {}
        self._lock = threading.Lock()

    async def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        with self._lock:
            self._subscribers.append(q)
            self._loops[id(q)] = loop
        return q

    async def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)
            self._loops.pop(id(q), None)

    def publish(self, event: IngestionEvent) -> None:
        with self._lock:
            subs = list(self._subscribers)
            loops = dict(self._loops)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        for q in subs:
            loop = loops.get(id(q))
            try:
                if loop is not None and loop is not running_loop:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(q.put_nowait, event)
                else:
                    q.put_nowait(event)
            except Exception:
                pass

    async def publish_async(self, event: IngestionEvent) -> None:
        # Safe to call from the event loop.
        self.publish(event)


def count_folder_files(path: str | Path) -> int:
    count = 0
    try:
        for _ in iter_allowed_files(path):
            count += 1
    except Exception:
        return count
    return count


class IngestionProgressTracker:
    def __init__(self, event_bus: IngestionEventBus | None = None) -> None:
        self.event_bus = event_bus or IngestionEventBus()
        self._lock = threading.Lock()
        self._folders: dict[str, int] = {}

    def _snapshot_locked(self) -> dict[str, Any]:
        folders = [{"path": path, "file_count": count} for path, count in self._folders.items()]
        return {
            "folder_count": len(folders),
            "total_files": sum(item["file_count"] for item in folders),
            "folders": folders,
        }

    def add_paths(self, paths: list[str | Path], counts: dict[str, int] | None = None, *, defer_counts: bool = False) -> dict[str, Any]:
        with self._lock:
            for raw in paths:
                path = normalize_windows_path(str(Path(raw)))
                count = None
                if counts is not None:
                    for key in (str(Path(raw)), path, str(raw)):
                        if key in counts:
                            count = counts[key]
                            break
                if count is None:
                    if defer_counts:
                        count = self._folders.get(path, 0)
                    else:
                        count = count_folder_files(path)
                self._folders[path] = int(count)
            snapshot = self._snapshot_locked()
        self.event_bus.publish(IngestionEvent(type="batch_folders", data=snapshot))
        return snapshot

    def set_counts(self, counts: dict[str, int]) -> dict[str, Any]:
        if not counts:
            return self.stats()
        with self._lock:
            for raw, count in counts.items():
                path = normalize_windows_path(str(Path(raw)))
                self._folders[path] = int(count)
            snapshot = self._snapshot_locked()
        self.event_bus.publish(IngestionEvent(type="batch_folders", data=snapshot))
        return snapshot

    def remove_path(self, path: str | Path) -> dict[str, Any]:
        normalized = normalize_windows_path(str(Path(path)))
        with self._lock:
            self._folders.pop(normalized, None)
            snapshot = self._snapshot_locked()
        self.event_bus.publish(IngestionEvent(type="folder_removed", data=snapshot))
        return snapshot

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()


class DebouncedIngestionQueue:
    def __init__(self, handler, debounce_seconds: float = 3.0):
        self.handler = handler
        self.debounce_seconds = debounce_seconds
        self._pending: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, path: str, action: str, delay: float | None = None) -> None:
        if not is_allowed_file(path):
            return
        path = normalize_windows_path(path)
        delay_seconds = self.debounce_seconds if delay is None else max(0.0, float(delay))
        due = time.time() + delay_seconds
        with self._lock:
            self._pending[path] = (due, action)

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.time()
            due_items: list[tuple[str, str]] = []
            with self._lock:
                for path, (due, action) in list(self._pending.items()):
                    if due <= now:
                        due_items.append((path, action))
                        del self._pending[path]
            for path, action in due_items:
                try:
                    self.handler(path, action)
                except Exception:
                    pass
            time.sleep(0.25)

    def remove_under(self, path: str | Path) -> None:
        from backend.storage.purger import path_is_within

        with self._lock:
            for pending in list(self._pending.keys()):
                if path_is_within(pending, path):
                    self._pending.pop(pending, None)

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


class _WatchHandler(FileSystemEventHandler):
    def __init__(self, queue: DebouncedIngestionQueue):
        self.queue = queue

    def on_created(self, event):
        if not event.is_directory:
            self.queue.enqueue(event.src_path, "upsert")

    def on_modified(self, event):
        if not event.is_directory:
            self.queue.enqueue(event.src_path, "upsert")

    def on_moved(self, event):
        if not event.is_directory:
            # old path removed, new path ingested
            if getattr(event, "src_path", None):
                self.queue.enqueue(event.src_path, "delete")
            if getattr(event, "dest_path", None):
                self.queue.enqueue(event.dest_path, "upsert")

    def on_deleted(self, event):
        if not event.is_directory:
            self.queue.enqueue(event.src_path, "delete")


class FolderWatcherService:
    def __init__(self, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None, event_bus: IngestionEventBus | None = None):
        self.sqlite_path = sqlite_path
        self.lancedb_dir = lancedb_dir
        self.duckdb_path = duckdb_path
        self.event_bus = event_bus or IngestionEventBus()
        self.observer = Observer()
        self._debouncer = DebouncedIngestionQueue(self._handle_debounced, debounce_seconds=3.0)
        self._watches: dict[str, Any] = {}
        self._stats = {"total": 0, "processed": 0, "current_file": None, "warnings": []}
        self._retry_counts: dict[str, int] = {}
        self._warning_sources: dict[str, str] = {}
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._scan_running = False
        self._rescan_pending = False
        self._scan_cancel = threading.Event()
        self.tracker: IngestionProgressTracker | None = None
        self.jobs = IngestionJobStore(sqlite_path)
        try:
            configured_workers = int(os.environ.get("BRIEFCASE_INGESTION_WORKERS", "0") or "0")
        except Exception:
            configured_workers = 0
        if configured_workers > 0:
            worker_count = configured_workers
        else:
            from backend.ingestion.modes import mode_worker_count

            worker_count = mode_worker_count()
        self.controller = IngestionController(
            processor=self._handle_controller_item,
            event_bus=self.event_bus,
            max_workers=worker_count,
        )
        self._job_done_lock = threading.Lock()
        self._job_done_buffer: list[str] = []

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def _publish(self, type_: str, data: dict[str, Any]) -> None:
        self.event_bus.publish(IngestionEvent(type=type_, data=data))

    def _set_current(self, path: str | None):
        with self._lock:
            self._stats["current_file"] = path

    def _inc_processed(self):
        with self._lock:
            self._stats["processed"] += 1

    def _add_warning(self, msg: str, path: str | None = None):
        text = " ".join(str(msg or "").split()).strip()
        if not text:
            return
        with self._lock:
            if text in self._stats["warnings"]:
                self._stats["warnings"].remove(text)
            self._stats["warnings"].append(text)
            self._stats["warnings"] = self._stats["warnings"][-200:]
            if path:
                self._warning_sources[text] = path

    def clear_warnings_under(self, folder_path: str | Path) -> None:
        try:
            from backend.storage.purger import path_is_within
        except Exception:
            return
        with self._lock:
            kept: list[str] = []
            for msg in self._stats["warnings"]:
                src = self._warning_sources.get(msg, "")
                if src and path_is_within(src, folder_path):
                    self._warning_sources.pop(msg, None)
                else:
                    kept.append(msg)
            self._stats["warnings"] = kept

    def _clear_warnings_for_path(self, path: str) -> None:
        target = normalize_windows_path(path).lower()
        with self._lock:
            kept: list[str] = []
            for msg in self._stats["warnings"]:
                src = str(self._warning_sources.get(msg, "") or "")
                src_norm = normalize_windows_path(src).lower() if src else ""
                if src_norm and src_norm == target:
                    self._warning_sources.pop(msg, None)
                else:
                    kept.append(msg)
            self._stats["warnings"] = kept

    def _load_existing_error_warnings(self) -> None:
        try:
            conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
            try:
                rows = conn.execute(
                    "SELECT path, error_message FROM file_inventory "
                    "WHERE ingestion_status = 'error' AND error_message IS NOT NULL AND error_message != '' "
                    "ORDER BY updated_at DESC LIMIT 200"
                ).fetchall()
            finally:
                conn.close()
        except Exception:
            return
        for row in reversed(rows):
            self._add_warning(format_file_error(str(row["path"]), str(row["error_message"])), str(row["path"]))

    def _folder_for_path(self, path: str) -> str:
        try:
            from backend.storage.purger import path_is_within

            for root in self.watched_paths():
                if path_is_within(path, root):
                    return normalize_windows_path(root)
        except Exception:
            pass
        return ""

    def _handle_debounced(self, path: str, action: str) -> None:
        if not is_allowed_file(path):
            return
        status = self.controller.status()
        if status.get("status") == "paused" or self.controller.is_run_active():
            self._debouncer.enqueue(path, action, delay=1.0)
            return
        folder = self._folder_for_path(path)
        self._job_call(self.jobs.enqueue_items, [(normalize_windows_path(path), action, folder)], processing=True)
        self.controller.start_batch(
            [(path, action, folder)],
            action=action,
            active_folder=folder,
            finalizer=self._finalize_live_batch,
        )

    def _job_call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            return None

    def _record_job_done(self, job_path: str) -> None:
        chunk: list[str] = []
        with self._job_done_lock:
            self._job_done_buffer.append(job_path)
            if len(self._job_done_buffer) >= 50:
                chunk = self._job_done_buffer
                self._job_done_buffer = []
        if chunk:
            self._job_call(self.jobs.mark_done_items, chunk)

    def _flush_job_done_buffer(self) -> None:
        with self._job_done_lock:
            chunk = self._job_done_buffer
            self._job_done_buffer = []
        if chunk:
            self._job_call(self.jobs.mark_done_items, chunk)

    def _handle_controller_item(self, path: str, action: str, *, chunk_batcher: ChunkWriteBatcher | None = None, progress_cb=None) -> dict[str, Any]:
        job_path = normalize_windows_path(path)
        res = self._handle_event(path, action, chunk_batcher=chunk_batcher, progress_cb=progress_cb)
        status = res.get("status") if isinstance(res, dict) else None
        if status == "error":
            self._job_call(self.jobs.mark_error, job_path, str(res.get("error") or res.get("warning") or "ingestion error"))
        elif status == "retry":
            self._job_call(self.jobs.mark_queued, job_path, stage="retry")
        else:
            self._record_job_done(job_path)
        return res if isinstance(res, dict) else {"status": "ok", "path": job_path}

    def _handle_event(self, path: str, action: str, *, chunk_batcher: ChunkWriteBatcher | None = None, progress_cb=None) -> dict[str, Any]:
        if not is_allowed_file(path):
            return {"status": "ignored", "path": str(path)}
        path = normalize_windows_path(path)
        self._set_current(path)
        if action == "delete":
            if progress_cb is not None:
                try:
                    progress_cb(0.5, "Removing file")
                except Exception:
                    pass
            res = purge_file(path, sqlite_path=self.sqlite_path, lancedb_dir=self.lancedb_dir, duckdb_path=self.duckdb_path)
            if progress_cb is not None:
                try:
                    progress_cb(1.0, "Done")
                except Exception:
                    pass
            with self._lock:
                self._retry_counts.pop(path, None)
            self._inc_processed()
            self._publish("file_deleted", {"path": path, "result": res, **self.stats()})
            return res
        try:
            res = ingest_file(
                path,
                sqlite_path=self.sqlite_path,
                lancedb_dir=self.lancedb_dir,
                duckdb_path=self.duckdb_path,
                watched_roots=self.watched_paths(),
                chunk_batcher=chunk_batcher,
                reason="rescan" if action == "reindex" else "",
                progress_cb=progress_cb,
            )
        except Exception as e:
            res = {"status": "error", "path": path, "error": str(e)}
        self._inc_processed()
        if chunk_batcher is not None and chunk_batcher.should_flush():
            self._flush_chunk_batcher(chunk_batcher)
        if res.get("status") == "error":
            error = str(res.get("error") or res.get("warning") or "ingestion error").strip()
            if is_file_lock_error(error):
                with self._lock:
                    attempt = self._retry_counts.get(path, 0) + 1
                    self._retry_counts[path] = attempt
                if attempt <= LOCK_RETRY_MAX_ATTEMPTS:
                    delay = compute_lock_retry_delay(attempt)
                    self._debouncer.enqueue(path, "upsert", delay=delay)
                    self._publish("file_retry", {"path": path, "attempt": attempt, "delay_seconds": delay, "error": error, **self.stats()})
                    return {**res, "status": "retry", "retry_attempt": attempt, "delay_seconds": delay}
                self._add_warning(f"File remained locked after retries: {Path(path).name}", path)
            else:
                self._add_warning(format_file_error(path, error), path)
            with self._lock:
                self._retry_counts.pop(path, None)
        else:
            self._clear_warnings_for_path(path)
            with self._lock:
                self._retry_counts.pop(path, None)
        if res.get("warning"):
            self._add_warning(str(res["warning"]), path)
        self._publish("file_ingested", {"path": path, "result": res, **self.stats()})
        return res

    def _flush_chunk_batcher(self, batcher: ChunkWriteBatcher) -> None:
        try:
            batcher.flush()
        except Exception as e:
            self._mark_batcher_files_pending(batcher.pending_file_ids())
            self._add_warning(f"Could not finish writing indexed text: {e}")

    def _mark_batcher_files_pending(self, file_ids: list[int]) -> None:
        ids = [int(fid) for fid in (file_ids or [])]
        if not ids:
            return
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            for start in range(0, len(ids), 400):
                chunk = ids[start:start + 400]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"UPDATE file_inventory SET ingestion_status='pending', status='pending' WHERE file_id IN ({placeholders})",
                    chunk,
                )
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
        finally:
            conn.close()

    def _plan_residency(self) -> dict[str, Any]:
        try:
            from backend.hardware.planner import cached_hardware_plan

            return (cached_hardware_plan() or {}).get("residency") or {}
        except Exception:
            return {}

    def suspend_model_for_ingestion(self) -> None:
        residency = self._plan_residency()
        if residency.get("chat_during_indexing"):
            return
        try:
            from backend.inference.manager import get_inference_manager

            get_inference_manager().suspend_for_ingestion()
        except Exception:
            pass

    def _shutdown_aux_models(self) -> None:
        if self.controller.state != "idle":
            return
        residency = self._plan_residency()
        if residency.get("aux_resident_on_gpu"):
            return
        try:
            from backend.ingestion.vlm import shutdown_vlm_captioner

            shutdown_vlm_captioner()
        except Exception:
            pass
        try:
            from backend.ingestion.embeddings import shutdown_gpu_embedding_service

            shutdown_gpu_embedding_service()
        except Exception:
            pass
        try:
            from backend.rag.retriever import shutdown_default_reranker

            shutdown_default_reranker()
        except Exception:
            pass

    def _refresh_retrieval_indexes(self) -> None:
        try:
            from backend.storage.lancedb_store import ensure_chunks_indexes

            ensure_chunks_indexes(db_dir=self.lancedb_dir, rebuild_fts=True)
        except Exception:
            pass

    def _finalize_live_batch(self) -> None:
        self._flush_job_done_buffer()
        self._refresh_retrieval_indexes()
        self._shutdown_aux_models()

    def start_batched_batch(self, items: list[Any], *, action: str = "upsert", active_folder: str = "") -> dict[str, Any]:
        resolved = self.controller._resolve_items(items, action, active_folder)
        self._job_call(self.jobs.enqueue_items, resolved, processing=True)
        batcher = ChunkWriteBatcher(self.lancedb_dir, embedder=resolve_embedder())
        batcher.max_files = 48
        self.suspend_model_for_ingestion()

        def processor(path: str, item_action: str, progress_cb=None) -> None:
            self._handle_controller_item(path, item_action, chunk_batcher=batcher, progress_cb=progress_cb)
            if batcher.should_flush():
                self._flush_chunk_batcher(batcher)

        def finalizer() -> None:
            self._flush_chunk_batcher(batcher)
            self._flush_job_done_buffer()
            self._refresh_retrieval_indexes()
            self._shutdown_aux_models()

        return self.controller.start_batch(items, action=action, active_folder=active_folder, processor=processor, finalizer=finalizer)

    def watched_paths(self) -> list[str]:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            return [r["path"] for r in list_watched_folders(conn) if int(r.get("enabled", 1)) == 1]
        finally:
            conn.close()

    def start(self) -> None:
        self._job_call(self.jobs.requeue_stale)
        self._load_existing_error_warnings()
        if not self.observer.is_alive():
            self.observer.start()
        self.refresh_watches()
        # Cold sync runs in the background so the local API/UI starts immediately.
        try:
            self.start_scan()
        except Exception:
            pass
        try:
            self._resume_pending_jobs()
        except Exception:
            pass

    def _resume_pending_jobs(self) -> None:
        if not self.jobs.queued_jobs():
            return

        def run() -> None:
            while self._scan_running or self.controller.state in ("indexing", "paused") or self.controller.is_run_active():
                time.sleep(0.1)
            items = self.jobs.queued_jobs()
            if not items:
                return
            try:
                self.start_batched_batch(items, active_folder=items[0][2])
            except Exception:
                pass

        threading.Thread(target=run, daemon=True, name="resume-ingestion-jobs").start()

    def stop(self) -> None:
        self.cancel_pending()
        try:
            self.controller.shutdown()
        except Exception:
            pass
        self._debouncer.stop()
        try:
            if self.observer.is_alive():
                self.observer.stop()
                self.observer.join(timeout=5)
        except Exception:
            pass

    def cancel_pending(self) -> None:
        with self._scan_lock:
            self._rescan_pending = False
            self._scan_cancel.set()
        try:
            self._debouncer.clear()
        except Exception:
            pass
        self._job_call(self.jobs.clear_queued)

    cancel_scan = cancel_pending

    def reset_progress_stats(self) -> None:
        with self._lock:
            self._stats["total"] = 0
            self._stats["processed"] = 0
            self._stats["current_file"] = None
            self._stats["warnings"] = []
            self._warning_sources.clear()

    def unwatch_path(self, path: str | Path) -> None:
        from backend.storage.purger import canonical_path

        target = canonical_path(path)
        for watched in list(self._watches.keys()):
            if canonical_path(watched) == target:
                try:
                    self.observer.unschedule(self._watches[watched])
                except Exception:
                    pass
                self._watches.pop(watched, None)
        try:
            self._debouncer.remove_under(path)
        except Exception:
            pass
        try:
            self.controller.remove_queued_under(str(path))
        except Exception:
            pass
        self.clear_warnings_under(path)
        with self._lock:
            for retried in list(self._retry_counts.keys()):
                try:
                    from backend.storage.purger import path_is_within

                    if path_is_within(retried, path):
                        self._retry_counts.pop(retried, None)
                except Exception:
                    continue

    stop_watching = unwatch_path

    def refresh_watches(self) -> None:
        wanted = set(self.watched_paths())
        for path in list(self._watches.keys()):
            if path not in wanted:
                try:
                    self.observer.unschedule(self._watches[path])
                except Exception:
                    pass
                del self._watches[path]
        handler = _WatchHandler(self._debouncer)
        for path in wanted:
            if path in self._watches:
                continue
            if not Path(path).is_dir():
                continue
            watch = self.observer.schedule(handler, path, recursive=True)
            self._watches[path] = watch

    def _scan_pass(self, cancel_event: threading.Event) -> None:
        roots = self.watched_paths()
        if not roots:
            self._publish("scan_finished", self.stats())
            return
        # Let any in-flight live batch finish so its worker counters cannot mix
        # with the scan run's phase-scoped progress.
        while self.controller.state in ("indexing", "paused") and not cancel_event.is_set():
            time.sleep(0.05)
        if cancel_event.is_set():
            self._publish("scan_finished", self.stats())
            return
        self.controller.begin_run("discovering")
        valid_roots: list[str] = []
        root_counts: dict[str, int] = {}
        discovered_total = 0
        aborted = False
        for root in roots:
            if cancel_event.is_set():
                aborted = True
                break
            rp = Path(root)
            if not rp.exists() or not rp.is_dir():
                self._add_warning(f"Folder is currently unavailable: {root}", root)
                continue
            root_norm = normalize_windows_path(root)
            count = count_folder_files(root_norm)
            root_counts[root_norm] = int(count)
            valid_roots.append(root_norm)
            discovered_total += int(count)
            self.controller.update_run_discovered(discovered_total)
        if aborted or cancel_event.is_set():
            if self.controller.is_run_active():
                self.controller.finish_run()
            self._publish("scan_finished", self.stats())
            return

        pass_total = sum(root_counts.values())
        self.controller.set_run_phase("scanning", total_files=pass_total, processed_files=0)
        processed_offset = 0
        last_summary: dict[str, Any] | None = None
        all_items: list[tuple[str, str, str]] = []
        try:
            for index, root_norm in enumerate(valid_roots):
                has_more = index < len(valid_roots) - 1
                if cancel_event.is_set():
                    aborted = True
                    break
                while self.controller.state == "paused" and not cancel_event.is_set():
                    time.sleep(0.1)
                if cancel_event.is_set():
                    aborted = True
                    break
                folder_offset = processed_offset
                scan_id = self.controller.begin_scan(root_norm, progress_offset=folder_offset)
                self.controller.update_scan_progress(
                    scan_id,
                    phase="discovering",
                    total_files=discovered_total,
                    processed_files=folder_offset,
                    current_file=None,
                )
                counts_synced = {"done": False}

                def should_continue(scan_id=scan_id) -> bool:
                    if cancel_event.is_set():
                        return False
                    while self.controller.state == "paused":
                        if cancel_event.is_set():
                            return False
                        time.sleep(0.1)
                    return self.controller.is_current_batch(scan_id) and self.controller.state == "indexing"

                def on_reconcile_progress(payload: dict[str, Any], scan_id=scan_id, folder_offset=folder_offset) -> None:
                    phase = str(payload.get("phase") or "scanning")
                    if phase == "discovering":
                        self.controller.update_scan_progress(
                            scan_id,
                            phase="discovering",
                            total_files=payload.get("discovered"),
                            processed_files=folder_offset,
                            current_file=None,
                        )
                        return
                    total = payload.get("total")
                    if total is not None and not counts_synced["done"]:
                        counts_synced["done"] = True
                        root_total = int(total)
                        if self.tracker is not None:
                            try:
                                self.tracker.set_counts({root_norm: root_total})
                            except Exception:
                                pass
                    self.controller.update_scan_progress(
                        scan_id,
                        total_files=total,
                        processed_files=folder_offset + int(payload.get("scanned") or 0),
                        current_file=payload.get("current_file"),
                        phase="scanning",
                    )

                try:
                    reconciler = Reconciler(sqlite_path=self.sqlite_path)
                    result = reconciler.reconcile_folder(
                        root_norm,
                        progress_cb=on_reconcile_progress,
                        should_continue=should_continue,
                    )
                except ReconcileAborted:
                    aborted = True
                    break
                except Exception as e:
                    self._add_warning(f"Reconcile failed for {root_norm}: {e}", root_norm)
                    processed_offset = folder_offset
                    self.controller.finish_scan(scan_id, processed_files=processed_offset)
                    continue

                for err_path, err_msg in result.errors:
                    self._add_warning(f"Could not read {Path(err_path).name}: {err_msg}", err_path)
                summary = summarize_reconcile(result, root_norm)
                last_summary = summary
                root_total = int(result.scanned)
                if self.tracker is not None:
                    try:
                        self.tracker.set_counts({root_norm: root_total})
                    except Exception:
                        pass
                all_items.extend(delta_items(result, root_norm))
                processed_offset = folder_offset + root_total
                self.controller.finish_scan(scan_id, processed_files=processed_offset)
                if not has_more and not all_items:
                    self.controller.finish_run()
                    self._publish("progress", {**self.controller.status(), "message": "All files up to date", "summary": summary.get("summary")})

            if not aborted and all_items:
                while self.controller.state == "paused" and not cancel_event.is_set():
                    time.sleep(0.1)
                if cancel_event.is_set():
                    aborted = True
            if not aborted and all_items:
                self.controller.set_run_phase(
                    "processing",
                    total_files=len(all_items),
                    processed_files=0,
                    active_folder=all_items[0][2],
                )
                batcher = ChunkWriteBatcher(self.lancedb_dir, embedder=resolve_embedder())
                self.suspend_model_for_ingestion()
                self._job_call(self.jobs.enqueue_items, all_items, processing=True)

                def processor(path: str, item_action: str, b=batcher, progress_cb=None) -> None:
                    self._handle_controller_item(path, item_action, chunk_batcher=b, progress_cb=progress_cb)
                    if b.should_flush():
                        self._flush_chunk_batcher(b)

                def finalizer(b=batcher) -> None:
                    self.controller.set_run_phase("finalizing")
                    self._flush_chunk_batcher(b)
                    self._flush_job_done_buffer()
                    self._refresh_retrieval_indexes()
                    self._shutdown_aux_models()

                try:
                    self.controller.start_batch(
                        all_items,
                        action="upsert",
                        active_folder=all_items[0][2],
                        processor=processor,
                        finalizer=finalizer,
                    )
                    self.controller.wait()
                finally:
                    self._flush_chunk_batcher(batcher)
                    self._flush_job_done_buffer()
                if cancel_event.is_set():
                    aborted = True
            if last_summary is not None:
                self._publish("scan_finished", {**self.stats(), "summary": last_summary.get("summary"), **last_summary})
        finally:
            if self.controller.is_run_active():
                self.controller.finish_run()
        if aborted:
            self._publish("scan_finished", self.stats())

    def start_scan(self) -> None:
        with self._scan_lock:
            if self._scan_running:
                self._rescan_pending = True
                return
            self._scan_running = True
            self._rescan_pending = False
            cancel_event = threading.Event()
            self._scan_cancel = cancel_event
        threading.Thread(target=self._scan_loop, args=(cancel_event,), daemon=True, name="folder-scan").start()

    def _scan_loop(self, cancel_event: threading.Event) -> None:
        restart = False
        try:
            while True:
                if cancel_event.is_set():
                    break
                try:
                    self._scan_pass(cancel_event)
                except Exception as e:
                    self._add_warning(f"Folder scan failed: {e}")
                    try:
                        if self.controller.state != "idle":
                            self.controller.cancel()
                    except Exception:
                        pass
                    self._publish("scan_finished", {**self.stats(), "error": str(e)})
                with self._scan_lock:
                    if cancel_event.is_set():
                        break
                    if self._rescan_pending:
                        self._rescan_pending = False
                        continue
                    return
        finally:
            with self._scan_lock:
                if self._scan_cancel is cancel_event:
                    self._scan_running = False
                    if self._rescan_pending and cancel_event.is_set():
                        self._rescan_pending = False
                        restart = True
            if restart:
                self.start_scan()

