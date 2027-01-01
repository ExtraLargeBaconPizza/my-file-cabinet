from __future__ import annotations

import inspect
import threading
import time
from collections import deque
from typing import Any, Callable


STATE_IDLE = "idle"
STATE_INDEXING = "indexing"
STATE_PAUSED = "paused"
STATE_CANCELLED = "cancelled"
STATE_ERROR = "error"
VALID_STATES = {STATE_IDLE, STATE_INDEXING, STATE_PAUSED, STATE_CANCELLED, STATE_ERROR}


class IngestionController:
    """Thread-safe lifecycle controller for background ingestion work.

    A top-level run (scan, process, finalize) owns a phase-scoped progress
    snapshot and stays active until the whole run finishes. Standalone batches
    (live watcher events, retries, rescans) use the worker counters directly.
    Every published snapshot carries a monotonic revision so clients can reject
    older poll/action snapshots.
    """

    def __init__(
        self,
        processor: Callable[..., Any] | None = None,
        *,
        event_bus: Any | None = None,
        handler: Callable[..., Any] | None = None,
        process_fn: Callable[..., Any] | None = None,
        max_workers: int = 1,
    ) -> None:
        self._processor = processor or handler or process_fn
        self._max_workers = max(1, int(max_workers or 1))
        self.event_bus = event_bus
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._state = STATE_IDLE
        self._phase = "idle"
        self._queue: deque[tuple[str, str, str]] = deque()
        self._total = 0
        self._processed = 0
        self._active_items: dict[int, dict[str, Any]] = {}
        self._active_seq = 0
        self._current_file: str | None = None
        self._active_folder = ""
        self._error: str | None = None
        self._batch_id = 0
        self._batch_single_folder = ""
        self._worker: threading.Thread | None = None
        self._workers: list[threading.Thread] = []
        self._gen_active: dict[int, int] = {}
        self._gen_finalizers: dict[int, Callable[[], Any] | None] = {}
        self._cancel_event = threading.Event()
        self._started_at: float | None = None
        self._paused_at: float | None = None
        self._paused_total = 0.0
        self._finalizer: Callable[[], Any] | None = None

        self._run_active = False
        self._run_id = 0
        self._run_phase = "idle"
        self._run_total = 0
        self._run_processed = 0
        self._run_discovered = 0
        self._run_active_folder = ""
        self._run_current_file: str | None = None
        self._run_started_mono: float | None = None
        self._run_started_wall: float | None = None
        self._run_paused_at: float | None = None
        self._run_paused_total = 0.0

        self._revision = 0
        self._started_wall: float | None = None
        self._updated_wall: float = time.time()

    def set_max_workers(self, count: int) -> None:
        with self._lock:
            self._max_workers = max(1, int(count or 1))

    @property
    def state(self) -> str:
        with self._lock:
            if self._run_active and self._state == STATE_IDLE:
                return STATE_INDEXING
            return self._state

    def _publish(self, event_type: str, data: dict[str, Any]) -> None:
        if self.event_bus is None:
            return
        try:
            from backend.ingestion.watcher import IngestionEvent

            self.event_bus.publish(IngestionEvent(type=event_type, data=data))
        except Exception:
            pass

    def _elapsed_locked(self) -> float:
        if self._started_at is None:
            return 0.0
        now = time.monotonic()
        elapsed = now - self._started_at - self._paused_total
        if self._paused_at is not None:
            elapsed -= now - self._paused_at
        return max(0.0, elapsed)

    def _run_elapsed_locked(self) -> float:
        if self._run_started_mono is None:
            return 0.0
        now = time.monotonic()
        elapsed = now - self._run_started_mono - self._run_paused_total
        if self._run_paused_at is not None:
            elapsed -= now - self._run_paused_at
        return max(0.0, elapsed)

    def _active_progress_units_locked(self) -> float:
        total = 0.0
        for item in self._active_items.values():
            try:
                value = float(item.get("progress") or 0.0)
            except Exception:
                value = 0.0
            total += max(0.0, min(1.0, value))
        return total

    def _active_snapshot_locked(self) -> list[dict[str, Any]]:
        items = sorted(self._active_items.values(), key=lambda item: item["started_at"])
        return [
            {
                "path": item["path"],
                "folder": item.get("folder") or "",
                "progress": round(max(0.0, min(1.0, float(item.get("progress") or 0.0))), 4),
                "stage": str(item.get("stage") or ""),
            }
            for item in items
        ]

    def _sync_current_from_active_locked(self) -> None:
        active = sorted(self._active_items.values(), key=lambda item: item["started_at"])
        if active:
            self._current_file = active[0]["path"]
            oldest_folder = active[0].get("folder") or ""
            if oldest_folder:
                self._active_folder = oldest_folder
        else:
            self._current_file = None

    def is_run_active(self) -> bool:
        with self._lock:
            return self._run_active

    def begin_run(self, phase: str = "scanning", *, total_files: int = 0, active_folder: str = "") -> dict[str, Any]:
        with self._cond:
            self._run_active = True
            self._batch_single_folder = ""
            self._run_id += 1
            self._run_phase = phase or "scanning"
            self._run_total = max(0, int(total_files))
            self._run_processed = 0
            self._run_discovered = 0
            self._run_active_folder = active_folder
            self._run_current_file = None
            self._run_started_mono = time.monotonic()
            self._run_started_wall = time.time()
            self._run_paused_at = None
            self._run_paused_total = 0.0
            self._error = None
            self._state = STATE_INDEXING
            self._phase = self._run_phase
            self._started_at = self._run_started_mono
            self._started_wall = self._run_started_wall
            self._paused_at = None
            self._paused_total = 0.0
            self._emit_locked("progress")
            self._cond.notify_all()
            return self._snapshot_locked()

    def set_run_phase(
        self,
        phase: str,
        *,
        total_files: int | None = None,
        processed_files: int | None = None,
        active_folder: str | None = None,
        current_file: str | None = None,
        discovered_files: int | None = None,
    ) -> dict[str, Any]:
        with self._cond:
            if not self._run_active:
                return self._snapshot_locked()
            changed = False
            if self._run_phase != phase:
                self._run_phase = phase
                self._phase = phase
                changed = True
            if total_files is not None and self._run_total != max(0, int(total_files)):
                self._run_total = max(0, int(total_files))
                changed = True
            if processed_files is not None and self._run_processed != max(0, int(processed_files)):
                self._run_processed = max(0, int(processed_files))
                changed = True
            if active_folder is not None and self._run_active_folder != active_folder:
                self._run_active_folder = active_folder
                changed = True
            if current_file is not None and self._run_current_file != current_file:
                self._run_current_file = current_file
                changed = True
            if discovered_files is not None and self._run_discovered != max(0, int(discovered_files)):
                self._run_discovered = max(0, int(discovered_files))
                changed = True
            if changed:
                self._emit_locked("progress")
            return self._snapshot_locked()

    def update_run_discovered(self, count: int) -> dict[str, Any]:
        with self._cond:
            value = max(0, int(count))
            if self._run_active and self._run_discovered != value:
                self._run_discovered = value
                self._emit_locked("progress")
            return self._snapshot_locked()

    def finish_run(self) -> dict[str, Any]:
        with self._cond:
            if not self._run_active:
                return self._snapshot_locked()
            final_total = max(0, int(self._run_total))
            final_processed = final_total if self._state != STATE_ERROR else max(0, int(self._run_processed))
            self._total = final_total
            self._processed = final_processed
            self._active_folder = self._run_active_folder
            self._clear_run_locked()
            if self._state != STATE_ERROR:
                self._state = STATE_IDLE
                self._phase = "idle"
            self._current_file = None
            self._active_items.clear()
            self._started_at = None
            self._started_wall = None
            self._paused_at = None
            self._paused_total = 0.0
            self._emit_locked("error" if self._state == STATE_ERROR else "progress")
            self._cond.notify_all()
            return self._snapshot_locked()

    def _clear_run_locked(self) -> None:
        self._run_active = False
        self._run_phase = "idle"
        self._run_total = 0
        self._run_processed = 0
        self._run_discovered = 0
        self._run_active_folder = ""
        self._run_current_file = None
        self._run_started_mono = None
        self._run_started_wall = None
        self._run_paused_at = None
        self._run_paused_total = 0.0

    def _snapshot_locked(self) -> dict[str, Any]:
        run_active = bool(self._run_active)
        if self._run_active:
            status = self._state
            if status == STATE_IDLE:
                status = STATE_INDEXING
            phase = self._run_phase
            total = max(0, int(self._run_total))
            processing = phase == "processing"
            if processing:
                active_files = self._active_snapshot_locked()
                processed = max(0, int(self._processed))
                progress_units = float(processed) + self._active_progress_units_locked()
                current_file = self._current_file
                active_folder = (
                    active_files[0].get("folder")
                    if active_files and active_files[0].get("folder")
                    else self._run_active_folder
                )
            elif phase == "finalizing":
                active_files = []
                processed = max(0, int(self._run_processed))
                progress_units = float(processed)
                current_file = None
                active_folder = self._run_active_folder
            else:
                active_files = []
                processed = max(0, int(self._run_processed))
                progress_units = float(processed)
                current_file = self._run_current_file
                active_folder = self._run_active_folder
            if total > 0:
                processed = min(processed, total)
                progress_units = min(progress_units, float(total))
            elapsed = self._run_elapsed_locked() if status in (STATE_INDEXING, STATE_PAUSED, STATE_ERROR) else 0.0
            discovered = max(0, int(self._run_discovered))
            queued = len(self._queue)
            started_wall = self._run_started_wall
        else:
            status = self._state
            phase = self._phase
            total = max(0, int(self._total))
            processed = max(0, int(self._processed))
            active_files = self._active_snapshot_locked()
            progress_units = float(processed) + self._active_progress_units_locked()
            current_file = self._current_file
            active_folder = self._active_folder
            elapsed = self._elapsed_locked() if status in (STATE_INDEXING, STATE_PAUSED, STATE_ERROR) else 0.0
            discovered = 0
            queued = len(self._queue)
            started_wall = self._started_wall
        if total > 0:
            progress_units = min(max(0.0, progress_units), float(total))
        percent = round((progress_units / total) * 100.0, 2) if total > 0 else 0.0
        eta_seconds = 0
        if status == STATE_INDEXING and progress_units > 0 and total > progress_units and elapsed > 0:
            eta_seconds = int(round((elapsed / progress_units) * (total - progress_units)))
        return {
            "status": status,
            "phase": phase,
            "total_files": total,
            "processed_files": processed,
            "current_file": current_file,
            "active_files": active_files,
            "percent": percent,
            "eta_seconds": eta_seconds,
            "elapsed_seconds": round(elapsed, 2),
            "discovered_files": discovered,
            "queued_files": queued,
            "active_folder": active_folder,
            "run_active": run_active,
            "single_folder": "" if run_active else self._batch_single_folder,
            "revision": self._revision,
            "run_id": self._run_id,
            "started_at": started_wall,
            "updated_at": self._updated_wall,
        }

    def _emit_locked(self, event_type: str = "progress") -> None:
        self._revision += 1
        self._updated_wall = time.time()
        self._publish(event_type, self._snapshot_locked())

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def snapshot(self) -> dict[str, Any]:
        return self.status()

    get_status = status

    def _resolve_items(
        self,
        files: list[Any] | tuple[Any, ...] | str,
        action: str,
        active_folder: str,
    ) -> list[tuple[str, str, str]]:
        if isinstance(files, (str, bytes)):
            files = [files]
        items: list[tuple[str, str, str]] = []
        for entry in files or []:
            if isinstance(entry, (tuple, list)):
                if len(entry) >= 3:
                    path, item_action, folder = entry[0], entry[1], entry[2]
                elif len(entry) == 2:
                    path, item_action = entry[0], entry[1]
                    folder = active_folder
                else:
                    path, item_action, folder = entry[0], action, active_folder
            else:
                path, item_action, folder = entry, action, active_folder
            items.append((str(path), str(item_action or action), str(folder or "")))
        return items

    def start_batch(
        self,
        files: list[Any] | tuple[Any, ...] | str,
        *,
        action: str = "upsert",
        active_folder: str = "",
        processor: Callable[..., Any] | None = None,
        blocking: bool = False,
        finalizer: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        items = self._resolve_items(files, action, active_folder)
        with self._cond:
            if processor is not None:
                self._processor = processor
            worker_alive = self._gen_active.get(self._batch_id, 0) > 0
            if worker_alive and self._state in (STATE_INDEXING, STATE_PAUSED) and not (
                self._run_active and self._run_phase != "processing"
            ):
                if items:
                    if self._batch_single_folder and any(
                        item[2] and item[2] != self._batch_single_folder for item in items
                    ):
                        self._batch_single_folder = ""
                    self._queue.extend(items)
                    self._total += len(items)
                    self._emit_locked("progress")
                snapshot = self._snapshot_locked()
                start_worker = None
                gen = None
                proc = None
                cancel_event = None
            else:
                self._batch_id += 1
                gen = self._batch_id
                self._queue = deque(items)
                self._total = len(items)
                self._processed = 0
                self._active_items.clear()
                self._current_file = None
                self._active_folder = items[0][2] if items else active_folder
                folders = {item[2] for item in items if item[2]}
                self._batch_single_folder = next(iter(folders)) if len(folders) == 1 else ""
                self._error = None
                self._state = STATE_INDEXING if items else STATE_IDLE
                self._phase = "processing" if items else "idle"
                self._cancel_event = threading.Event()
                cancel_event = self._cancel_event
                self._started_at = time.monotonic()
                self._started_wall = time.time()
                self._paused_at = None
                self._paused_total = 0.0
                proc = self._processor
                self._finalizer = finalizer
                self._emit_locked("progress")
                snapshot = self._snapshot_locked()
                start_worker = self._spawn_workers_locked(gen, proc, cancel_event, finalizer) if items else None
        if start_worker:
            for thread in start_worker:
                thread.start()
        if blocking:
            self.wait()
        return snapshot

    def begin_scan(self, folder: str = "", *, progress_offset: int | None = None) -> int:
        with self._cond:
            if not self._run_active:
                self.begin_run("scanning", total_files=0, active_folder=folder)
            self._batch_id += 1
            scan_id = self._batch_id
            self._queue = deque()
            self._total = 0
            self._processed = 0
            self._active_items.clear()
            self._active_folder = folder
            self._run_active_folder = folder
            self._run_current_file = None
            self._run_phase = "scanning"
            self._error = None
            self._state = STATE_INDEXING
            self._phase = "scanning"
            self._cancel_event = threading.Event()
            if progress_offset is not None:
                self._run_processed = max(0, int(progress_offset))
            elif self._run_phase != "scanning":
                self._run_processed = 0
            self._emit_locked("progress")
            self._cond.notify_all()
            return scan_id

    def is_current_batch(self, batch_id: int) -> bool:
        with self._lock:
            return self._batch_id == batch_id and self._state in (STATE_INDEXING, STATE_PAUSED)

    def update_scan_progress(
        self,
        scan_id: int,
        *,
        total_files: int | None = None,
        processed_files: int | None = None,
        current_file: str | None = None,
        phase: str | None = None,
    ) -> None:
        with self._cond:
            if self._batch_id != scan_id or not self._run_active:
                return
            changed = False
            new_phase = phase or self._run_phase
            if new_phase == "discovering":
                if self._run_phase != "discovering":
                    self._run_phase = "discovering"
                    self._phase = "discovering"
                    changed = True
                if total_files is not None:
                    discovered = max(self._run_discovered, max(0, int(total_files)))
                    if discovered != self._run_discovered:
                        self._run_discovered = discovered
                        changed = True
            else:
                if self._run_phase != "scanning":
                    self._run_phase = "scanning"
                    self._phase = "scanning"
                    changed = True
                if processed_files is not None:
                    processed = max(self._run_processed, int(processed_files))
                    if processed != self._run_processed:
                        self._run_processed = processed
                        changed = True
            if current_file != self._run_current_file:
                self._run_current_file = current_file
                changed = True
            if changed:
                self._emit_locked("progress")

    def finish_scan(self, scan_id: int, *, processed_files: int | None = None) -> dict[str, Any]:
        with self._cond:
            if self._batch_id != scan_id or not self._run_active:
                return self._snapshot_locked()
            was_paused = self._state == STATE_PAUSED
            if processed_files is not None:
                self._run_processed = max(self._run_processed, max(0, int(processed_files)))
            self._run_current_file = None
            self._queue.clear()
            self._current_file = None
            self._state = STATE_PAUSED if was_paused else STATE_INDEXING
            self._phase = self._run_phase
            self._emit_locked("progress")
            self._cond.notify_all()
            return self._snapshot_locked()

    enqueue_batch = start_batch
    submit = start_batch

    def enqueue(
        self,
        files: list[Any] | tuple[Any, ...] | str,
        *,
        action: str = "upsert",
        active_folder: str = "",
        processor: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        return self.start_batch(files, action=action, active_folder=active_folder, processor=processor)

    def _invoke(self, processor: Callable[..., Any] | None, path: str, action: str, progress_cb=None) -> Any:
        if processor is None:
            raise RuntimeError("No ingestion processor configured")
        try:
            sig = inspect.signature(processor)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.name != "progress_cb"
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            accepts_progress = "progress_cb" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            kwargs = {"progress_cb": progress_cb} if accepts_progress and progress_cb is not None else {}
            if has_varargs or len(positional) >= 2:
                return processor(path, action, **kwargs)
            return processor(path, **kwargs)
        try:
            return processor(path, action)
        except TypeError:
            return processor(path)

    def _spawn_workers_locked(
        self,
        gen: int,
        processor: Callable[..., Any] | None,
        cancel_event: threading.Event,
        finalizer: Callable[[], Any] | None = None,
    ) -> list[threading.Thread]:
        count = self._max_workers
        self._gen_active[gen] = count
        self._gen_finalizers[gen] = finalizer
        self._workers = [t for t in self._workers if t.is_alive()]
        threads: list[threading.Thread] = []
        for index in range(count):
            thread = threading.Thread(
                target=self._worker_loop,
                args=(gen, processor, cancel_event),
                daemon=True,
                name=f"ingestion-controller-{gen}-{index}",
            )
            threads.append(thread)
        self._workers.extend(threads)
        self._worker = threads[0] if threads else None
        return threads

    def _worker_exit(self, gen: int) -> None:
        finalizer: Callable[[], Any] | None = None
        with self._cond:
            remaining = self._gen_active.get(gen, 1) - 1
            if remaining <= 0:
                self._gen_active.pop(gen, None)
                finalizer = self._gen_finalizers.get(gen)
                if finalizer is None:
                    self._gen_finalizers.pop(gen, None)
                    self._cond.notify_all()
            else:
                self._gen_active[gen] = remaining
        if finalizer is not None:
            try:
                finalizer()
            except Exception:
                pass
            finally:
                with self._cond:
                    self._gen_finalizers.pop(gen, None)
                    self._cond.notify_all()

    def _worker_loop(self, gen: int, processor: Callable[..., Any] | None, cancel_event: threading.Event) -> None:
        try:
            while True:
                with self._cond:
                    if self._batch_id != gen or cancel_event.is_set():
                        break
                    if self._state == STATE_PAUSED:
                        self._cond.wait(timeout=0.1)
                        continue
                    if self._state != STATE_INDEXING:
                        break
                    if not self._queue:
                        if self._gen_active.get(gen, 0) <= 1:
                            self._state = STATE_IDLE
                            self._phase = "idle"
                            self._active_items.clear()
                            self._current_file = None
                            self._emit_locked("progress")
                            self._cond.notify_all()
                        break
                    path, action, folder = self._queue.popleft()
                    self._active_seq += 1
                    token = self._active_seq
                    self._active_items[token] = {
                        "path": path,
                        "folder": folder,
                        "started_at": time.time(),
                        "progress": 0.0,
                        "stage": "Preparing",
                    }
                    if folder:
                        self._active_folder = folder
                    self._sync_current_from_active_locked()
                    self._emit_locked("progress")
                last_emit = {"at": 0.0}

                def progress_cb(fraction, stage=None, token=token):
                    try:
                        value = max(0.0, min(1.0, float(fraction)))
                    except Exception:
                        return
                    with self._cond:
                        item = self._active_items.get(token)
                        if item is None:
                            return
                        previous = float(item.get("progress") or 0.0)
                        previous_stage = str(item.get("stage") or "")
                        value = max(previous, value)
                        new_stage = str(stage) if stage else previous_stage
                        if value == previous and new_stage == previous_stage:
                            return
                        item["progress"] = value
                        item["stage"] = new_stage
                        now = time.monotonic()
                        changed_enough = value - previous >= 0.002 or new_stage != previous_stage
                        if not changed_enough or (now - last_emit["at"] < 0.1 and value < 1.0):
                            return
                        last_emit["at"] = now
                        self._emit_locked("progress")

                result = None
                try:
                    result = self._invoke(processor, path, action, progress_cb=progress_cb)
                except Exception as exc:
                    with self._cond:
                        self._active_items.pop(token, None)
                        self._sync_current_from_active_locked()
                        if self._batch_id != gen or cancel_event.is_set():
                            break
                        self._error = str(exc)
                        self._state = STATE_ERROR
                        self._phase = "idle"
                        self._emit_locked("error")
                        self._cond.notify_all()
                    break
                with self._cond:
                    self._active_items.pop(token, None)
                    self._sync_current_from_active_locked()
                    if self._batch_id != gen or cancel_event.is_set():
                        break
                    retry = isinstance(result, dict) and str(result.get("status") or "") == "retry"
                    if retry:
                        self._total = max(self._processed, self._total - 1)
                        if self._run_active and self._run_phase == "processing":
                            self._run_total = max(self._run_processed, self._run_total - 1)
                    else:
                        self._processed += 1
                    self._emit_locked("progress")
                    self._cond.notify_all()
        finally:
            self._worker_exit(gen)

    def remove_queued_under(self, folder_path: str) -> int:
        from backend.storage.purger import path_is_within

        removed = 0
        with self._cond:
            if not self._queue:
                return 0
            kept: deque[tuple[str, str, str]] = deque()
            for item in self._queue:
                if path_is_within(item[0], folder_path):
                    removed += 1
                else:
                    kept.append(item)
            if removed:
                self._queue = kept
                self._total = max(self._processed, self._total - removed)
                if self._run_active and self._run_phase == "processing":
                    self._run_total = max(self._processed, self._run_total - removed)
                self._emit_locked("progress")
                self._cond.notify_all()
        return removed

    def pause(self) -> dict[str, Any]:
        with self._cond:
            if self._state == STATE_INDEXING:
                now = time.monotonic()
                self._state = STATE_PAUSED
                self._paused_at = now
                if self._run_active and self._run_paused_at is None:
                    self._run_paused_at = now
                self._emit_locked("progress")
                self._cond.notify_all()
            return self._snapshot_locked()

    def resume(self) -> dict[str, Any]:
        with self._cond:
            if self._state == STATE_PAUSED:
                now = time.monotonic()
                if self._paused_at is not None:
                    self._paused_total += now - self._paused_at
                    self._paused_at = None
                if self._run_active and self._run_paused_at is not None:
                    self._run_paused_total += now - self._run_paused_at
                    self._run_paused_at = None
                self._state = STATE_INDEXING
                self._emit_locked("progress")
                self._cond.notify_all()
            return self._snapshot_locked()

    def cancel(self) -> dict[str, Any]:
        with self._cond:
            self._cancel_event.set()
            self._queue.clear()
            self._batch_id += 1
            self._state = STATE_IDLE
            self._phase = "idle"
            self._active_items.clear()
            self._current_file = None
            self._total = 0
            self._processed = 0
            self._active_folder = ""
            self._error = None
            self._started_at = None
            self._started_wall = None
            self._paused_at = None
            self._paused_total = 0.0
            self._batch_single_folder = ""
            self._clear_run_locked()
            self._emit_locked("progress")
            self._cond.notify_all()
            return self._snapshot_locked()

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._state in (STATE_INDEXING, STATE_PAUSED) or self._batch_id in self._gen_finalizers:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait(timeout=0.1)
            return True

    wait_until_idle = wait
    join = wait

    def shutdown(self) -> None:
        self.cancel()
        for worker in list(self._workers):
            if worker.is_alive():
                worker.join(timeout=1.0)
