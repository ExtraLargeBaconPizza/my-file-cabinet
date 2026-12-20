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
    """Thread-safe lifecycle controller for background ingestion batches.

    The worker processes queued files one at a time. ``pause()`` lets the active
    file finish and then suspends the loop before the next queued file starts.
    ``resume()`` continues from the next queued file. ``cancel()`` clears the
    queue and resets the public state to ``idle`` immediately.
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
        self._current_file: str | None = None
        self._active_folder = ""
        self._error: str | None = None
        self._batch_id = 0
        self._worker: threading.Thread | None = None
        self._workers: list[threading.Thread] = []
        self._gen_active: dict[int, int] = {}
        self._gen_finalizers: dict[int, Callable[[], Any] | None] = {}
        self._cancel_event = threading.Event()
        self._started_at: float | None = None
        self._paused_at: float | None = None
        self._paused_total = 0.0
        self._finalizer: Callable[[], Any] | None = None
        self._pass_active = False
        self._pass_total = 0
        self._pass_processed_offset = 0
        self._pass_started_at: float | None = None
        self._pass_paused_at: float | None = None
        self._pass_paused_total = 0.0

    def set_max_workers(self, count: int) -> None:
        with self._lock:
            self._max_workers = max(1, int(count or 1))

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def set_processor(self, processor: Callable[..., Any]) -> None:
        with self._lock:
            self._processor = processor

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

    def _pass_elapsed_locked(self) -> float:
        if self._pass_started_at is None:
            return 0.0
        now = time.monotonic()
        elapsed = now - self._pass_started_at - self._pass_paused_total
        if self._pass_paused_at is not None:
            elapsed -= now - self._pass_paused_at
        return max(0.0, elapsed)

    def _clear_pass_locked(self) -> None:
        self._pass_active = False
        self._pass_total = 0
        self._pass_processed_offset = 0
        self._pass_started_at = None
        self._pass_paused_at = None
        self._pass_paused_total = 0.0

    def begin_progress_pass(self, total_files: int = 0) -> None:
        with self._cond:
            self._pass_active = True
            self._pass_total = max(0, int(total_files))
            self._pass_processed_offset = 0
            self._pass_started_at = time.monotonic()
            self._pass_paused_at = None
            self._pass_paused_total = 0.0

    def update_progress_pass(
        self,
        *,
        total_files: int | None = None,
        processed_offset: int | None = None,
        emit: bool = True,
    ) -> dict[str, Any]:
        with self._cond:
            if not self._pass_active:
                return self._snapshot_locked()
            changed = False
            if total_files is not None and int(total_files) != self._pass_total:
                self._pass_total = max(0, int(total_files))
                changed = True
            if processed_offset is not None and int(processed_offset) != self._pass_processed_offset:
                self._pass_processed_offset = max(0, int(processed_offset))
                changed = True
            snapshot = self._snapshot_locked()
            if changed and emit:
                self._emit_locked("progress")
            return snapshot

    def end_progress_pass(self) -> None:
        with self._cond:
            if self._pass_active and self._state == STATE_IDLE:
                self._total = self._pass_total
                self._processed = self._pass_total
            self._clear_pass_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        total = int(self._total)
        processed = int(self._processed)
        if self._pass_active:
            total = max(0, int(self._pass_total))
            processed = max(0, int(self._pass_processed_offset) + int(self._processed))
            if total > 0:
                processed = min(processed, total)
            percent = round((processed / total) * 100.0, 2) if total > 0 else 0.0
            eta_seconds = 0
            if self._state == STATE_INDEXING and processed > 0 and total > processed:
                elapsed = self._pass_elapsed_locked()
                eta_seconds = int(round((elapsed / processed) * (total - processed)))
        else:
            percent = round((processed / total) * 100.0, 2) if total > 0 else 0.0
            eta_seconds = 0
            if self._state == STATE_INDEXING and processed > 0 and total > processed:
                elapsed = self._elapsed_locked()
                eta_seconds = int(round((elapsed / processed) * (total - processed)))
        return {
            "status": self._state,
            "phase": self._phase,
            "total_files": total,
            "processed_files": processed,
            "current_file": self._current_file,
            "percent": percent,
            "eta_seconds": eta_seconds,
            "active_folder": self._active_folder,
        }

    def snapshot_locked(self) -> dict[str, Any]:
        return self._snapshot_locked()

    def _emit_locked(self, event_type: str = "progress") -> None:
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
            if worker_alive and self._state in (STATE_INDEXING, STATE_PAUSED):
                if items:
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
                self._current_file = None
                self._active_folder = items[0][2] if items else ""
                self._error = None
                self._state = STATE_INDEXING if items else STATE_IDLE
                self._phase = "processing" if items else "idle"
                self._cancel_event = threading.Event()
                cancel_event = self._cancel_event
                self._started_at = time.monotonic()
                self._paused_at = None
                self._paused_total = 0.0
                proc = self._processor
                self._finalizer = finalizer
                snapshot = self._snapshot_locked()
                self._emit_locked("progress")
                start_worker = self._spawn_workers_locked(gen, proc, cancel_event, finalizer) if items else None
        if start_worker:
            for thread in start_worker:
                thread.start()
        if blocking:
            self.wait()
        return snapshot

    def begin_scan(self, folder: str = "", *, progress_offset: int | None = None) -> int:
        with self._cond:
            self._batch_id += 1
            scan_id = self._batch_id
            self._queue = deque()
            self._total = 0
            self._processed = 0
            self._current_file = None
            self._active_folder = folder
            self._error = None
            self._state = STATE_INDEXING
            self._phase = "scanning"
            self._cancel_event = threading.Event()
            self._started_at = time.monotonic()
            self._paused_at = None
            self._paused_total = 0.0
            if self._pass_active and progress_offset is not None:
                self._pass_processed_offset = max(0, int(progress_offset))
            self._emit_locked("progress")
            self._cond.notify_all()
            return scan_id

    def set_scan_folder(self, folder: str, scan_id: int | None = None) -> None:
        with self._cond:
            if scan_id is not None and self._batch_id != scan_id:
                return
            if self._phase != "scanning":
                return
            self._active_folder = folder
            self._emit_locked("progress")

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
            if self._batch_id != scan_id:
                return
            if phase is not None:
                self._phase = phase
            if total_files is not None:
                self._total = max(0, int(total_files))
            if processed_files is not None:
                self._processed = max(0, int(processed_files))
            self._current_file = current_file
            self._emit_locked("progress")

    def complete_scan(
        self,
        items: list[Any],
        *,
        scan_id: int,
        action: str = "upsert",
        active_folder: str = "",
        processor: Callable[..., Any] | None = None,
        finalizer: Callable[[], Any] | None = None,
        progress_offset: int | None = None,
    ) -> dict[str, Any]:
        resolved = self._resolve_items(items, action, active_folder)
        with self._cond:
            if self._batch_id != scan_id or self._phase != "scanning" or self._cancel_event.is_set():
                return self._snapshot_locked()
            paused = self._state == STATE_PAUSED
            if not resolved:
                self._queue.clear()
                self._state = STATE_IDLE
                self._phase = "idle"
                self._total = 0
                self._processed = 0
                self._current_file = None
                self._active_folder = ""
                self._started_at = None
                self._paused_at = None
                self._paused_total = 0.0
                if self._pass_active and progress_offset is not None:
                    self._pass_processed_offset = max(0, int(progress_offset))
                self._emit_locked("progress")
                self._cond.notify_all()
                return self._snapshot_locked()
            self._queue = deque(resolved)
            self._total = len(resolved)
            self._processed = 0
            self._current_file = None
            self._active_folder = resolved[0][2] or active_folder or self._active_folder
            self._phase = "processing"
            self._state = STATE_PAUSED if paused else STATE_INDEXING
            self._finalizer = finalizer
            if self._pass_active and progress_offset is not None:
                self._pass_processed_offset = max(0, int(progress_offset))
            workers = self._spawn_workers_locked(scan_id, processor or self._processor, self._cancel_event, finalizer)
            snapshot = self._snapshot_locked()
            self._emit_locked("progress")
            if not paused:
                self._cond.notify_all()
        for thread in workers:
            thread.start()
        return snapshot

    def abort_scan(self, scan_id: int, *, progress_offset: int | None = None, emit: bool = True) -> dict[str, Any]:
        with self._cond:
            if self._batch_id != scan_id or self._phase != "scanning":
                return self._snapshot_locked()
            self._queue.clear()
            self._state = STATE_IDLE
            self._phase = "idle"
            self._total = 0
            self._processed = 0
            self._current_file = None
            self._active_folder = ""
            self._started_at = None
            self._paused_at = None
            self._paused_total = 0.0
            if self._pass_active and progress_offset is not None:
                self._pass_processed_offset = max(0, int(progress_offset))
            if emit:
                self._emit_locked("progress")
            self._cond.notify_all()
            return self._snapshot_locked()

    enqueue_batch = start_batch
    submit = start_batch

    def run_batch(
        self,
        files: list[Any] | tuple[Any, ...] | str,
        *,
        action: str = "upsert",
        active_folder: str = "",
        processor: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        return self.start_batch(
            files,
            action=action,
            active_folder=active_folder,
            processor=processor,
            blocking=True,
        )

    def enqueue(
        self,
        files: list[Any] | tuple[Any, ...] | str,
        *,
        action: str = "upsert",
        active_folder: str = "",
        processor: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        return self.start_batch(files, action=action, active_folder=active_folder, processor=processor)

    def _invoke(self, processor: Callable[..., Any] | None, path: str, action: str) -> Any:
        if processor is None:
            raise RuntimeError("No ingestion processor configured")
        try:
            sig = inspect.signature(processor)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or len(positional) >= 2:
                return processor(path, action)
            return processor(path)
        except (TypeError, ValueError):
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
                            self._current_file = None
                            self._emit_locked("progress")
                            self._cond.notify_all()
                        break
                    path, action, folder = self._queue.popleft()
                    self._current_file = path
                    if folder:
                        self._active_folder = folder
                    self._emit_locked("progress")
                try:
                    self._invoke(processor, path, action)
                except Exception as exc:
                    with self._cond:
                        if self._batch_id != gen or cancel_event.is_set():
                            break
                        self._error = str(exc)
                        self._state = STATE_ERROR
                        self._phase = "idle"
                        self._current_file = None
                        self._emit_locked("error")
                        self._cond.notify_all()
                    break
                with self._cond:
                    if self._batch_id != gen or cancel_event.is_set():
                        break
                    self._processed += 1
                    self._current_file = None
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
                self._emit_locked("progress")
                self._cond.notify_all()
        return removed

    def pause(self) -> dict[str, Any]:
        with self._cond:
            if self._state == STATE_INDEXING:
                now = time.monotonic()
                self._state = STATE_PAUSED
                self._paused_at = now
                if self._pass_active and self._pass_paused_at is None:
                    self._pass_paused_at = now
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
                if self._pass_active and self._pass_paused_at is not None:
                    self._pass_paused_total += now - self._pass_paused_at
                    self._pass_paused_at = None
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
            self._current_file = None
            self._total = 0
            self._processed = 0
            self._active_folder = ""
            self._error = None
            self._started_at = None
            self._paused_at = None
            self._paused_total = 0.0
            self._clear_pass_locked()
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
