from __future__ import annotations

from backend.ingestion.watcher import FolderWatcherService, IngestionEventBus, IngestionProgressTracker


class IngestionManager:
    def __init__(self) -> None:
        self.event_bus = IngestionEventBus()
        self.watcher = FolderWatcherService(event_bus=self.event_bus)
        self.tracker = IngestionProgressTracker(event_bus=self.event_bus)
        self.watcher.tracker = self.tracker
        self.controller = self.watcher.controller
        self._started = False
        self._warnings: list[str] = []
        self._last_error: str | None = None

    def start(self) -> None:
        if self._started:
            return
        self.watcher.start()
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        self.watcher.stop()
        self._started = False

    def pause_indexing(self) -> dict:
        self.controller.pause()
        return self.progress()

    def resume_indexing(self) -> dict:
        self.controller.resume()
        return self.progress()

    def cancel_indexing(self) -> dict:
        try:
            self.watcher.cancel_pending()
        except Exception:
            pass
        self.controller.cancel()
        try:
            self.watcher.reset_progress_stats()
        except Exception:
            pass
        return self.progress()

    def progress(self) -> dict:
        # Keep this path free of SQLite/filesystem I/O: it runs on the event
        # loop for every SSE update and must stay responsive during ingestion.
        snap = self.controller.status()
        tracker = self.tracker.stats()
        watcher_stats = self.watcher.stats()
        warnings = list(watcher_stats.get("warnings") or []) + list(self._warnings)
        return {
            **snap,
            "tracked_total_files": tracker.get("total_files", 0),
            "folders": tracker.get("folders", []),
            "warnings": warnings,
        }

    def status(self) -> dict:
        s = self.watcher.stats()
        ctrl = self.controller.status()
        if ctrl.get("total_files", 0) > 0 or ctrl.get("status") in ("indexing", "paused", "error"):
            s["total"] = ctrl.get("total_files", 0)
            s["processed"] = ctrl.get("processed_files", 0)
            s["current_file"] = ctrl.get("current_file")
        s["indexing"] = ctrl
        s["indexing_status"] = ctrl.get("status", "idle")
        s["watched_folders"] = self.watcher.watched_paths()
        s["tracked_folders"] = self.tracker.stats()
        # include locally managed warnings (e.g., memory optimization notice)
        extra = list(self._warnings)
        s["warnings"] = (s.get("warnings") or []) + extra
        if self._last_error:
            s["last_error"] = self._last_error
        return s


_MANAGER: IngestionManager | None = None


def get_ingestion_manager() -> IngestionManager:
    from backend.runtime import current_runtime

    runtime = current_runtime()
    if runtime is not None:
        return runtime.ingestion_manager
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = IngestionManager()
    return _MANAGER
