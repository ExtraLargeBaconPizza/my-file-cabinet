from __future__ import annotations

from pathlib import Path

import backend.ingestion.watcher as watcher_module
from backend.ingestion.watcher import (
    FolderWatcherService,
    compute_lock_retry_delay,
    is_file_lock_error,
)


def test_lock_retry_delay_uses_bounded_exponential_backoff():
    assert compute_lock_retry_delay(1) == 1.0
    assert compute_lock_retry_delay(2) == 2.0
    assert compute_lock_retry_delay(3) == 4.0
    assert compute_lock_retry_delay(4) == 8.0
    assert compute_lock_retry_delay(10) == 30.0
    assert is_file_lock_error("PermissionError: The process cannot access the file because it is being used by another process")
    assert is_file_lock_error("WinError 32: sharing violation")
    assert not is_file_lock_error("UnicodeDecodeError")


def test_watcher_surfaces_ingestion_errors_as_warnings(tmp_path: Path, monkeypatch):
    broken = tmp_path / "patient.json"
    broken.write_text("{}", encoding="utf-8")
    service = FolderWatcherService()
    service._debouncer.stop()

    class FakeDebouncer:
        def enqueue(self, *args, **kwargs):
            return None

        def stop(self):
            return None

    service._debouncer = FakeDebouncer()
    monkeypatch.setattr(service, "watched_paths", lambda: [str(tmp_path)])
    monkeypatch.setattr(
        watcher_module,
        "ingest_file",
        lambda *args, **kwargs: {
            "status": "error",
            "path": str(broken),
            "error": "Mismatch Type Error: cannot store nested value",
        },
    )

    result = service._handle_event(str(broken), "upsert")

    assert result["status"] == "error"
    warnings = service.stats()["warnings"]
    assert any("Could not process patient.json" in w and "nested value" in w for w in warnings)
    assert len(warnings) == 1


def test_watcher_schedules_exponential_retries_for_locked_files(tmp_path: Path, monkeypatch):
    locked = tmp_path / "2024_Q3_Financials.xlsx"
    locked.write_text("locked", encoding="utf-8")
    service = FolderWatcherService()
    service._debouncer.stop()
    calls: list[tuple[str, str, float | None]] = []

    class FakeDebouncer:
        def enqueue(self, path: str, action: str, delay: float | None = None):
            calls.append((path, action, delay))

        def stop(self):
            return None

    service._debouncer = FakeDebouncer()
    monkeypatch.setattr(service, "watched_paths", lambda: [str(tmp_path)])
    monkeypatch.setattr(
        watcher_module,
        "ingest_file",
        lambda *args, **kwargs: {
            "status": "error",
            "path": str(locked),
            "error": "PermissionError: WinError 32 sharing violation",
        },
    )

    service._handle_event(str(locked), "upsert")
    service._handle_event(str(locked), "upsert")

    assert len(calls) == 2
    assert calls[0][1] == "upsert"
    assert calls[0][2] == compute_lock_retry_delay(1)
    assert calls[1][2] == compute_lock_retry_delay(2)
    assert Path(calls[0][0]) == locked.resolve()


def test_watcher_lock_retry_keeps_job_queued_for_resume(tmp_path: Path, monkeypatch):
    locked = tmp_path / "locked.xlsx"
    locked.write_text("locked", encoding="utf-8")
    service = FolderWatcherService()
    service._debouncer.stop()
    job_calls: list[tuple[str, str, str]] = []

    class FakeDebouncer:
        def enqueue(self, *args, **kwargs):
            return None

        def stop(self):
            return None

    class FakeJobs:
        def mark_queued(self, path: str, *, stage: str = "queued"):
            job_calls.append(("mark_queued", path, stage))

        def mark_done(self, path: str):
            job_calls.append(("mark_done", path, ""))

        def mark_error(self, path: str, error: str):
            job_calls.append(("mark_error", path, error))

        def mark_done_items(self, paths):
            job_calls.append(("mark_done_items", ",".join(paths), ""))

    service._debouncer = FakeDebouncer()
    service.jobs = FakeJobs()
    monkeypatch.setattr(service, "watched_paths", lambda: [str(tmp_path)])
    monkeypatch.setattr(
        watcher_module,
        "ingest_file",
        lambda *args, **kwargs: {
            "status": "error",
            "path": str(locked),
            "error": "PermissionError: WinError 32 sharing violation",
        },
    )

    result = service._handle_controller_item(str(locked), "upsert")

    assert result["status"] == "retry"
    assert [name for name, _, _ in job_calls] == ["mark_queued"]
    assert job_calls[0][2] == "retry"
    assert Path(job_calls[0][1]) == locked.resolve()
