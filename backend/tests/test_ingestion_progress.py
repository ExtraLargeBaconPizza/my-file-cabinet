from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from backend.ingestion.reconciler import ReconcileAborted, Reconciler
from backend.ingestion.watcher import IngestionEventBus, IngestionProgressTracker
from backend.storage import sqlite_store


def test_progress_tracker_multiple_paths_emits_file_counts(tmp_path: Path):
    first = tmp_path / "documents"
    second = tmp_path / "spreadsheets"
    first.mkdir()
    second.mkdir()
    (first / "a.pdf").write_text("a", encoding="utf-8")
    (first / "b.docx").write_text("b", encoding="utf-8")
    (first / "~$locked.docx").write_text("ignored", encoding="utf-8")
    (second / "ledger.xlsx").write_text("c", encoding="utf-8")

    async def run():
        bus = IngestionEventBus()
        queue = await bus.subscribe()
        tracker = IngestionProgressTracker(event_bus=bus)
        snapshot = tracker.add_paths([first, second])
        event = await queue.get()
        await bus.unsubscribe(queue)
        return tracker, snapshot, event

    tracker, snapshot, event = asyncio.run(run())
    assert snapshot["folder_count"] == 2
    assert snapshot["total_files"] == 3
    counts = {item["path"]: item["file_count"] for item in snapshot["folders"]}
    assert counts[str(first)] == 2
    assert counts[str(second)] == 1
    assert event.type == "batch_folders"
    assert event.data["total_files"] == 3
    assert tracker.stats()["total_files"] == 3

    removed = tracker.remove_path(first)
    assert removed["folder_count"] == 1
    assert removed["total_files"] == 1


def test_reconciler_progress_callback_reports_scan_counts(tmp_path: Path):
    root = tmp_path / "docs"
    root.mkdir()
    for i in range(3):
        (root / f"doc_{i}.md").write_text(f"# Doc {i}\ncontent {i}", encoding="utf-8")

    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        sqlite_store.add_watched_folder(conn, str(root.resolve()))
    finally:
        conn.close()

    events: list[dict] = []
    result = Reconciler(sqlite_path=db).reconcile_folder(str(root), progress_cb=events.append)
    assert result.new == 3
    assert any(event["phase"] == "discovering" for event in events)
    scanning_events = [event for event in events if event["phase"] == "scanning"]
    assert scanning_events[0]["total"] == 3
    assert scanning_events[0]["scanned"] == 0
    assert scanning_events[-1]["total"] == 3
    assert scanning_events[-1]["scanned"] == 3
    scanned = [event["scanned"] for event in scanning_events]
    assert scanned == sorted(scanned)
    assert all(event["current_file"] and ("/" in event["current_file"] or "\\" in event["current_file"]) for event in scanning_events[1:])


def test_reconciler_can_abort_scan_without_deleting_orphans(tmp_path: Path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A", encoding="utf-8")
    (root / "b.md").write_text("# B", encoding="utf-8")
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    calls = {"n": 0}

    def should_continue() -> bool:
        calls["n"] += 1
        return calls["n"] <= 1

    try:
        Reconciler(sqlite_path=db).reconcile_folder(str(root), should_continue=should_continue)
        assert False, "expected abort"
    except ReconcileAborted:
        pass


def test_full_scan_uses_controller_progress(monkeypatch, tmp_path: Path):
    import backend.ingestion.watcher as watcher_module
    from backend.ingestion.watcher import FolderWatcherService

    monkeypatch.setenv("BRIEFCASE_INGESTION_WORKERS", "1")

    root = tmp_path / "docs"
    root.mkdir()
    for i in range(4):
        (root / f"doc_{i}.md").write_text(f"# Doc {i}\ncontent {i}", encoding="utf-8")
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        sqlite_store.add_watched_folder(conn, str(root.resolve()))
    finally:
        conn.close()

    entered = threading.Event()
    release = threading.Event()

    def fake_ingest(path, **kwargs):
        if not entered.is_set():
            entered.set()
            release.wait(timeout=3)
        return {"status": "indexed", "path": path}

    monkeypatch.setattr(watcher_module, "ingest_file", fake_ingest)
    service = FolderWatcherService(sqlite_path=db, lancedb_dir=tmp_path / "ldb", duckdb_path=tmp_path / "ddb")
    try:
        worker = threading.Thread(target=service._scan_pass, args=(threading.Event(),), daemon=True)
        worker.start()
        assert entered.wait(timeout=3)
        snap = service.controller.status()
        assert snap["status"] == "indexing"
        assert snap["phase"] == "processing"
        assert snap["total_files"] == 4
        assert snap["processed_files"] == 0
        assert snap["current_file"]
        assert snap["active_folder"] == watcher_module.normalize_windows_path(str(root))
        release.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
        final = service.controller.status()
        assert final["status"] == "idle"
        assert final["processed_files"] == 4
        assert final["total_files"] == 4
        assert service.jobs.stats() == {}
    finally:
        service._debouncer.stop()


def test_persistent_job_store_requeues_and_tracks_states(tmp_path: Path):
    from backend.ingestion.jobs import IngestionJobStore

    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    store = IngestionJobStore(db)
    assert store.enqueue_items([("a.pdf", "upsert", "C:/docs"), ("b.pdf", "upsert", "C:/docs")]) == 2
    store.mark_processing("a.pdf")
    assert store.stats() == {"processing": 1, "queued": 1}
    assert store.requeue_stale() == 1
    assert store.stats() == {"queued": 2}
    store.mark_done("a.pdf")
    store.mark_error("b.pdf", "boom")
    assert store.stats() == {"error": 1}
    assert store.queued_jobs() == []
    store.enqueue_items([("b.pdf", "upsert", "C:/docs")])
    assert store.queued_jobs() == [("b.pdf", "upsert", "C:/docs")]
    assert store.clear_queued() == 1
