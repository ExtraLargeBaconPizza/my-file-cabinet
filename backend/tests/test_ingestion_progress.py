from __future__ import annotations

import asyncio
import threading
import time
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


def test_scan_pass_aggregates_progress_across_folders(monkeypatch, tmp_path: Path):
    import backend.ingestion.watcher as watcher_module
    from backend.ingestion.watcher import FolderWatcherService

    monkeypatch.setenv("BRIEFCASE_INGESTION_WORKERS", "1")

    first = tmp_path / "folder_a"
    second = tmp_path / "folder_b"
    first.mkdir()
    second.mkdir()
    for i in range(2):
        (first / f"a_{i}.md").write_text(f"# A {i}\ncontent {i}", encoding="utf-8")
    for i in range(3):
        (second / f"b_{i}.md").write_text(f"# B {i}\ncontent {i}", encoding="utf-8")
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        sqlite_store.add_watched_folder(conn, str(first.resolve()))
        sqlite_store.add_watched_folder(conn, str(second.resolve()))
    finally:
        conn.close()

    def fake_ingest(path, **kwargs):
        time.sleep(0.03)
        return {"status": "indexed", "path": path}

    monkeypatch.setattr(watcher_module, "ingest_file", fake_ingest)
    service = FolderWatcherService(sqlite_path=db, lancedb_dir=tmp_path / "ldb", duckdb_path=tmp_path / "ddb")
    snapshots: list[dict] = []
    done = threading.Event()

    def monitor() -> None:
        while not done.is_set():
            snapshots.append(service.controller.status())
            time.sleep(0.005)

    try:
        watcher = threading.Thread(target=service._scan_pass, args=(threading.Event(),), daemon=True)
        watcher.start()
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        watcher.join(timeout=5)
        assert not watcher.is_alive()
        done.set()
        monitor_thread.join(timeout=2)
        active = [snap for snap in snapshots if snap["status"] == "indexing"]
        assert active
        scan_snaps = [snap for snap in active if snap["phase"] == "scanning"]
        process_snaps = [snap for snap in active if snap["phase"] == "processing"]
        assert scan_snaps and process_snaps
        assert {snap["total_files"] for snap in scan_snaps} == {5}
        scan_processed = [snap["processed_files"] for snap in scan_snaps]
        assert scan_processed == sorted(scan_processed), [
            (snap["phase"], snap["active_folder"], snap["processed_files"], snap["percent"]) for snap in scan_snaps
        ]
        assert {snap["total_files"] for snap in process_snaps} == {5}
        process_processed = [snap["processed_files"] for snap in process_snaps]
        assert process_processed == sorted(process_processed), [
            (snap["phase"], snap["active_folder"], snap["processed_files"], snap["percent"]) for snap in process_snaps
        ]
        assert any("folder_a" in str(snap["active_folder"]) for snap in process_snaps)
        assert any("folder_b" in str(snap["active_folder"]) for snap in process_snaps)
        final = service.controller.status()
        assert final["status"] == "idle"
        assert final["total_files"] == 5
        assert final["processed_files"] == 5
        assert final["percent"] == 100.0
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


def test_scan_to_processing_uses_separate_phase_totals_and_defers_live_events(monkeypatch, tmp_path: Path):
    import backend.ingestion.watcher as watcher_module
    from backend.ingestion.reconciler import ReconcileAction, ReconcileResult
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

    scan_ready = threading.Event()
    release_scan = threading.Event()

    class FakeReconciler:
        def __init__(self, *, sqlite_path=None):
            pass

        def reconcile_folder(self, folder_path, *, progress_cb=None, should_continue=None):
            total = 4
            if progress_cb:
                progress_cb({"phase": "discovering", "discovered": 2, "scanned": 0, "total": None, "current_file": None})
                progress_cb({"phase": "discovering", "discovered": total, "scanned": 0, "total": None, "current_file": None})
                progress_cb({"phase": "scanning", "scanned": 0, "total": total, "current_file": None})
            scan_ready.set()
            release_scan.wait(timeout=3)
            actions = []
            for i in range(total):
                if progress_cb:
                    progress_cb({"phase": "scanning", "scanned": i + 1, "total": total, "current_file": str(root / f"doc_{i}.md")})
                name = "MODIFIED" if i == 1 else "UNCHANGED"
                actions.append(ReconcileAction(name, str(root / f"doc_{i}.md"), file_id=i + 1, reason="test"))
            return ReconcileResult(
                folder_id=1,
                folder_path=str(root),
                actions=actions,
                scanned=total,
                modified=1,
                unchanged=3,
            )

    ingest_entered = threading.Event()
    release_ingest = threading.Event()

    def fake_ingest(path, **kwargs):
        ingest_entered.set()
        release_ingest.wait(timeout=3)
        return {"status": "indexed", "path": path}

    monkeypatch.setattr(watcher_module, "Reconciler", FakeReconciler)
    monkeypatch.setattr(watcher_module, "ingest_file", fake_ingest)
    service = FolderWatcherService(sqlite_path=db, lancedb_dir=tmp_path / "ldb", duckdb_path=tmp_path / "ddb")
    deferred: list[tuple] = []
    monkeypatch.setattr(service._debouncer, "enqueue", lambda path, action, delay=None: deferred.append((path, action, delay)))
    snapshots: list[dict] = []
    done = threading.Event()

    def monitor() -> None:
        while not done.is_set():
            snapshots.append(service.controller.status())
            time.sleep(0.003)

    try:
        worker = threading.Thread(target=service._scan_pass, args=(threading.Event(),), daemon=True)
        watcher_thread = threading.Thread(target=monitor, daemon=True)
        worker.start()
        watcher_thread.start()
        assert scan_ready.wait(timeout=3)
        before_live = service.controller.status()
        snapshots.append(before_live)
        service._handle_debounced(str(root / "doc_0.md"), "upsert")
        assert deferred and deferred[-1][2] == 1.0
        assert service.controller.status()["phase"] in ("discovering", "scanning")
        release_scan.set()
        assert ingest_entered.wait(timeout=3)
        processing = service.controller.status()
        snapshots.append(processing)
        assert processing["status"] == "indexing"
        assert processing["phase"] == "processing"
        assert processing["total_files"] == 1
        assert processing["processed_files"] == 0
        assert processing["active_files"][0]["path"].endswith("doc_1.md")
        assert processing["run_id"] == before_live["run_id"]
        assert processing["revision"] > before_live["revision"]
        release_ingest.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
        done.set()
        watcher_thread.join(timeout=2)
        scan_snaps = [snap for snap in snapshots if snap["phase"] == "scanning" and snap["total_files"] > 0]
        process_snaps = [snap for snap in snapshots if snap["phase"] == "processing"]
        assert scan_snaps and process_snaps
        assert {snap["total_files"] for snap in scan_snaps} == {4}
        assert {snap["total_files"] for snap in process_snaps} == {1}
        assert all(snap["run_id"] == before_live["run_id"] for snap in scan_snaps + process_snaps)
        revisions = [snap["revision"] for snap in snapshots]
        assert revisions == sorted(revisions)
        final = service.controller.status()
        assert final["status"] == "idle"
        assert final["total_files"] == 1
        assert final["processed_files"] == 1
    finally:
        release_scan.set()
        release_ingest.set()
        done.set()
        service._debouncer.stop()


def test_index_file_reports_stage_and_embedding_progress(tmp_path: Path):
    from backend.ingestion.service import ingest_file
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.lancedb_store import init_lancedb

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    sqlite_store.init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    root = tmp_path / "docs"
    root.mkdir()
    path = root / "large.md"
    path.write_text("\n\n".join("word " * 300 for _ in range(12)), encoding="utf-8")

    class SlowEmbedder:
        def version(self) -> str:
            return "test:progress"

        def embed_texts(self, texts, *, progress_cb=None):
            vectors = []
            for index, _ in enumerate(texts, start=1):
                if progress_cb is not None:
                    progress_cb(index, len(texts))
                vectors.append([0.0] * 1024)
            return vectors

    events: list[tuple[float, str]] = []
    result = ingest_file(
        path,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        embedder=SlowEmbedder(),
        progress_cb=lambda value, stage: events.append((value, stage)),
    )
    assert result["status"] in {"indexed", "warning"}
    assert events
    values = [value for value, _ in events]
    assert values == sorted(values)
    assert values[-1] == 1.0 and events[-1][1] == "Done"
    assert any(stage.startswith("Embedding ") and 0.42 < value < 0.90 for value, stage in events)
    assert any(stage == "Saving search index" for _, stage in events)
