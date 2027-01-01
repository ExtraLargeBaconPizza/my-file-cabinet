from __future__ import annotations

import threading
import time
from pathlib import Path

from backend.ingestion.controller import IngestionController


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_pause_resume_processes_every_file_once_without_duplicates(tmp_path: Path):
    files = []
    for i in range(6):
        p = tmp_path / f"doc_{i}.md"
        p.write_text(f"# Doc {i}\ncontent {i}", encoding="utf-8")
        files.append(str(p))

    calls: list[str] = []
    lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    def processor(path: str, action: str = "upsert") -> dict:
        with lock:
            calls.append(path)
        if len(calls) == 1:
            first_entered.set()
            release_first.wait(timeout=3.0)
        return {"status": "indexed"}

    controller = IngestionController(processor=processor)
    controller.start_batch(files)
    assert first_entered.wait(timeout=2.0)

    paused = controller.pause()
    assert paused["status"] == "paused"
    release_first.set()
    assert _wait_for(lambda: len(calls) >= 1)
    time.sleep(0.15)
    # Active file finished, next file must not have started while paused.
    assert len(calls) == 1
    snap = controller.status()
    assert snap["status"] == "paused"
    assert snap["processed_files"] == 1
    assert snap["total_files"] == len(files)
    assert snap["current_file"] is None
    assert snap["percent"] == round((1 / len(files)) * 100.0, 2)

    resumed = controller.resume()
    assert resumed["status"] == "indexing"
    assert controller.wait(timeout=5.0)
    assert controller.status()["status"] == "idle"
    assert controller.status()["processed_files"] == len(files)
    assert controller.status()["percent"] == 100.0
    assert sorted(calls) == sorted(files)
    assert len(calls) == len(files)


def test_cancel_returns_cleanly_to_idle_and_drops_remaining_files(tmp_path: Path):
    files = []
    for i in range(5):
        p = tmp_path / f"file_{i}.txt"
        p.write_text(f"text {i}", encoding="utf-8")
        files.append(str(p))

    calls: list[str] = []
    entered = threading.Event()
    release = threading.Event()

    def processor(path: str) -> dict:
        calls.append(path)
        if len(calls) == 1:
            entered.set()
            release.wait(timeout=3.0)
        return {"status": "indexed"}

    controller = IngestionController(processor=processor)
    controller.start_batch(files)
    assert entered.wait(timeout=2.0)
    cancelled = controller.cancel()
    assert cancelled["status"] == "idle"
    assert cancelled["current_file"] is None
    assert controller.status()["status"] == "idle"
    release.set()
    time.sleep(0.15)
    assert len(calls) == 1
    assert controller.status()["status"] == "idle"
    assert controller.status()["processed_files"] == 0


def test_progress_snapshot_has_required_fields_and_eta():
    def processor(path: str) -> dict:
        time.sleep(0.02)
        return {"status": "indexed"}

    controller = IngestionController(processor=processor)
    snap = controller.start_batch(["a.txt", "b.txt", "c.txt"], active_folder="C:/docs")
    for key in ("status", "total_files", "processed_files", "current_file", "percent", "eta_seconds", "active_folder"):
        assert key in snap
    assert snap["active_folder"] == "C:/docs"
    assert controller.wait(timeout=3.0)
    final = controller.status()
    assert final["status"] == "idle"
    assert final["processed_files"] == 3
    assert final["percent"] == 100.0


def test_progress_phases_keep_frozen_totals_and_stay_active():
    controller = IngestionController(processor=lambda path: {"status": "indexed"})
    controller.begin_run("scanning", total_files=10)

    first_scan = controller.begin_scan("C:/docs/a", progress_offset=0)
    controller.update_scan_progress(first_scan, phase="scanning", total_files=4, processed_files=2)
    snap = controller.status()
    assert snap["status"] == "indexing"
    assert snap["phase"] == "scanning"
    assert snap["total_files"] == 10
    assert snap["processed_files"] == 2
    assert snap["percent"] == 20.0
    assert snap["active_folder"] == "C:/docs/a"
    first_revision = snap["revision"]

    controller.finish_scan(first_scan, processed_files=4)
    second_scan = controller.begin_scan("C:/docs/b", progress_offset=4)
    controller.update_scan_progress(second_scan, phase="scanning", total_files=6, processed_files=5)
    snap2 = controller.status()
    assert snap2["total_files"] == 10
    assert snap2["processed_files"] == 5
    assert snap2["percent"] == 50.0
    assert snap2["active_folder"] == "C:/docs/b"
    assert snap2["revision"] > first_revision

    controller.finish_scan(second_scan, processed_files=10)
    assert controller.status()["status"] == "indexing"
    assert controller.status()["processed_files"] == 10
    assert controller.status()["percent"] == 100.0

    # The next phase is labelled separately and does not imply the prior 100%
    # regressed; the overall run is still active.
    controller.set_run_phase("processing", total_files=2, processed_files=0, active_folder="C:/docs/a")
    processing = controller.status()
    assert processing["status"] == "indexing"
    assert processing["phase"] == "processing"
    assert processing["total_files"] == 2
    assert processing["processed_files"] == 0
    assert processing["percent"] == 0.0
    assert processing["run_id"] == snap["run_id"]
    assert processing["revision"] > snap2["revision"]

    controller.finish_run()
    final = controller.status()
    assert final["status"] == "idle"
    assert final["processed_files"] == 2
    assert final["total_files"] == 2
    assert final["percent"] == 100.0


def test_reconciler_discovery_does_not_change_scan_total():
    controller = IngestionController(processor=lambda path: {"status": "indexed"})
    controller.begin_run("scanning", total_files=5)
    scan_id = controller.begin_scan("C:/docs", progress_offset=0)
    controller.update_scan_progress(scan_id, phase="discovering", total_files=3, processed_files=0)
    discovering = controller.status()
    assert discovering["phase"] == "discovering"
    assert discovering["total_files"] == 5
    assert discovering["discovered_files"] == 3
    controller.update_scan_progress(scan_id, phase="scanning", total_files=4, processed_files=1)
    scanning = controller.status()
    assert scanning["phase"] == "scanning"
    assert scanning["total_files"] == 5
    assert scanning["processed_files"] == 1


def test_retry_result_is_not_counted_as_completed_file():
    calls: list[str] = []

    def processor(path: str) -> dict:
        calls.append(path)
        if len(calls) == 1:
            return {"status": "retry", "path": path}
        return {"status": "indexed", "path": path}

    controller = IngestionController(processor=processor)
    controller.start_batch(["locked.docx"])
    assert controller.wait(timeout=2.0)
    snap = controller.status()
    assert snap["status"] == "idle"
    assert snap["processed_files"] == 0
    assert snap["total_files"] == 0


def test_active_files_stay_stable_with_multiple_workers():
    entered = threading.Event()
    release = threading.Event()

    def processor(path: str) -> dict:
        if len(active_names) < 2:
            with lock:
                active_names.add(path)
            if len(active_names) == 2:
                entered.set()
        release.wait(timeout=3.0)
        return {"status": "indexed"}

    lock = threading.Lock()
    active_names: set[str] = set()
    controller = IngestionController(processor=processor, max_workers=2)
    controller.start_batch(["a.pdf", "b.pdf"])
    assert entered.wait(timeout=2.0)
    snap = controller.status()
    assert len(snap["active_files"]) == 2
    assert {item["path"] for item in snap["active_files"]} == {"a.pdf", "b.pdf"}
    assert snap["current_file"] in {"a.pdf", "b.pdf"}
    revision = snap["revision"]
    release.set()
    assert controller.wait(timeout=3.0)
    final = controller.status()
    assert final["revision"] > revision
    assert final["processed_files"] == 2
    assert final["active_files"] == []


def test_cancelling_run_returns_idle_and_clears_phase():
    controller = IngestionController(processor=lambda path: {"status": "indexed"})
    controller.begin_run("scanning", total_files=4)
    controller.finish_scan(controller.begin_scan("C:/docs", progress_offset=2), processed_files=2)
    cancelled = controller.cancel()
    assert cancelled["status"] == "idle"
    assert cancelled["phase"] == "idle"
    assert cancelled["total_files"] == 0
    assert cancelled["processed_files"] == 0
    assert cancelled["active_files"] == []
    assert not controller.is_run_active()


def test_controller_runs_finalizer_when_batch_finishes():
    from backend.ingestion.controller import IngestionController

    calls: list[str] = []
    controller = IngestionController(processor=lambda path: {"status": "indexed"})
    controller.start_batch(["a.txt", "b.txt"], finalizer=lambda: calls.append("done"))
    assert controller.wait(timeout=3.0)
    time.sleep(0.05)
    assert calls == ["done"]


def test_controller_worker_pool_processes_batch_concurrently():
    from backend.ingestion.controller import IngestionController

    lock = threading.Lock()
    active = {"n": 0, "max": 0}
    calls: list[str] = []

    def processor(path: str) -> dict:
        with lock:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
            calls.append(path)
        time.sleep(0.05)
        with lock:
            active["n"] -= 1
        return {"status": "indexed"}

    controller = IngestionController(processor=processor, max_workers=3)
    files = [f"f{i}.txt" for i in range(6)]
    controller.start_batch(files)
    assert controller.wait(timeout=5.0)
    assert controller.status()["processed_files"] == len(files)
    assert controller.status()["status"] == "idle"
    assert sorted(calls) == sorted(files)
    assert active["max"] >= 2


def test_active_file_progress_moves_percent_without_completing_file():
    entered = threading.Event()
    release = threading.Event()

    def processor(path: str, progress_cb=None) -> dict:
        progress_cb(0.5, "Embedding 5 of 10")
        entered.set()
        release.wait(timeout=3.0)
        progress_cb(1.0, "Done")
        return {"status": "indexed"}

    controller = IngestionController(processor=processor)
    controller.start_batch(["large.pdf"])
    assert entered.wait(timeout=2.0)
    snap = controller.status()
    assert snap["processed_files"] == 0
    assert snap["total_files"] == 1
    assert snap["percent"] == 50.0
    assert snap["active_files"][0]["path"] == "large.pdf"
    assert snap["active_files"][0]["progress"] == 0.5
    assert snap["active_files"][0]["stage"] == "Embedding 5 of 10"

    release.set()
    assert controller.wait(timeout=3.0)
    final = controller.status()
    assert final["percent"] == 100.0
    assert final["processed_files"] == 1
    assert final["active_files"] == []


def test_single_folder_hint_distinguishes_standalone_batch_from_run():
    controller = IngestionController(processor=lambda path: {"status": "indexed"})
    run = controller.begin_run("scanning", total_files=2, active_folder="C:/docs")
    assert run["run_active"] is True
    assert run["single_folder"] == ""
    controller.finish_run()

    single = controller.start_batch([("C:/docs/a.pdf", "upsert", "C:/docs"), ("C:/docs/b.pdf", "upsert", "C:/docs")])
    assert single["run_active"] is False
    assert single["single_folder"] == "C:/docs"
    assert controller.wait(timeout=3.0)

    mixed = controller.start_batch([("C:/docs/a.pdf", "upsert", "C:/docs"), ("C:/other/b.pdf", "upsert", "C:/other")])
    assert mixed["single_folder"] == ""
    assert controller.wait(timeout=3.0)
