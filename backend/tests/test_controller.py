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
