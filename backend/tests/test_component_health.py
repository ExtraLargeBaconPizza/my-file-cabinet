from __future__ import annotations

import threading

from backend.health import ComponentHealth


def test_component_health_records_success_and_failure():
    health = ComponentHealth()
    assert health.is_healthy()
    health.record_failure("storage", RuntimeError("disk busy"))
    assert not health.is_healthy("storage")
    assert health.failures() == ["storage"]
    snapshot = health.snapshot()["storage"]
    assert snapshot["ok"] is False
    assert snapshot["error"] == "disk busy"
    assert snapshot["fatal"] is False
    health.record_ok("storage")
    assert health.is_healthy()
    assert health.snapshot()["storage"]["ok"] is True
    assert health.snapshot()["storage"]["error"] is None


def test_component_health_truncates_large_errors_and_copies_snapshots():
    health = ComponentHealth()
    health.record_failure("inference", "x" * 5000, fatal=True)
    entry = health.snapshot()["inference"]
    assert entry["fatal"] is True
    assert len(entry["error"]) <= 1003
    entry["error"] = "mutated"
    assert health.snapshot()["inference"]["error"] != "mutated"


def test_component_health_is_thread_safe():
    health = ComponentHealth()

    def worker(index: int) -> None:
        for step in range(50):
            if (index + step) % 2:
                health.record_ok(f"component-{index}")
            else:
                health.record_failure(f"component-{index}", "boom")
            health.snapshot()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(health.snapshot()) == 8
