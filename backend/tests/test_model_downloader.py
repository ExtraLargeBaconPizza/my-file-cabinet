from __future__ import annotations

import asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import system as system_api
from backend.inference.downloader import ModelDownloader, compute_progress_snapshot


def test_progress_snapshot_reports_speed_and_eta():
    snapshot = compute_progress_snapshot(
        downloaded_bytes=4 * 1024 ** 3,
        total_bytes=8 * 1024 ** 3,
        elapsed_seconds=100.0,
        status="downloading",
    )
    assert snapshot["downloaded_bytes"] == 4 * 1024 ** 3
    assert snapshot["total_bytes"] == 8 * 1024 ** 3
    assert snapshot["status"] == "downloading"
    assert snapshot["percent"] == 50.0
    assert snapshot["speed_mbps"] > 40
    assert snapshot["eta_seconds"] == 100


def test_download_progress_sse_reports_progress_fields(monkeypatch):
    snapshot = compute_progress_snapshot(
        downloaded_bytes=2 * 1024 ** 3,
        total_bytes=4 * 1024 ** 3,
        elapsed_seconds=50.0,
        status="downloading",
    )

    class FakeDownloader:
        async def events(self):
            yield {**snapshot, "model_id": "qwen2.5:14b-instruct-q4_k_m", "verified": False}

    class FakeManager:
        downloader = FakeDownloader()

    monkeypatch.setattr(system_api, "get_inference_manager", lambda: FakeManager())
    app = FastAPI()
    app.include_router(system_api.router)
    client = TestClient(app)
    with client.stream("GET", "/api/system/models/download/progress") as response:
        assert response.status_code == 200
        first = None
        for line in response.iter_lines():
            if line.startswith("data:"):
                first = line
                break
        assert first is not None
        import json

        payload = json.loads(first[len("data:"):].strip())
        assert payload["status"] == "downloading"
        assert payload["total_bytes"] == 4 * 1024 ** 3
        assert payload["speed_mbps"] > 0
        assert payload["eta_seconds"] == 50
        assert payload["percent"] == 50.0


def test_downloader_events_emit_snapshot():
    downloader = ModelDownloader()
    downloader._update(downloaded_bytes=1024, total_bytes=4096, speed_mbps=12.5, eta_seconds=3, percent=25.0, status="downloading")

    async def run():
        stream = downloader.events(interval=10)
        first = await stream.__anext__()
        await stream.aclose()
        return first

    snap = asyncio.run(run())
    assert snap["downloaded_bytes"] == 1024
    assert snap["status"] == "downloading"
