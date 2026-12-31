from __future__ import annotations

import httpx

from backend.ingestion import embeddings as emb


def test_gpu_embedding_service_splits_batches_on_http_400(monkeypatch):
    calls: list[list[str]] = []

    class FakeResponse:
        def __init__(self, status_code: int, data: dict | None = None):
            self.status_code = status_code
            self._data = data or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                request = httpx.Request("POST", "http://127.0.0.1:9999/v1/embeddings")
                response = httpx.Response(self.status_code, request=request)
                raise httpx.HTTPStatusError("bad request", request=request, response=response)

        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            batch = list((json or {}).get("input") or [])
            calls.append(batch)
            if len(batch) > 1:
                return FakeResponse(400)
            return FakeResponse(200, {"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    monkeypatch.setattr(httpx, "Client", FakeClient)
    service = emb.GpuEmbeddingService(port=9999)
    service._ensure_started = lambda *args, **kwargs: True

    vectors = service.embed_texts(["alpha", "beta", "gamma"])

    assert len(vectors) == 3
    assert any(len(batch) == 1 for batch in calls)
    assert all(len(vec) == emb.EMBED_DIM for vec in vectors)
