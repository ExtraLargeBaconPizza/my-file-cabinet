from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.hardware import probe as probe_module
from backend.rag import retriever as retriever_module
from backend.rag.llama_reranker import LlamaRerankService, sigmoid
from backend.rag.prompts import get_domain_preset
from backend.rag.retriever import (
    CrossEncoderReranker,
    LocalReranker,
    refusal_threshold_for,
    reranker_status,
    shutdown_default_reranker,
)


def _service(*, transform: str = "sigmoid", results=None, max_chars: int = 6000) -> LlamaRerankService:
    service = LlamaRerankService(Path("model.gguf"), model_name="test-model", score_transform=transform, max_chars=max_chars)
    service.posted = []

    def fake_post(payload):
        service.posted.append(payload)
        if results is not None:
            return {"results": results}
        return {"results": [{"index": 1, "relevance_score": -2.0}, {"index": 0, "relevance_score": 3.0}]}

    service._ensure_started = lambda: True
    service._post = fake_post
    return service


def test_llama_rerank_applies_sigmoid_and_orders_results_by_index():
    service = _service(transform="sigmoid")

    scores = service.score("notice period", ["first doc", "second doc"])

    assert scores == pytest.approx([sigmoid(3.0), sigmoid(-2.0)])
    assert service.posted[0]["query"] == "notice period"
    assert service.posted[0]["documents"] == ["first doc", "second doc"]


def test_llama_rerank_keeps_probability_scores_for_identity_transform():
    service = _service(
        transform="identity",
        results=[{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.1}],
    )

    assert service.score("query", ["a", "b"]) == pytest.approx([0.9, 0.1])


def test_llama_rerank_truncates_long_documents():
    service = _service(results=[{"index": 0, "relevance_score": 0.5}], max_chars=256)

    service.score("q", ["x" * 1000])

    assert len(service.posted[0]["documents"][0]) == 256


def test_llama_rerank_rejects_incomplete_results():
    service = _service(results=[{"index": 0, "relevance_score": 0.5}])

    with pytest.raises(RuntimeError):
        service.score("q", ["a", "b"])


def test_llama_rerank_retries_with_shorter_documents_when_the_server_rejects_the_request():
    import httpx

    service = _service(transform="identity", max_chars=1024)
    attempts: list[int] = []

    def fake_post(payload):
        size = len(payload["documents"][0])
        attempts.append(size)
        if size > 256:
            request = httpx.Request("POST", "http://127.0.0.1:8084/v1/rerank")
            raise httpx.HTTPStatusError("too large", request=request, response=httpx.Response(400, request=request))
        return {"results": [{"index": 0, "relevance_score": 0.5}]}

    service._post = fake_post

    assert service.score("q", ["x" * 5000]) == [0.5]
    assert attempts == [1024, 512, 256]
    assert service.score("q", ["x" * 5000]) == [0.5]
    assert attempts == [1024, 512, 256, 256]


def test_reranker_retries_the_llama_engine_once_after_a_runtime_error(monkeypatch, tmp_path: Path):
    _llama_catalog(monkeypatch, tmp_path)
    loads: list[int] = []

    class FlakyEngine:
        backend = "llama_rerank"

        def __init__(self, failing: bool):
            self.failing = failing

        def score(self, query, texts):
            if self.failing:
                raise RuntimeError("transient server error")
            return [0.9] * len(texts)

        def shutdown(self):
            pass

    def loader(*args, **kwargs):
        loads.append(1)
        return FlakyEngine(failing=len(loads) == 1)

    monkeypatch.setattr(retriever_module, "load_llama_reranker", loader)
    reranker = CrossEncoderReranker()
    assert reranker.backend == "llama_rerank"

    assert reranker.score("indemnity clause", ["Vendor indemnity clause"]) == LocalReranker().score("indemnity clause", ["Vendor indemnity clause"])
    assert reranker.backend == "fallback"
    assert reranker.score("indemnity clause", ["Vendor indemnity clause"]) == [0.9]
    assert reranker.backend == "llama_rerank"
    assert len(loads) == 2


def test_reranker_stops_retrying_after_repeated_llama_engine_failures(monkeypatch, tmp_path: Path):
    _llama_catalog(monkeypatch, tmp_path)
    loads: list[int] = []

    class FailingEngine:
        backend = "llama_rerank"

        def score(self, query, texts):
            raise RuntimeError("server down")

        def shutdown(self):
            pass

    def loader(*args, **kwargs):
        loads.append(1)
        return FailingEngine()

    monkeypatch.setattr(retriever_module, "load_llama_reranker", loader)
    reranker = CrossEncoderReranker()

    for _ in range(3):
        assert reranker.score("indemnity clause", ["Vendor indemnity clause"]) == LocalReranker().score("indemnity clause", ["Vendor indemnity clause"])

    assert len(loads) == 2
    assert reranker.backend == "fallback"
    assert "server down" in reranker.last_error


def test_llama_rerank_raises_when_server_is_unavailable():
    service = LlamaRerankService(Path("model.gguf"))
    service._ensure_started = lambda: False
    service._last_error = "server failed to start"

    with pytest.raises(RuntimeError, match="server failed to start"):
        service.score("q", ["a"])

    assert service.score("q", []) == []


def _llama_catalog(monkeypatch, tmp_path: Path, *, threshold: float = 0.05) -> dict:
    entry = {
        "name": "Qwen3-Reranker-0.6B",
        "filename": "reranker.gguf",
        "max_length": 2048,
        "refusal_threshold": threshold,
        "engine": "llama_rerank",
        "score_transform": "identity",
        "languages": [],
    }
    monkeypatch.setattr(retriever_module, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(retriever_module, "BIN_DIR", tmp_path / "bin")
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "reranker.gguf").write_bytes(b"gguf")
    from backend.hardware import planner as planner_module

    monkeypatch.setattr(planner_module, "cached_hardware_plan", lambda: {"reranker": entry})
    return entry


def test_reranker_uses_llama_engine_from_the_catalog(monkeypatch, tmp_path: Path):
    _llama_catalog(monkeypatch, tmp_path, threshold=0.05)
    loaded: list[dict] = []

    def fake_loader(model_path, **kwargs):
        loaded.append({"path": model_path, **kwargs})
        return SimpleNamespace(score=lambda query, texts: [0.97] * len(texts))

    monkeypatch.setattr(retriever_module, "load_llama_reranker", fake_loader)
    reranker = CrossEncoderReranker()

    assert reranker.backend == "llama_rerank"
    assert loaded == [{"path": tmp_path / "models" / "reranker.gguf", "model_name": "Qwen3-Reranker-0.6B", "score_transform": "identity", "n_ctx": 2048}]
    assert reranker.max_length == 2048
    assert reranker.refusal_threshold == 0.05
    assert reranker.english_only is False
    assert reranker.score("notice period", ["a", "b"]) == [0.97, 0.97]
    status = reranker_status(reranker)
    assert status["backend"] == "llama_rerank"
    assert status["available"] is True
    assert status["degraded"] is False
    assert status["refusal_threshold"] == 0.05
    preset = get_domain_preset("general_business")
    assert refusal_threshold_for(reranker, preset, "notice period", ["a"]) == pytest.approx(0.05)


def test_reranker_falls_back_to_lexical_when_the_llama_engine_fails(monkeypatch, tmp_path: Path):
    _llama_catalog(monkeypatch, tmp_path)

    def failing_loader(*args, **kwargs):
        raise RuntimeError("model load failed")

    monkeypatch.setattr(retriever_module, "load_llama_reranker", failing_loader)
    reranker = CrossEncoderReranker()

    assert reranker.backend == "fallback"
    assert "model load failed" in reranker.last_error
    scores = reranker.score("indemnity clause", ["Vendor indemnity clause", "Vacation policy"])
    assert scores == LocalReranker().score("indemnity clause", ["Vendor indemnity clause", "Vacation policy"])
    assert reranker_status(reranker)["degraded"] is True


def test_shutdown_default_reranker_stops_the_llama_service(monkeypatch, tmp_path: Path):
    stopped: list[bool] = []
    engine = SimpleNamespace(score=lambda query, texts: [0.5], shutdown=lambda: stopped.append(True))
    active = CrossEncoderReranker(model_path=tmp_path / "missing")
    active._model = engine
    monkeypatch.setattr(retriever_module, "_DEFAULT_RERANKER", active)

    shutdown_default_reranker()

    assert stopped == [True]
    assert retriever_module._DEFAULT_RERANKER is None
