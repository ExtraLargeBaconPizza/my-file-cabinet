from __future__ import annotations

import asyncio
from pathlib import Path

from backend.hardware import planner as planner_module


def _selection(*, backend: str = "llama", embedding_filename: str = "Qwen3-Embedding-0.6B-Q8_0.gguf", reranker: dict | None = None) -> dict:
    selection = {
        "embedding_backend": backend,
        "llm": {
            "name": "Test LLM",
            "filename": "llm.gguf",
            "repo_id": "org/llm",
            "size_bytes": 100,
            "files": [{"filename": "llm.gguf", "source_filename": "llm.gguf", "size_bytes": 100}],
        },
        "embedding": {"name": "Test Embed", "filename": embedding_filename, "repo_id": "org/embed", "size_bytes": 50},
        "vlm": {
            "name": "Test VLM",
            "filename": "vlm.gguf",
            "mmproj": "mmproj.gguf",
            "repo_id": "org/vlm",
            "size_bytes": 25,
        },
    }
    if reranker is not None:
        selection["reranker"] = reranker
    return selection


def test_quality_mode_follows_hardware_plan(tmp_path: Path, monkeypatch):
    from backend.ingestion import modes
    from backend.storage import sqlite_store

    monkeypatch.delenv("BRIEFCASE_INDEXING_MODE", raising=False)
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    monkeypatch.setattr(modes, "get_connection", lambda: sqlite_store.get_connection(db))
    modes.reset_indexing_mode_cache()
    try:
        modes.set_indexing_mode("balanced")
        monkeypatch.setattr(planner_module, "cached_hardware_plan", lambda: {"embedding_backend": "llama"})
        assert modes.mode_embedding_backend() == "llama"
        modes.set_indexing_mode("quality")
        monkeypatch.setattr(planner_module, "cached_hardware_plan", lambda: {"embedding_backend": "llama"})
        assert modes.mode_embedding_backend() == "llama"
        monkeypatch.setattr(planner_module, "cached_hardware_plan", lambda: {"embedding_backend": "hash"})
        assert modes.mode_embedding_backend() == "hash"
        modes.set_indexing_mode("fast")
        assert modes.mode_embedding_backend() == "hash"
    finally:
        modes.reset_indexing_mode_cache()


def test_setup_plan_includes_planned_models_and_vlm_everywhere():
    from backend.setup_components import build_setup_items

    low = build_setup_items(_selection())
    assert [item["role"] for item in low] == ["llm", "embedding", "vlm", "vlm_mmproj"]
    assert all(item["filename"] != "llm.gguf" or item["role"] == "llm" for item in low)

    medium = build_setup_items(_selection(embedding_filename="Qwen3-Embedding-0.6B-Q8_0.gguf"))
    assert [item["filename"] for item in medium if item["role"] == "embedding"] == ["Qwen3-Embedding-0.6B-Q8_0.gguf"]
    assert {item["role"] for item in medium} == {"llm", "embedding", "vlm", "vlm_mmproj"}

    high = build_setup_items(_selection(embedding_filename="Qwen3-Embedding-4B-Q8_0.gguf"))
    assert [item["filename"] for item in high if item["role"] == "embedding"] == ["Qwen3-Embedding-4B-Q8_0.gguf"]
    assert "mmproj.gguf" in {item["filename"] for item in high}


def test_setup_plan_includes_every_split_llm_file():
    from backend.setup_components import build_setup_items

    selection = _selection()
    selection["llm"] = {
        "name": "Qwen4 35B-A3B",
        "filename": "part-00001-of-00002.gguf",
        "repo_id": "org/qwen4",
        "size_bytes": 300,
        "files": [
            {"filename": "part-00001-of-00002.gguf", "source_filename": "Q4/part-00001-of-00002.gguf", "size_bytes": 200},
            {"filename": "part-00002-of-00002.gguf", "source_filename": "Q4/part-00002-of-00002.gguf", "size_bytes": 100},
        ],
    }
    items = build_setup_items(selection)
    llm_items = [item for item in items if item["role"] == "llm"]
    assert [item["filename"] for item in llm_items] == ["part-00001-of-00002.gguf", "part-00002-of-00002.gguf"]
    assert all(item["register_active"] is False for item in llm_items)
    assert sum(item["total_bytes"] for item in llm_items) == 300


def test_embedding_service_uses_plan_model_and_adapts_dimension(tmp_path: Path, monkeypatch):
    from backend.ingestion import embeddings

    monkeypatch.setattr(
        planner_module,
        "cached_hardware_plan",
        lambda: {"embedding_backend": "llama", "embedding": {"filename": "Qwen3-Embedding-0.6B-Q8_0.gguf"}},
    )
    monkeypatch.delenv("BRIEFCASE_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("BRIEFCASE_EMBEDDING_BACKEND", raising=False)
    model_path = tmp_path / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    model_path.write_bytes(b"model")
    service = embeddings.GpuEmbeddingService(models_dir=tmp_path, port=8098)
    assert service._resolve_model() == model_path

    fitted = service._fit_dimension([3.0] * 2560)
    assert len(fitted) == 1024
    assert abs(sum(x * x for x in fitted) - 1.0) < 1e-6

    small = service._fit_dimension([1.0] * 512)
    assert len(small) == 1024
    assert all(x > 0 for x in small[:512])
    assert all(x == 0.0 for x in small[512:])


def test_downloader_setup_reuses_existing_files_and_notifies_only_llm(tmp_path: Path):
    from backend.inference.downloader import ModelDownloader

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "llm.gguf").write_bytes(b"x" * 10)
    (models_dir / "vlm.gguf").write_bytes(b"y" * 20)
    downloader = ModelDownloader(models_dir=models_dir)
    ready: list[dict] = []

    def on_ready(**kwargs):
        ready.append(kwargs)
        downloader.mark_ready(
            path=Path(str(kwargs["path"])),
            size_bytes=int(kwargs["size_bytes"]),
            sha256=str(kwargs.get("sha256") or ""),
            model_id=str(kwargs.get("model_id") or ""),
        )

    downloader.on_ready = on_ready
    pre_calls: list[bool] = []

    async def pre_install():
        pre_calls.append(True)
        return {"ok": True}

    items = [
        {"filename": "llm.gguf", "repo_id": "org/llm", "total_bytes": 100, "model_id": "Test LLM", "role": "llm"},
        {"filename": "vlm.gguf", "repo_id": "org/vlm", "total_bytes": 200, "model_id": "Test VLM", "role": "vlm"},
    ]

    async def run():
        await downloader.start_setup(items=items, pre_install=pre_install)
        assert downloader._task is not None
        await downloader._task
        return downloader.snapshot()

    snap = asyncio.run(run())
    assert pre_calls == [True]
    assert snap["status"] == "ready"
    assert snap["setup"] is True
    assert snap["percent"] == 100.0
    assert snap["verified"] is True
    assert [item["status"] for item in snap["files"]] == ["ready", "ready"]
    assert [item["model_id"] for item in ready] == ["Test LLM"]


def test_ocr_detects_rapidocr_fallback_and_reads_text(tmp_path: Path, monkeypatch):
    from backend.ingestion import ocr as ocr_module

    monkeypatch.setenv("BRIEFCASE_OCR_ENGINE", "auto")
    monkeypatch.setattr(ocr_module, "_tesseract_available", lambda: False)
    monkeypatch.setattr(ocr_module, "_rapidocr_available", lambda: True)
    ocr_module.detect_ocr_backend.cache_clear()
    try:
        assert ocr_module.detect_ocr_backend() == "rapidocr"
    finally:
        ocr_module.detect_ocr_backend.cache_clear()

    from PIL import Image

    image_path = tmp_path / "note.png"
    Image.new("RGB", (20, 10), color="white").save(image_path)
    monkeypatch.setattr(ocr_module, "detect_ocr_backend", lambda: "rapidocr")
    monkeypatch.setattr(ocr_module, "_rapidocr_engine", lambda: (lambda image: ([[[[0, 0], [1, 1], [1, 1], [0, 0]], "hello ocr", 0.99]], [])))
    result = ocr_module.ocr_image(image_path)
    assert result.backend == "rapidocr"
    assert result.text == "hello ocr"
    assert result.warning is None


def _reranker_selection(engine: str) -> dict:
    from backend.hardware.probe import load_model_catalog

    entry = next(
        dict(item)
        for item in load_model_catalog()["models"]["reranker"]
        if item.get("engine", "onnx") == engine
    )
    return _selection(reranker=entry)


def test_every_reranker_entry_declares_its_files_and_threshold():
    from backend.hardware.probe import load_model_catalog

    entries = load_model_catalog()["models"]["reranker"]
    assert {entry.get("engine", "onnx") for entry in entries} == {"onnx", "llama_rerank"}
    for entry in entries:
        for key in ("filename", "repo_id", "size_bytes"):
            assert entry.get(key), f"reranker is missing {key}"
        assert int(entry["size_bytes"]) > 0
        assert 0 < float(entry["refusal_threshold"]) < 1
        engine = entry.get("engine", "onnx")
        if engine == "onnx":
            for key in ("source_filename", "tokenizer_filename", "tokenizer_source_filename"):
                assert entry.get(key), f"onnx reranker is missing {key}"
            assert int(entry["tokenizer_size_bytes"]) > 0
            assert entry["tokenizer_filename"] != entry["tokenizer_source_filename"]
            assert entry.get("languages")
        else:
            assert engine == "llama_rerank"
            assert not entry.get("tokenizer_filename")
            assert entry.get("score_transform") in {"identity", "sigmoid"}


def test_setup_plan_downloads_the_cpu_reranker_and_its_tokenizer():
    from backend.setup_components import build_setup_items

    items = build_setup_items(_reranker_selection("onnx"))
    assert [item["role"] for item in items] == ["llm", "embedding", "vlm", "vlm_mmproj", "reranker", "reranker_tokenizer"]

    model = items[4]
    assert model["filename"] == "ms-marco-MiniLM-L6-v2.onnx"
    assert model["source_filename"] == "onnx/model.onnx"
    assert model["repo_id"] == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert model["total_bytes"] == 91011230

    tokenizer = items[5]
    assert tokenizer["filename"] == "ms-marco-MiniLM-L6-v2-tokenizer.json"
    assert tokenizer["source_filename"] == "tokenizer.json"
    assert tokenizer["repo_id"] == model["repo_id"]

    assert model["optional"] is True
    assert tokenizer["optional"] is True
    assert all(not item.get("optional") for item in items[:4])


def test_setup_plan_downloads_the_gpu_reranker():
    from backend.setup_components import build_setup_items

    gpu_items = build_setup_items(_reranker_selection("llama_rerank"))
    assert [item["role"] for item in gpu_items] == ["llm", "embedding", "vlm", "vlm_mmproj", "reranker"]
    gpu_model = gpu_items[4]
    assert gpu_model["filename"] == "qwen3-reranker-0.6b-q8_0.gguf"
    assert gpu_model["repo_id"] == "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"
    assert gpu_model["total_bytes"] == 639153184
    assert gpu_model["optional"] is True


def test_missing_reranker_does_not_count_as_incomplete_setup(tmp_path: Path):
    from backend.setup_components import build_setup_items, setup_missing_items

    items = build_setup_items(_reranker_selection("onnx"))
    empty = tmp_path / "empty-models"

    assert [item["role"] for item in setup_missing_items(items, models_dir=empty, include_optional=False)] == ["llm", "embedding", "vlm", "vlm_mmproj"]
    assert [item["role"] for item in setup_missing_items(items, models_dir=empty)] == ["llm", "embedding", "vlm", "vlm_mmproj", "reranker", "reranker_tokenizer"]


def test_downloader_builds_repository_path_from_source_filename():
    from backend.inference.downloader import ModelDownloader

    downloader = ModelDownloader(models_dir=Path("unused"), base_url="https://example.invalid")
    routed = downloader._build_url(filename="reranker.onnx", repo_id="org/repo", url=None, source_filename="onnx/model.onnx")
    plain = downloader._build_url(filename="plain.gguf", repo_id="org/repo", url=None)

    assert routed == "https://example.invalid/org/repo/resolve/main/onnx/model.onnx"
    assert plain == "https://example.invalid/org/repo/resolve/main/plain.gguf"


def test_downloader_setup_reports_a_failed_optional_file_as_a_warning(tmp_path: Path):
    from backend.inference.downloader import ModelDownloader

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "llm.gguf").write_bytes(b"x" * 10)
    llm_item = {"filename": "llm.gguf", "repo_id": "org/llm", "total_bytes": 10, "model_id": "Test LLM", "role": "llm"}
    unreachable = {"url": "http://127.0.0.1:9/reranker.onnx"}
    optional_reranker = {
        "filename": "reranker.onnx",
        "source_filename": "onnx/model.onnx",
        "repo_id": "org/reranker",
        "total_bytes": 5,
        "model_id": "Test Reranker",
        "role": "reranker",
        "optional": True,
        **unreachable,
    }

    async def run(items):
        downloader = ModelDownloader(models_dir=models_dir)
        await downloader.start_setup(items=items)
        await downloader._task
        return downloader.snapshot()

    snap = asyncio.run(run([llm_item, optional_reranker]))
    assert snap["status"] == "ready"
    assert snap["verified"] is True
    assert snap["error"] is None
    assert [item["status"] for item in snap["files"]] == ["ready", "skipped"]
    assert len(snap["warnings"]) == 1
    assert "Test Reranker" in snap["warnings"][0]

    snap = asyncio.run(run([llm_item, {**optional_reranker, "optional": False}]))
    assert snap["status"] == "error"
    assert snap["verified"] is False
    assert snap["error"]
    assert snap["files"][1]["status"] == "error"
