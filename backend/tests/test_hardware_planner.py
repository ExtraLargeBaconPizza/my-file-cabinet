from __future__ import annotations

from types import SimpleNamespace

from backend.hardware.planner import build_hardware_plan, estimate_kv_cache_gib
from backend.hardware.probe import load_model_catalog


def _report(
    *,
    gpu_name: str | None = "NVIDIA GeForce RTX 5060 Ti",
    vram: float = 16.0,
    ram_total: float = 32.0,
    ram_available: float = 24.0,
    display: bool = True,
    os_name: str = "Windows 11 (AMD64)",
    unified: bool = False,
) -> SimpleNamespace:
    gpu = None
    if gpu_name is not None:
        gpu = SimpleNamespace(
            name=gpu_name,
            vendor="Apple" if unified else "NVIDIA",
            vram_total_gb=vram,
            vram_free_gb=vram,
            is_display_active=display,
            unified_memory=unified,
        )
    return SimpleNamespace(
        os=os_name,
        cpu_name="Test CPU",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        avx2=True,
        avx512=False,
        ram_total_gb=ram_total,
        ram_available_gb=ram_available,
        gpus=[gpu] if gpu else [],
        llama_devices_raw="",
        selected_gpu=gpu,
        safe_vram_budget_gb=0.0,
        budget_basis="vram",
        display_attached=display,
        notes=[],
    )


def _plan(**kwargs):
    return build_hardware_plan(_report(**kwargs), load_model_catalog())


def test_catalog_is_dense_qwen_only_and_covers_the_requested_gpu_families():
    catalog = load_model_catalog()
    chat = catalog["models"]["chat"]
    assert [model["id"] for model in chat] == [
        "qwen3.8-27b",
        "qwen3.5-9b",
        "qwen3.5-4b",
        "qwen3.5-2b",
        "qwen3.5-0.8b",
    ]
    assert all(model["family"] == "qwen" for model in chat)
    assert all(not model.get("moe", {}).get("enabled") for model in chat)
    assert len(catalog["gpus"]) == 136
    families = {gpu["family"] for gpu in catalog["gpus"]}
    assert families == {"geforce", "geforce_laptop", "mac"}
    assert all(gpu["family"] != "radeon" for gpu in catalog["gpus"])
    assert catalog["source"]["attribution"] == "StudioTV, https://studiotvai.com"
    assert catalog["source"]["license"] == "CC BY 4.0"
    assert catalog["source"]["download_cap_gib"] == 60.0


def test_16gb_geforce_uses_qwen35_9b_q8_at_64k_context():
    plan = _plan()
    assert "tier" not in plan
    assert plan["device"]["id"] == "rtx-5060-ti"
    assert plan["llm"]["id"] == "qwen3.5-9b"
    assert plan["llm"]["quant"] == "Q8_0"
    assert plan["llm"]["target"] == "gpu"
    assert plan["llm"]["placement"] == "gpu"
    assert plan["llm"]["n_ctx"] == 65536
    assert plan["llm"]["context_cap"] == 65536
    assert plan["llm"]["n_gpu_layers"] == 999
    assert plan["llm"]["cache_type_k"] == "q8_0"
    assert plan["llm"]["gpu_memory_gb"] == 9.98
    assert plan["llm"]["gpu_memory_gb"] <= plan["safe_budget_gb"]
    assert plan["safe_budget_gb"] == 12.37
    assert plan["memory_headroom_gb"] == 1.28
    residency = plan["residency"]
    assert residency["policy"] == "low_memory"
    assert residency["chat_during_indexing"] is False
    assert residency["embedding_ingest_placement"] == "gpu"
    assert residency["embedding_query_placement"] == "cpu"
    assert residency["reranker_on_gpu"] is False
    assert plan["reranker"]["engine"] == "onnx"
    assert plan["reranker"]["target"] == "cpu"


def test_8gb_and_12gb_tiers_use_dense_models_and_fit_context():
    eight = _plan(gpu_name="NVIDIA GeForce RTX 5060", vram=8.0, ram_total=32.0)
    assert eight["llm"]["id"] == "qwen3.5-4b"
    assert eight["llm"]["quant"] == "Q8_0"
    assert eight["llm"]["n_ctx"] == 32768
    assert eight["llm"]["target"] == "gpu"
    assert eight["llm"]["gpu_memory_gb"] <= eight["safe_budget_gb"]

    twelve = _plan(gpu_name="NVIDIA GeForce RTX 3060", vram=12.0, ram_total=32.0)
    assert twelve["llm"]["id"] == "qwen3.5-9b"
    assert twelve["llm"]["quant"] == "Q6_K"
    assert twelve["llm"]["n_ctx"] == 32768
    assert twelve["llm"]["context_cap"] == 32768
    assert twelve["llm"]["target"] == "gpu"
    assert twelve["llm"]["gpu_memory_gb"] == 7.53
    assert twelve["llm"]["gpu_memory_gb"] <= twelve["safe_budget_gb"]


def test_smaller_gpus_use_the_smaller_dense_models():
    six = _plan(gpu_name="NVIDIA GeForce GTX 1660", vram=6.0, ram_total=32.0)
    assert six["llm"]["id"] == "qwen3.5-4b"
    assert six["llm"]["quant"] == "Q5_K_M"
    assert six["llm"]["n_ctx"] == 16384
    assert six["llm"]["target"] == "gpu"
    assert six["llm"]["gpu_memory_gb"] <= six["safe_budget_gb"]

    four = _plan(gpu_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU", vram=4.0, ram_total=32.0)
    assert four["llm"]["id"] == "qwen3.5-2b"
    assert four["llm"]["quant"] == "Q4_K_M"
    assert four["llm"]["n_ctx"] == 16384
    assert four["llm"]["target"] == "gpu"
    assert four["llm"]["gpu_memory_gb"] <= four["safe_budget_gb"]


def test_24gb_and_32gb_use_qwen38_with_tier_context_caps():
    plan24 = _plan(gpu_name="NVIDIA GeForce RTX 4090", vram=24.0, ram_total=32.0)
    assert plan24["llm"]["id"] == "qwen3.8-27b"
    assert plan24["llm"]["quant"] == "Q4_K_M"
    assert plan24["llm"]["n_ctx"] == 65536
    assert plan24["llm"]["context_cap"] == 65536
    assert plan24["llm"]["gpu_memory_gb"] == 18.51
    assert plan24["llm"]["gpu_memory_gb"] <= plan24["safe_budget_gb"]

    plan32 = _plan(gpu_name="NVIDIA GeForce RTX 5090", vram=32.0, ram_total=64.0, ram_available=48.0)
    assert plan32["llm"]["id"] == "qwen3.8-27b"
    assert plan32["llm"]["quant"] == "Q6_K"
    assert plan32["llm"]["n_ctx"] == 65536
    assert plan32["llm"]["context_cap"] == 65536
    assert plan32["llm"]["gpu_memory_gb"] == 24.49
    assert plan32["llm"]["gpu_memory_gb"] <= plan32["safe_budget_gb"]


def test_48gb_tier_uses_qwen38_q8_at_256k_and_keeps_aux_models_on_gpu():
    plan = _plan(gpu_name="NVIDIA GeForce RTX 4090 48 GB (modified)", vram=48.0, ram_total=64.0, ram_available=48.0)
    assert plan["llm"]["id"] == "qwen3.8-27b"
    assert plan["llm"]["quant"] == "Q8_0"
    assert plan["llm"]["n_ctx"] == 262144
    assert plan["llm"]["gpu_memory_gb"] == 35.76
    assert plan["llm"]["target"] == "gpu"
    assert plan["residency"]["aux_resident_on_gpu"] is True
    assert plan["residency"]["policy"] == "high_memory"
    assert plan["residency"]["chat_during_indexing"] is True
    assert plan["residency"]["embedding_query_placement"] == "gpu"
    assert plan["reranker"]["engine"] == "llama_rerank"
    assert plan["reranker"]["target"] == "gpu"


def test_24gb_high_memory_device_falls_back_to_low_policy_when_aux_does_not_fit():
    plan = _plan(gpu_name="NVIDIA GeForce RTX 4090", vram=24.0, ram_total=32.0, ram_available=24.0)
    assert plan["device"]["id"] == "rtx-4090"
    assert plan["residency"]["high_memory_device"] is True
    assert plan["llm"]["id"] == "qwen3.8-27b"
    assert plan["residency"]["aux_resident_on_gpu"] is False
    assert plan["residency"]["policy"] == "low_memory"
    assert plan["reranker"]["engine"] == "onnx"


def test_mac_unified_memory_uses_live_available_ram_headroom():
    plan = _plan(
        gpu_name="Apple M4 Max",
        vram=64.0,
        ram_total=64.0,
        ram_available=48.0,
        display=True,
        os_name="Darwin 25.0 (arm64)",
        unified=True,
    )
    assert plan["device"]["kind"] == "unified"
    assert plan["device"]["id"] == "mac-m4-max-64"
    assert plan["llm"]["id"] == "qwen3.8-27b"
    assert plan["llm"]["quant"] == "Q8_0"
    assert plan["llm"]["n_ctx"] == 262144
    assert plan["llm"]["target"] == "gpu"
    assert plan["llm"]["placement"] == "unified"
    assert plan["safe_budget_gb"] == 44.16
    assert plan["memory_headroom_gb"] == 3.84


def test_small_mac_uses_qwen35_9b_q8_with_fit_context():
    plan = _plan(
        gpu_name="Apple M4",
        vram=16.0,
        ram_total=16.0,
        ram_available=10.0,
        display=True,
        os_name="Darwin 25.0 (arm64)",
        unified=True,
    )
    assert plan["device"]["kind"] == "unified"
    assert plan["llm"]["id"] == "qwen3.5-9b"
    assert plan["llm"]["quant"] == "Q8_0"
    assert plan["llm"]["n_ctx"] == 16384
    assert plan["llm"]["target"] == "gpu"
    assert plan["llm"]["n_gpu_layers"] == 999


def test_cpu_only_uses_fixed_qwen35_4b_tier():
    plan = _plan(gpu_name=None, vram=0.0, ram_total=16.0, ram_available=10.0, display=False)
    assert plan["device"]["kind"] == "cpu"
    assert plan["budget_basis"] == "cpu_ram"
    assert plan["llm"]["id"] == "qwen3.5-4b"
    assert plan["llm"]["quant"] == "Q8_0"
    assert plan["llm"]["n_ctx"] == 32768
    assert plan["llm"]["target"] == "cpu"
    assert plan["llm"]["n_gpu_layers"] == 0
    assert plan["llm"]["ram_memory_gb"] == 4.76
    assert plan["safe_budget_gb"] == 5.2
    assert plan["memory_headroom_gb"] == 0.8


def test_kv_cache_scales_from_catalog_reference_table():
    catalog = load_model_catalog()
    qwen3_8 = next(model for model in catalog["models"]["chat"] if model["id"] == "qwen3.8-27b")
    assert estimate_kv_cache_gib(qwen3_8, 8192, "q8_0") < estimate_kv_cache_gib(qwen3_8, 32768, "q8_0")
    assert estimate_kv_cache_gib(qwen3_8, 32768, "q4_0") < estimate_kv_cache_gib(qwen3_8, 32768, "q8_0")


def test_low_memory_policy_blocks_chat_while_indexing(monkeypatch):
    from backend.api import chat as chat_api
    from backend.ingestion import manager as ingestion_manager
    from backend.hardware import planner as planner_module

    class FakeController:
        def __init__(self, status: str):
            self._status = status

        def status(self):
            return {"status": self._status}

    class FakeIngestion:
        def __init__(self, status: str):
            self.controller = FakeController(status)

    monkeypatch.setattr(
        planner_module,
        "cached_hardware_plan",
        lambda: {"residency": {"chat_during_indexing": False}},
    )
    monkeypatch.setattr(ingestion_manager, "get_ingestion_manager", lambda: FakeIngestion("indexing"))
    assert chat_api._indexing_blocks_chat() is True
    monkeypatch.setattr(ingestion_manager, "get_ingestion_manager", lambda: FakeIngestion("idle"))
    assert chat_api._indexing_blocks_chat() is False

    monkeypatch.setattr(
        planner_module,
        "cached_hardware_plan",
        lambda: {"residency": {"chat_during_indexing": True}},
    )
    monkeypatch.setattr(ingestion_manager, "get_ingestion_manager", lambda: FakeIngestion("indexing"))
    assert chat_api._indexing_blocks_chat() is False


def test_embedding_service_uses_plan_placements(monkeypatch, tmp_path):
    from backend.ingestion import embeddings
    from backend.hardware import planner as planner_module

    monkeypatch.setattr(
        planner_module,
        "cached_hardware_plan",
        lambda: {
            "embedding_backend": "llama",
            "embedding": {"filename": "Qwen3-Embedding-0.6B-Q8_0.gguf"},
            "residency": {
                "embedding_ingest_placement": "gpu",
                "embedding_query_placement": "cpu",
            },
        },
    )
    model = tmp_path / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    model.write_bytes(b"model")
    monkeypatch.setenv("BRIEFCASE_EMBEDDING_BACKEND", "llama")
    embeddings.shutdown_gpu_embedding_service()
    service = embeddings.get_gpu_embedding_service()
    monkeypatch.setattr(service, "_resolve_model", lambda: model)
    assert embeddings._embedding_placement("ingest") == "gpu"
    assert embeddings._embedding_placement("query") == "cpu"
    embeddings.shutdown_gpu_embedding_service()
