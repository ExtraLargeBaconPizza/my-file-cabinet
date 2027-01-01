from __future__ import annotations

import copy
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import BIN_DIR, MODELS_DIR

GB = 1024 ** 3
CONTEXT_LADDER = [
    4096,
    8192,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
    196608,
    262144,
]
HIGH_MEMORY_THRESHOLD_GB = 24.0
MIN_CONTEXT = 4096
SMALL_CONTEXT_TARGET = 16384
LARGE_CONTEXT_TARGET = 32768
LARGE_CONTEXT_THRESHOLD_GB = 23.0
CPU_ONLY_CONTEXT_CAP = 32768
DEFAULT_HEADROOM_FRACTION = 0.08
SMALL_HEADROOM_FRACTION = 0.05
SMALL_HEADROOM_THRESHOLD_GB = 8.0
EMBEDDING_VRAM_GB = 0.75
RERANKER_VRAM_GB = 0.75
AUX_HEADROOM_GB = 0.25
KV_CACHE_FACTOR = {"bf16": 1.0, "fp8": 0.5, "q8_0": 0.53125, "q4_0": 0.28125}
QUANT_PREFERENCE = [
    "Q4_K_M", "UD-Q4_K_XL", "UD-Q4_K_M", "IQ4_NL", "UD-IQ4_NL", "UD-IQ4_XS", "IQ4_XS",
    "Q4_K_S", "UD-Q4_K_S", "Q4_0", "Q4_1", "Q4_K_L",
    "Q5_K_M", "UD-Q5_K_XL", "UD-Q5_K_M", "Q5_K_S", "UD-Q5_K_S",
    "Q6_K", "UD-Q6_K_XL", "UD-Q6_K", "Q6_K_S",
    "Q8_0", "UD-Q8_K_XL",
]


def _quant_preference(name: str) -> int:
    lowered = str(name or "").upper()
    try:
        return QUANT_PREFERENCE.index(lowered)
    except ValueError:
        return len(QUANT_PREFERENCE)


def _norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _match_catalog_gpu(report: Any, catalog: dict[str, Any]) -> dict[str, Any] | None:
    gpus = catalog.get("gpus") or []
    if not gpus:
        return None
    gpu = getattr(report, "selected_gpu", None)
    os_name = str(getattr(report, "os", "") or "").lower()
    if (gpu is not None and getattr(gpu, "unified_memory", False)) or os_name.startswith("darwin"):
        ram_total = float(getattr(report, "ram_total_gb", 0.0) or 0.0)
        chip_tokens = " ".join(
            part
            for part in re.findall(r"m\d+(?:\s+(?:pro|max|ultra))?", str(getattr(gpu, "name", "") if gpu else "").lower())
        )
        mac_entries = [entry for entry in gpus if entry.get("family") == "mac"]
        best: tuple[float, dict[str, Any]] | None = None
        for entry in mac_entries:
            entry_name = str(entry.get("name") or "").lower()
            matched = re.search(r"\bmac(?:\s+studio)?\s+(m\d+(?:\s+(?:pro|max|ultra))?)", entry_name)
            chip = matched.group(1) if matched else ""
            ram_match = re.search(r"\b(\d+)\s*gb", entry_name)
            entry_ram = float(ram_match.group(1)) if ram_match else float(entry.get("system_ram_gb") or 0.0)
            if ram_total and entry_ram and abs(entry_ram - ram_total) > max(2.0, ram_total * 0.15):
                continue
            score = 0.0
            if chip_tokens and chip and chip in chip_tokens:
                score += 10.0
            if ram_total and entry_ram:
                score -= abs(entry_ram - ram_total)
            if best is None or score > best[0]:
                best = (score, entry)
        return best[1] if best else None
    if gpu is None:
        return None
    gpu_name = _norm_name(getattr(gpu, "name", ""))
    vram = float(getattr(gpu, "vram_total_gb", 0.0) or 0.0)
    is_laptop = "laptop" in gpu_name
    best_match: tuple[float, dict[str, Any]] | None = None
    for entry in gpus:
        family = entry.get("family")
        if family not in {"geforce", "geforce_laptop"}:
            continue
        if is_laptop != (family == "geforce_laptop"):
            continue
        entry_mem = float(entry.get("memory_gb") or 0.0)
        if vram and entry_mem and abs(entry_mem - vram) > 1.5:
            continue
        alias_norm = _norm_name(entry.get("alias") or entry.get("name") or "")
        if not alias_norm:
            continue
        if alias_norm in gpu_name or gpu_name in alias_norm:
            score = 100.0 + len(alias_norm)
        else:
            alias_tokens = set(re.findall(r"[a-z0-9]+", str(entry.get("alias") or entry.get("name") or "").lower()))
            gpu_tokens = set(re.findall(r"[a-z0-9]+", str(getattr(gpu, "name", "")).lower()))
            overlap = len(alias_tokens & gpu_tokens)
            if overlap < 3:
                continue
            score = float(overlap)
        if best_match is None or score > best_match[0]:
            best_match = (score, entry)
    return best_match[1] if best_match else None


def estimate_kv_cache_gib(model: dict[str, Any], n_ctx: int, kv_quant: str = "q8_0") -> float:
    factor = float(KV_CACHE_FACTOR.get(kv_quant, 0.53125))
    table = model.get("kv_cache_gib_per_request") or []
    points: list[tuple[int, float]] = []
    for row in table:
        if not isinstance(row, dict):
            continue
        try:
            context = int(row.get("context") or 0)
            bf16 = float(row.get("bf16") or 0.0)
        except Exception:
            continue
        if context > 0:
            points.append((context, bf16 * factor))
    points.sort()
    if not points:
        per_token_kv = 2 * 36 * 8 * 128 * 1.0625
        return round((per_token_kv * n_ctx) / GB + 0.05, 3)
    ctx = max(1, int(n_ctx))
    scaled = 0.0
    for i, (point_ctx, point_gib) in enumerate(points):
        if ctx == point_ctx:
            scaled = point_gib
            break
        if ctx < point_ctx:
            prev_ctx, prev_gib = points[i - 1] if i > 0 else (0, 0.0)
            span = point_ctx - prev_ctx
            ratio = (ctx - prev_ctx) / span if span > 0 else 0.0
            scaled = prev_gib + (point_gib - prev_gib) * ratio
            break
    else:
        last_ctx, last_gib = points[-1]
        prev_ctx, prev_gib = points[-2] if len(points) > 1 else (0, 0.0)
        per_token = (last_gib - prev_gib) / max(1, last_ctx - prev_ctx) if last_ctx > prev_ctx else last_gib / max(1, last_ctx)
        scaled = last_gib + per_token * max(0, ctx - last_ctx)
    return round(max(0.0, scaled), 3)


def _headroom_fraction(capacity_gb: float) -> float:
    return DEFAULT_HEADROOM_FRACTION if capacity_gb >= SMALL_HEADROOM_THRESHOLD_GB else SMALL_HEADROOM_FRACTION


def _headroom_gb(reference_gb: float, capacity_gb: float) -> float:
    return round(max(0.0, reference_gb) * _headroom_fraction(capacity_gb), 2)


def _target_context_for_capacity(device_capacity_gb: float) -> int:
    if device_capacity_gb < LARGE_CONTEXT_THRESHOLD_GB:
        return SMALL_CONTEXT_TARGET
    return LARGE_CONTEXT_TARGET


def _context_cap_for_capacity(device_capacity_gb: float, budget_basis: str) -> int:
    if budget_basis == "cpu_ram":
        return CPU_ONLY_CONTEXT_CAP
    if device_capacity_gb >= 48.0:
        return 262144
    if device_capacity_gb >= 32.0:
        return 65536
    if device_capacity_gb >= 24.0:
        return 98304
    if device_capacity_gb >= 14.0:
        return 65536
    if device_capacity_gb >= 7.0:
        return 32768
    return 16384


def _auto_model_ids(device_capacity_gb: float, budget_basis: str) -> list[str]:
    fallback = ["qwen3.5-4b", "qwen3.5-2b", "qwen3.5-0.8b"]
    if budget_basis == "cpu_ram":
        return fallback
    if device_capacity_gb >= HIGH_MEMORY_THRESHOLD_GB:
        return ["qwen3.8-27b", "qwen3.5-9b", *fallback]
    if device_capacity_gb >= 11.0:
        return ["qwen3.5-9b", *fallback]
    return fallback


def _minimum_context_for(device_capacity_gb: float, budget_basis: str) -> int:
    if budget_basis == "cpu_ram":
        return MIN_CONTEXT
    return _target_context_for_capacity(device_capacity_gb)


def _context_candidates(model: dict[str, Any], context_cap: int) -> list[int]:
    max_context = min(int(model.get("max_context") or 32768), int(context_cap))
    ladder = [value for value in CONTEXT_LADDER if value <= max_context]
    if not ladder:
        ladder = [min(MIN_CONTEXT, max_context)]
    return ladder


def _runtime_weights_gib(variant: dict[str, Any]) -> float:
    size_bytes = float(variant.get("size_bytes") or 0.0)
    if size_bytes > 0:
        return round(size_bytes / GB, 3)
    return round(float(variant.get("size_gib") or 0.0), 3)


def _model_source_dirs() -> list[Path]:
    return [MODELS_DIR, BIN_DIR]


def _resolve_local(filename: str | None, extra_dirs: list[Path] | None = None) -> str | None:
    if not filename:
        return None
    dirs = list(extra_dirs or []) + _model_source_dirs()
    for directory in dirs:
        candidate = Path(directory) / filename
        if candidate.exists():
            return str(candidate)
    return None


def _enrich_role(entry: dict[str, Any], target: str, extra_dirs: list[Path] | None = None) -> dict[str, Any]:
    item = copy.deepcopy(entry)
    filename = str(item.get("filename") or "")
    item["local_path"] = _resolve_local(filename, extra_dirs) if filename else None
    item["target"] = target
    if item.get("tokenizer_filename"):
        item["tokenizer_local_path"] = _resolve_local(str(item.get("tokenizer_filename")), extra_dirs)
    if item.get("mmproj"):
        item["mmproj_local_path"] = _resolve_local(str(item.get("mmproj")), extra_dirs)
    return item


def _quant_bits(name: str) -> int:
    match = re.search(r"(?:iq|q)(\d)", str(name or "").lower())
    return int(match.group(1)) if match else 4


def _estimate_decode_tps(*, model: dict[str, Any], device: dict[str, Any] | None, target: str) -> float:
    active_b = float(model.get("active_parameters_b") or model.get("parameters_b") or 0.0)
    if active_b <= 0:
        return 10.0
    active_bytes = active_b * 1e9 * 0.56
    if target == "cpu":
        bytes_per_sec = 50.0 * GB
    else:
        bandwidth = float((device or {}).get("bandwidth_tbs") or 0.6)
        bytes_per_sec = max(1.0, bandwidth * 1000.0 * GB)
    seconds = active_bytes / bytes_per_sec
    if seconds <= 0:
        return 10.0
    return round(max(2.0, min(250.0, (1.0 / seconds) * 0.75)), 1)


def _build_candidate_plan(
    *,
    model: dict[str, Any],
    variant: dict[str, Any],
    n_ctx: int,
    safe_budget_gb: float,
    budget_basis: str,
    device: dict[str, Any] | None,
) -> dict[str, Any] | None:
    weights = _runtime_weights_gib(variant)
    kv_gb = estimate_kv_cache_gib(model, n_ctx, "q8_0")
    recurrent = float(model.get("recurrent_state_gib_per_request") or 0.0)
    total = round(weights + kv_gb + recurrent, 2)
    if total > safe_budget_gb:
        return None
    if budget_basis == "cpu_ram":
        target = "cpu"
        placement = "cpu"
        n_gpu_layers = 0
        gpu_memory = 0.0
        ram_memory = total
    else:
        target = "gpu"
        placement = "unified" if device and device.get("unified_memory") else "gpu"
        n_gpu_layers = 999
        gpu_memory = total
        ram_memory = 0.0
    return {
        "quant": variant,
        "n_ctx": n_ctx,
        "kv_quant": "q8_0",
        "kv_cache_gb": kv_gb,
        "recurrent_state_gb": recurrent,
        "runtime_weights_gb": weights,
        "gpu_memory_gb": gpu_memory,
        "ram_memory_gb": ram_memory,
        "total_memory_gb": total,
        "target": target,
        "placement": placement,
        "n_gpu_layers": n_gpu_layers,
        "estimated_tps": _estimate_decode_tps(model=model, device=device, target=target),
    }


def _select_llm(
    catalog: dict[str, Any],
    *,
    device: dict[str, Any] | None,
    safe_budget_gb: float,
    budget_basis: str,
    device_capacity_gb: float,
    context_cap: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    chat_models = {
        str(model.get("id") or ""): model
        for model in ((catalog.get("models") or {}).get("chat") or [])
        if isinstance(model, dict)
    }
    minimum_context = _minimum_context_for(device_capacity_gb, budget_basis)
    for model_id in _auto_model_ids(device_capacity_gb, budget_basis):
        model = chat_models.get(model_id)
        if model is None:
            continue
        variants = list(model.get("quantizations") or [])
        variants.sort(
            key=lambda item: (
                int(item.get("bits") or _quant_bits(str(item.get("quant")))),
                -_quant_preference(str(item.get("quant") or "")),
                float(item.get("size_gib") or 0),
            ),
            reverse=True,
        )
        candidates = [value for value in _context_candidates(model, context_cap) if value >= minimum_context]
        if not candidates:
            candidates = [minimum_context]
        for variant in variants:
            for n_ctx in reversed(candidates):
                plan = _build_candidate_plan(
                    model=model,
                    variant=variant,
                    n_ctx=n_ctx,
                    safe_budget_gb=safe_budget_gb,
                    budget_basis=budget_basis,
                    device=device,
                )
                if plan is not None:
                    return model, plan
    return None, None


def build_hardware_plan(
    report: Any,
    catalog: dict[str, Any],
    model_source_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    gpu = getattr(report, "selected_gpu", None)
    device = _match_catalog_gpu(report, catalog)
    os_name = str(getattr(report, "os", "") or "").lower()
    unified = bool((device or {}).get("unified_memory")) or os_name.startswith("darwin")
    has_gpu = gpu is not None and (float(getattr(gpu, "vram_total_gb", 0.0) or 0.0) > 0 or unified)

    if unified:
        budget_basis = "unified"
        total_memory = float((device or {}).get("memory_gb") or getattr(report, "ram_total_gb", 0.0) or 0.0)
        available = float(getattr(report, "ram_available_gb", 0.0) or total_memory)
        headroom = _headroom_gb(available, total_memory)
        safe_budget = round(max(0.0, available - headroom), 2)
        display_attached = bool(getattr(report, "display_attached", True))
        device_capacity = total_memory
    elif has_gpu:
        budget_basis = "vram"
        vram_total = float(getattr(gpu, "vram_total_gb", 0.0) or 0.0)
        display_attached = bool(getattr(gpu, "is_display_active", False)) or bool(getattr(report, "display_attached", False))
        from backend.hardware.probe import compute_safe_vram_budget_gb

        headroom = _headroom_gb(vram_total, vram_total)
        base_budget = compute_safe_vram_budget_gb(total_vram_gb=vram_total, display_attached=display_attached)
        safe_budget = round(max(0.0, base_budget - headroom), 2)
        device_capacity = vram_total
    else:
        budget_basis = "cpu_ram"
        ram_total = float(getattr(report, "ram_total_gb", 0.0) or 0.0)
        available = float(getattr(report, "ram_available_gb", 0.0) or 0.0)
        from backend.hardware.probe import compute_cpu_ram_budget_gb

        headroom = _headroom_gb(available, ram_total)
        base_budget = compute_cpu_ram_budget_gb(available)
        safe_budget = round(max(0.0, base_budget - headroom), 2)
        display_attached = bool(getattr(report, "display_attached", False))
        device_capacity = ram_total

    context_cap = _context_cap_for_capacity(device_capacity, budget_basis)
    model, evaluated = _select_llm(
        catalog,
        device=device,
        safe_budget_gb=safe_budget,
        budget_basis=budget_basis,
        device_capacity_gb=device_capacity,
        context_cap=context_cap,
    )
    if model is None or evaluated is None:
        raise RuntimeError("No Qwen model in the catalog fits this machine")

    variant = evaluated["quant"]
    first_filename = str(variant.get("filename") or "")
    llm_entry = copy.deepcopy(variant)
    llm_entry.update({
        "id": model.get("id"),
        "name": model.get("name"),
        "family": model.get("family", "qwen"),
        "repo": model.get("repo"),
        "repo_id": variant.get("repo_id"),
        "source_filename": variant.get("source_filename"),
        "size_bytes": int(variant.get("size_bytes") or 0),
        "size_gib": float(variant.get("size_gib") or 0.0),
        "quant": variant.get("quant"),
        "max_context": model.get("max_context"),
        "architecture": model.get("architecture"),
        "parameters_b": model.get("parameters_b"),
        "active_parameters_b": model.get("active_parameters_b"),
        "files": copy.deepcopy(variant.get("files") or []),
        "local_path": _resolve_local(first_filename, model_source_dirs),
        "target": evaluated["target"],
        "placement": evaluated["placement"],
        "n_ctx": evaluated["n_ctx"],
        "context_cap": context_cap,
        "n_gpu_layers": evaluated["n_gpu_layers"],
        "cache_type_k": evaluated["kv_quant"],
        "cache_type_v": evaluated["kv_quant"],
        "kv_cache_gb": evaluated["kv_cache_gb"],
        "recurrent_state_gb": evaluated["recurrent_state_gb"],
        "runtime_weights_gb": evaluated["runtime_weights_gb"],
        "gpu_memory_gb": evaluated["gpu_memory_gb"],
        "ram_memory_gb": evaluated["ram_memory_gb"],
        "total_memory_gb": evaluated["total_memory_gb"],
        "estimated_tps": evaluated["estimated_tps"],
        "context_candidates": [
            {
                "n_ctx": n_ctx,
                "kv_cache_gb": estimate_kv_cache_gib(model, n_ctx, evaluated["kv_quant"]),
            }
            for n_ctx in _context_candidates(model, context_cap)
        ],
    })
    files = llm_entry.get("files") or []
    if files and str(files[0].get("filename") or "") != first_filename:
        llm_entry["filename"] = first_filename
    else:
        llm_entry["filename"] = first_filename

    device_kind = "unified" if unified else ("gpu" if has_gpu else "cpu")
    high_memory_device = bool(has_gpu and device_capacity >= HIGH_MEMORY_THRESHOLD_GB)
    leftover_gpu = max(0.0, safe_budget - float(evaluated["gpu_memory_gb"] or 0.0)) if budget_basis != "cpu_ram" else 0.0
    aux_resident_on_gpu = bool(
        high_memory_device
        and evaluated["target"] == "gpu"
        and leftover_gpu >= (EMBEDDING_VRAM_GB + RERANKER_VRAM_GB + AUX_HEADROOM_GB)
    )
    policy = "high_memory" if aux_resident_on_gpu else "low_memory"
    embedding_ingest_placement = "gpu" if has_gpu else "cpu"
    embedding_query_placement = "gpu" if aux_resident_on_gpu else ("gpu" if unified else "cpu")

    roles = (catalog.get("models") or {})
    embedding_raw = (roles.get("embedding") or [{}])[0] or {}
    embedding = _enrich_role(embedding_raw, embedding_ingest_placement, model_source_dirs)
    embedding["query_target"] = embedding_query_placement

    reranker_entries = roles.get("reranker") or []
    reranker_raw = None
    if aux_resident_on_gpu:
        reranker_raw = next((entry for entry in reranker_entries if entry.get("engine") == "llama_rerank"), None)
    if reranker_raw is None:
        reranker_raw = next((entry for entry in reranker_entries if entry.get("engine", "onnx") == "onnx"), None)
    if reranker_raw is None and reranker_entries:
        reranker_raw = reranker_entries[0]
    reranker = _enrich_role(reranker_raw or {}, "gpu" if aux_resident_on_gpu and reranker_raw and reranker_raw.get("engine") == "llama_rerank" else "cpu", model_source_dirs)

    vlm_entries = roles.get("vlm") or []
    vlm_raw = vlm_entries[0] if vlm_entries else {}
    vlm = _enrich_role(vlm_raw, "gpu" if has_gpu else "cpu", model_source_dirs)

    notes: list[str] = [
        f"Reserved {headroom:.2f} GB extra memory headroom ({int(_headroom_fraction(device_capacity) * 100)}% of capacity).",
        f"Context {evaluated['n_ctx']} is the largest fitting step up to the {context_cap} tier cap.",
    ]
    if policy == "low_memory":
        notes.append("Low-memory policy: indexing uses the GPU for embeddings while the chat model is unloaded; chat is paused during indexing.")
        if device_capacity < HIGH_MEMORY_THRESHOLD_GB:
            notes.append("GPU reranking is disabled below 24 GB VRAM; the CPU reranker is used.")
        else:
            notes.append("Auxiliary embedding and reranking models run on CPU to preserve GPU headroom.")
    else:
        notes.append("High-memory policy: the GPU embedding and reranking models stay resident alongside the chat model.")
    if device is None and has_gpu:
        notes.append("No exact GPU catalog match; using detected VRAM only.")
    if budget_basis == "cpu_ram":
        notes.append("CPU-only plan: the selected dense model runs without GPU offload.")

    return {
        "device": {
            "id": (device or {}).get("id"),
            "name": (device or {}).get("name") or getattr(gpu, "name", None),
            "family": (device or {}).get("family"),
            "kind": device_kind,
            "memory_gb": round(device_capacity, 2),
            "bandwidth_tbs": (device or {}).get("bandwidth_tbs"),
            "unified_memory": unified,
        },
        "budget_basis": budget_basis,
        "safe_budget_gb": safe_budget,
        "memory_headroom_gb": headroom,
        "display_attached": display_attached,
        "selected_gpu_name": getattr(gpu, "name", None),
        "llm": llm_entry,
        "embedding": embedding,
        "embedding_backend": "llama" if embedding else "hash",
        "reranker": reranker,
        "vlm": vlm,
        "vlm_policy": {
            "on_demand": True,
            "installed_at_setup": True,
            "concurrent_with_main_llm": aux_resident_on_gpu,
            "note": "Loaded on demand; the chat model is suspended while captioning on low-memory machines."
            if not aux_resident_on_gpu
            else "Loaded on demand; enough memory remains for concurrent captioning.",
        },
        "residency": {
            "policy": policy,
            "high_memory_device": high_memory_device,
            "chat_during_indexing": aux_resident_on_gpu,
            "aux_resident_on_gpu": aux_resident_on_gpu,
            "embedding_ingest_placement": embedding_ingest_placement,
            "embedding_query_placement": embedding_query_placement,
            "reranker_on_gpu": bool(aux_resident_on_gpu and reranker_raw and reranker_raw.get("engine") == "llama_rerank"),
            "leftover_gpu_gb": round(leftover_gpu, 2),
        },
        "estimated_baseline_tps": float(evaluated.get("estimated_tps") or 10.0),
        "notes": notes,
    }


@lru_cache(maxsize=1)
def cached_hardware_plan() -> dict[str, Any]:
    from backend.hardware.probe import load_model_catalog, probe_hardware

    report = probe_hardware()
    catalog = load_model_catalog()
    return build_hardware_plan(report, catalog)
