from __future__ import annotations

import copy
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import BIN_DIR, MODELS_DIR

GB = 1024 ** 3
CONTEXT_LADDER = [4096, 8192, 16384, 32768, 65536, 131072]
HYBRID_RUNTIME_OVERHEAD_GB = 1.5
HIGH_MEMORY_THRESHOLD_GB = 24.0
MIN_CONTEXT = 4096
SMALL_CONTEXT_TARGET = 8192
MID_CONTEXT_TARGET = 16384
LARGE_CONTEXT_TARGET = 32768
EMBEDDING_VRAM_GB = 0.75
RERANKER_VRAM_GB = 0.75
AUX_HEADROOM_GB = 0.25
KV_CACHE_FACTOR = {"bf16": 1.0, "fp8": 0.5, "q8_0": 0.53125, "q4_0": 0.28125}
MAX_HYBRID_CPU_FRACTION = 0.45
QUANT_PREFERENCE = [
    "Q4_K_M", "UD-Q4_K_XL", "UD-Q4_K_M", "IQ4_NL", "UD-IQ4_NL", "UD-IQ4_XS", "IQ4_XS",
    "Q4_K_S", "UD-Q4_K_S", "Q4_0", "Q4_1", "Q4_K_L",
    "Q5_K_M", "UD-Q5_K_XL", "UD-Q5_K_M", "Q5_K_S", "UD-Q5_K_S", "UD-Q5_K_S",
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
        # Conservative fallback for unknown architectures.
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


def _target_context_for_capacity(device_capacity_gb: float) -> int:
    if device_capacity_gb < 16.0:
        return SMALL_CONTEXT_TARGET
    if device_capacity_gb < 23.0:
        return MID_CONTEXT_TARGET
    return LARGE_CONTEXT_TARGET


def _context_candidates(model: dict[str, Any], target_context: int) -> list[int]:
    max_context = min(int(model.get("max_context") or 32768), int(target_context or LARGE_CONTEXT_TARGET))
    ladder = [value for value in CONTEXT_LADDER if value <= max_context]
    if not ladder:
        ladder = [min(MIN_CONTEXT, max_context)]
    return ladder


def _runtime_weights_gib(model: dict[str, Any], variant: dict[str, Any]) -> tuple[float, float]:
    file_gib = float(variant.get("size_bytes") or 0) / GB
    moe = model.get("moe") or {}
    fraction = float(moe.get("runtime_weight_fraction") or 1.0) if moe.get("enabled") else 1.0
    runtime = round(file_gib * max(0.1, min(1.0, fraction)), 3)
    return runtime, round(max(0.0, file_gib - runtime), 3)


def _model_source_dirs() -> list[Path]:
    return [MODELS_DIR, BIN_DIR]


def _resolve_local(first_filename: str | None, extra_dirs: list[Path] | None = None) -> str | None:
    if not first_filename:
        return None
    dirs = list(extra_dirs or []) + _model_source_dirs()
    for directory in dirs:
        candidate = Path(directory) / first_filename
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


def _ram_budget_gb(report: Any) -> float:
    total = float(getattr(report, "ram_total_gb", 0.0) or 0.0)
    if total <= 0:
        return 0.0
    return round(max(0.0, total - max(4.0, total * 0.25)), 2)


def _estimate_decode_tps(*, model: dict[str, Any], device: dict[str, Any] | None, hybrid_cpu_fraction: float = 0.0) -> float:
    bandwidth = float((device or {}).get("bandwidth_tbs") or 0.6)
    gpu_bytes_per_sec = max(1.0, bandwidth * 1000.0 * GB)  # bytes/sec
    cpu_bytes_per_sec = 50.0 * GB
    active_b = float(model.get("active_parameters_b") or model.get("parameters_b") or 0.0)
    if active_b <= 0:
        return 10.0
    quant_bytes = 0.56
    active_bytes = active_b * 1e9 * quant_bytes
    gpu_fraction = max(0.0, 1.0 - hybrid_cpu_fraction)
    seconds = active_bytes * gpu_fraction / gpu_bytes_per_sec + active_bytes * hybrid_cpu_fraction / cpu_bytes_per_sec
    if seconds <= 0:
        return 10.0
    efficiency = 0.60 if model.get("moe", {}).get("enabled") else 0.75
    return round(max(2.0, min(250.0, (1.0 / seconds) * efficiency)), 1)


def _candidate_rank(candidate: dict[str, Any], target_context: int) -> tuple[int, int, int, int, int]:
    quant = candidate.get("quant") or {}
    quant_name = str(quant.get("quant") or "")
    bits = int(quant.get("bits") or _quant_bits(quant_name))
    full = 1 if candidate.get("target") != "hybrid" else 0
    n_ctx = int(candidate.get("n_ctx") or 0)
    return (1 if n_ctx >= target_context else 0, n_ctx, full, bits, -_quant_preference(quant_name))


def _evaluate_variant(
    *,
    report: Any,
    model: dict[str, Any],
    variant: dict[str, Any],
    device: dict[str, Any] | None,
    safe_budget_gb: float,
    budget_basis: str,
    allow_hybrid: bool,
    target_context: int,
    min_context: int,
) -> dict[str, Any] | None:
    runtime_weights, disk_table = _runtime_weights_gib(model, variant)
    moe = model.get("moe") or {}
    recurrent = float(model.get("recurrent_state_gib_per_request") or 0.0)
    ram_budget = _ram_budget_gb(report)
    candidates = [value for value in reversed(_context_candidates(model, target_context)) if value >= min_context]
    best_full: dict[str, Any] | None = None
    best_hybrid: dict[str, Any] | None = None

    def full_plan(n_ctx: int, kv_quant: str) -> dict[str, Any] | None:
        kv_gb = estimate_kv_cache_gib(model, n_ctx, kv_quant)
        total = round(runtime_weights + kv_gb + recurrent, 2)
        if total > safe_budget_gb:
            return None
        if budget_basis == "cpu_ram":
            target = "cpu"
            n_gpu_layers = 0
            n_cpu_moe = 0
            placement = "cpu"
        else:
            target = "gpu"
            n_gpu_layers = 999
            n_cpu_moe = 0
            placement = "unified" if device and device.get("unified_memory") else "gpu"
        return {
            "quant": variant,
            "n_ctx": n_ctx,
            "kv_quant": kv_quant,
            "kv_cache_gb": kv_gb,
            "recurrent_state_gb": recurrent,
            "runtime_weights_gb": runtime_weights,
            "disk_table_gb": disk_table,
            "gpu_memory_gb": total if target == "gpu" else 0.0,
            "ram_memory_gb": total if target == "cpu" else 0.0,
            "total_memory_gb": total,
            "target": target,
            "placement": placement,
            "n_gpu_layers": n_gpu_layers,
            "n_cpu_moe": n_cpu_moe,
            "moe_cache_mib": 0,
            "hybrid_cpu_fraction": 0.0,
            "estimated_tps": _estimate_decode_tps(model=model, device=device),
        }

    def hybrid_plan(n_ctx: int, kv_quant: str) -> dict[str, Any] | None:
        if budget_basis != "vram" or not device or device.get("unified_memory"):
            return None
        if not moe.get("enabled"):
            return None
        moe_layers = max(1, int(moe.get("moe_layers") or model.get("layers") or 32))
        expert_fraction = max(0.05, min(0.95, float(moe.get("expert_fraction") or 0.75)))
        expert_total = runtime_weights * expert_fraction
        non_expert = runtime_weights - expert_total
        per_layer_expert = expert_total / moe_layers
        kv_gb = estimate_kv_cache_gib(model, n_ctx, kv_quant)
        gpu_weight_budget = safe_budget_gb - kv_gb - recurrent
        if gpu_weight_budget <= 0:
            return None
        cpu_experts_needed = max(0.0, runtime_weights - gpu_weight_budget)
        n_cpu_moe = int(math.ceil(cpu_experts_needed / per_layer_expert)) if cpu_experts_needed > 0 else 0
        n_cpu_moe = max(0, min(moe_layers, n_cpu_moe))
        if n_cpu_moe <= 0:
            return None
        cpu_weights = round(n_cpu_moe * per_layer_expert, 3)
        gpu_weights = max(non_expert, runtime_weights - cpu_weights)
        if gpu_weights > gpu_weight_budget + 0.05:
            # Non-expert weights alone do not fit the GPU budget.
            return None
        gpu_total = round(gpu_weights + kv_gb + recurrent, 2)
        if gpu_total > safe_budget_gb:
            return None
        cpu_fraction = cpu_weights / runtime_weights if runtime_weights > 0 else 1.0
        if cpu_fraction > MAX_HYBRID_CPU_FRACTION:
            return None
        ram_required = round(cpu_weights + HYBRID_RUNTIME_OVERHEAD_GB, 2)
        if ram_required > ram_budget:
            return None
        leftover = max(0.0, safe_budget_gb - gpu_total)
        cache_mib = int(min(2048.0, max(0.0, leftover * 1024.0 * 0.75)))
        return {
            "quant": variant,
            "n_ctx": n_ctx,
            "kv_quant": kv_quant,
            "kv_cache_gb": kv_gb,
            "recurrent_state_gb": recurrent,
            "runtime_weights_gb": runtime_weights,
            "disk_table_gb": disk_table,
            "gpu_memory_gb": gpu_total,
            "ram_memory_gb": ram_required,
            "total_memory_gb": round(gpu_total + ram_required, 2),
            "target": "hybrid",
            "placement": "hybrid",
            "n_gpu_layers": 999,
            "n_cpu_moe": n_cpu_moe,
            "moe_cache_mib": cache_mib,
            "hybrid_cpu_fraction": round(cpu_fraction, 3),
            "estimated_tps": _estimate_decode_tps(model=model, device=device, hybrid_cpu_fraction=cpu_fraction),
        }

    for kv_quant in ("q8_0", "q4_0"):
        for n_ctx in candidates:
            plan = full_plan(n_ctx, kv_quant)
            if plan is not None and (best_full is None or _candidate_rank(plan, target_context) > _candidate_rank(best_full, target_context)):
                best_full = plan
            if allow_hybrid and best_hybrid is None:
                candidate = hybrid_plan(n_ctx, kv_quant)
                if candidate is not None:
                    best_hybrid = candidate
        if best_full is not None or best_hybrid is not None:
            break
    if best_full is not None and best_hybrid is not None:
        if _candidate_rank(best_hybrid, target_context) > _candidate_rank(best_full, target_context):
            return best_hybrid
        return best_full
    return best_full or best_hybrid


def _select_llm(
    report: Any,
    catalog: dict[str, Any],
    *,
    device: dict[str, Any] | None,
    safe_budget_gb: float,
    budget_basis: str,
    target_context: int,
    extra_dirs: list[Path] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    chat_models = (catalog.get("models") or {}).get("chat") or []
    notes: list[str] = []
    min_context = MIN_CONTEXT if budget_basis == "cpu_ram" else SMALL_CONTEXT_TARGET
    fallback_model: dict[str, Any] | None = None
    fallback_choice: dict[str, Any] | None = None
    fallback_rank: tuple[int, int, int, int, int] | None = None
    for model in chat_models:
        variants = list(model.get("quantizations") or [])
        variants.sort(
            key=lambda item: (
                int(item.get("bits") or _quant_bits(str(item.get("quant")))),
                -_quant_preference(str(item.get("quant") or "")),
                float(item.get("size_gib") or 0),
            ),
            reverse=True,
        )
        model_choice: dict[str, Any] | None = None
        model_rank: tuple[int, int, int, int, int] | None = None
        for variant in variants:
            evaluated = _evaluate_variant(
                report=report,
                model=model,
                variant=variant,
                device=device,
                safe_budget_gb=safe_budget_gb,
                budget_basis=budget_basis,
                allow_hybrid=True,
                target_context=target_context,
                min_context=min_context,
            )
            if evaluated is None:
                continue
            rank = _candidate_rank(evaluated, target_context)
            if model_rank is None or rank > model_rank:
                model_choice = evaluated
                model_rank = rank
        if model_choice is not None and model_rank is not None:
            if model_rank[0] == 1:
                return model, model_choice, notes
            if fallback_rank is None or model_rank > fallback_rank:
                fallback_model = model
                fallback_choice = model_choice
                fallback_rank = model_rank
    if fallback_model is not None and fallback_choice is not None:
        return fallback_model, fallback_choice, notes
    return None, None, notes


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
        safe_budget = round(total_memory, 2)
        display_attached = bool(getattr(report, "display_attached", True))
        device_capacity = safe_budget
    elif has_gpu:
        budget_basis = "vram"
        vram_total = float(getattr(gpu, "vram_total_gb", 0.0) or 0.0)
        display_attached = bool(getattr(gpu, "is_display_active", False)) or bool(getattr(report, "display_attached", False))
        from backend.hardware.probe import compute_safe_vram_budget_gb

        safe_budget = compute_safe_vram_budget_gb(total_vram_gb=vram_total, display_attached=display_attached)
        device_capacity = vram_total
    else:
        budget_basis = "cpu_ram"
        from backend.hardware.probe import compute_cpu_ram_budget_gb

        safe_budget = compute_cpu_ram_budget_gb(float(getattr(report, "ram_available_gb", 0.0) or 0.0))
        display_attached = bool(getattr(report, "display_attached", False))
        device_capacity = safe_budget

    target_context = _target_context_for_capacity(device_capacity)
    model, evaluated, notes = _select_llm(
        report,
        catalog,
        device=device,
        safe_budget_gb=safe_budget,
        budget_basis=budget_basis,
        target_context=target_context,
        extra_dirs=model_source_dirs,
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
        "moe": model.get("moe") or {"enabled": False},
        "files": copy.deepcopy(variant.get("files") or []),
        "local_path": _resolve_local(first_filename, model_source_dirs),
        "target": evaluated["target"],
        "placement": evaluated["placement"],
        "n_ctx": evaluated["n_ctx"],
        "n_gpu_layers": evaluated["n_gpu_layers"],
        "n_cpu_moe": evaluated["n_cpu_moe"],
        "moe_cache_mib": evaluated["moe_cache_mib"],
        "cache_type_k": evaluated["kv_quant"],
        "cache_type_v": evaluated["kv_quant"],
        "kv_cache_gb": evaluated["kv_cache_gb"],
        "recurrent_state_gb": evaluated["recurrent_state_gb"],
        "runtime_weights_gb": evaluated["runtime_weights_gb"],
        "disk_table_gb": evaluated["disk_table_gb"],
        "gpu_memory_gb": evaluated["gpu_memory_gb"],
        "ram_memory_gb": evaluated["ram_memory_gb"],
        "total_memory_gb": evaluated["total_memory_gb"],
        "hybrid_cpu_fraction": evaluated["hybrid_cpu_fraction"],
        "estimated_tps": evaluated["estimated_tps"],
        "context_candidates": [
            {
                "n_ctx": n_ctx,
                "kv_cache_gb": estimate_kv_cache_gib(model, n_ctx, evaluated["kv_quant"]),
            }
            for n_ctx in _context_candidates(model, target_context)
        ],
    })
    # Keep the launch-critical filename first for split GGUFs.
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

    if evaluated["target"] == "hybrid":
        notes.append(
            f"Qwen4 hybrid plan: {evaluated['n_cpu_moe']} MoE layers on CPU, "
            f"{evaluated['gpu_memory_gb']} GB GPU + {evaluated['ram_memory_gb']} GB system RAM at {evaluated['n_ctx']} context."
        )
        if float(evaluated.get("disk_table_gb") or 0.0) > 0:
            notes.append(f"About {evaluated['disk_table_gb']} GB of lookup tables stay on disk; keep the model on an SSD.")
    if policy == "low_memory":
        notes.append("Low-memory policy: indexing uses the GPU for embeddings while the chat model is unloaded; chat is paused during indexing.")
        if device_capacity < HIGH_MEMORY_THRESHOLD_GB:
            notes.append("GPU reranking is disabled below 24 GB VRAM; the CPU reranker is used.")
    else:
        notes.append("High-memory policy: the GPU embedding and reranking models stay resident alongside the chat model.")
    if device is None and has_gpu:
        notes.append("No exact GPU catalog match; using detected VRAM only.")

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


def clear_hardware_plan_cache() -> None:
    cached_hardware_plan.cache_clear()
