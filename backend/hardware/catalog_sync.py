from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from backend.config import MODEL_CATALOG_PATH

SITE_MODELS_URL = "https://studiotvai.com/api/models.json"
SITE_GPUS_URL = "https://studiotvai.com/api/gpus.json"
SITE_MODEL_URL = "https://studiotvai.com/api/models/{model_id}.json"
HF_TREE_URL = "https://huggingface.co/api/models/{repo}/tree/main?recursive=true"

CURATED_MODEL_IDS = [
    "qwen4-35b-a3b",
    "qwen3.8-27b",
    "qwen3.6-27b",
    "qwen3.5-27b",
    "qwen3.6-35b-a3b",
    "qwen3.5-35b-a3b",
    "qwen3-32b",
    "qwen3-30b-a3b",
    "qwen3.5-9b",
    "qwen3-14b",
    "qwen3-8b",
    "qwen3.5-4b",
    "qwen3-4b",
    "qwen3.5-2b",
    "qwen3.5-0.8b",
]

REPRESENTATIVE_QUANTS = {
    4: ["Q4_K_M", "UD-Q4_K_XL", "UD-Q4_K_M", "IQ4_NL", "UD-IQ4_NL", "Q4_K_S", "IQ4_XS", "Q4_0"],
    5: ["Q5_K_M", "UD-Q5_K_XL", "UD-Q5_K_M", "Q5_K_S"],
    6: ["Q6_K", "UD-Q6_K_XL", "UD-Q6_K", "Q6_K_S"],
    8: ["Q8_0", "UD-Q8_K_XL", "UD-Q8_K_XL"],
}

# Qwen4 carries an n-gram/engram lookup table inside the GGUF files. llama.cpp
# reads that table from disk instead of keeping it in RAM, so keep it out of
# the runtime weight estimate while still reporting the full download size.
MODEL_OVERRIDES: dict[str, dict[str, Any]] = {
    "qwen4-35b-a3b": {
        "moe": {
            "enabled": True,
            "moe_layers": 40,
            "expert_fraction": 0.78,
            "runtime_weight_fraction": 0.6227,
            "disk_table": True,
            "mtp": True,
        },
    },
}


def _round(value: Any, digits: int = 2) -> float:
    try:
        return round(float(value), digits)
    except Exception:
        return 0.0


def _quant_bits(name: str) -> int | None:
    match = re.search(r"(?:iq|q)(\d)", name.lower())
    if not match:
        return None
    return int(match.group(1))


def _fetch_json(client: httpx.Client, url: str) -> Any:
    response = client.get(url, timeout=60.0)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.json()


def _gpu_family(group: str, name: str) -> str | None:
    group_value = str(group or "")
    name_value = str(name or "")
    if group_value == "Workstation & consumer" and "GeForce" in name_value:
        return "geforce"
    if group_value == "Laptop GPUs" and "GeForce" in name_value:
        return "geforce_laptop"
    if group_value == "Unified memory" and name_value.startswith("Mac"):
        return "mac"
    return None


def _gpu_alias(name: str) -> str:
    cleaned = re.split(r"\s+(?:[\u2014\u2013\u00b7-]|GB\s*[\u2014\u2013\u00b7-])\s+", str(name or ""), maxsplit=1)[0]
    cleaned = re.split(r"\s+[\u2014\u2013\u00b7]\s+", str(name or ""), maxsplit=1)[0]
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_gpus(raw_gpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for raw in raw_gpus:
        name = str(raw.get("name") or "").replace("\ufffd", "\u00b7")
        family = _gpu_family(str(raw.get("group") or ""), name)
        if not family:
            continue
        gpus.append({
            "id": str(raw.get("id")),
            "name": name,
            "family": family,
            "group": str(raw.get("group") or ""),
            "memory_gb": _round(raw.get("memoryGB")),
            "bandwidth_tbs": _round(raw.get("bandwidthTBs"), 3),
            "unified_memory": family == "mac",
            "alias": _gpu_alias(name),
        })
    return gpus


def _hf_tree(client: httpx.Client, repo: str, cache: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    if repo in cache:
        return cache[repo]
    try:
        data = _fetch_json(client, HF_TREE_URL.format(repo=quote(repo, safe="/")))
    except Exception:
        data = []
    files = [item for item in data if isinstance(item, dict) and item.get("type") == "file"] if isinstance(data, list) else []
    cache[repo] = files
    return files


def _match_quant_files(files: list[dict[str, Any]], quant: str) -> list[dict[str, Any]]:
    quant_lower = quant.lower()
    matches: list[dict[str, Any]] = []
    for item in files:
        path = str(item.get("path") or "")
        lower_path = path.lower()
        if not lower_path.endswith(".gguf"):
            continue
        parts = path.split("/")
        basename = parts[-1]
        lower_base = basename.lower()
        if "mmproj" in lower_base or "imatrix" in lower_base:
            continue
        if any(segment.lower() in {"mtp", "engram"} for segment in parts[:-1]):
            continue
        in_named_dir = any(segment.lower() == quant_lower for segment in parts[:-1])
        stem = basename[:-5]
        base_without_split = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        token_match = base_without_split.lower().endswith(f"-{quant_lower}") or f"-{quant_lower}-" in lower_base
        if in_named_dir or token_match:
            matches.append(item)
    matches.sort(key=lambda item: str(item.get("path") or ""))
    return matches


def _resolve_variant(
    client: httpx.Client,
    *,
    repo: str,
    quant: str,
    tree_cache: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    files = _hf_tree(client, repo, tree_cache)
    matches = _match_quant_files(files, quant)
    if not matches:
        return None
    resolved_files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in matches:
        source = str(item.get("path") or "")
        filename = Path(source).name
        if filename.lower() in seen:
            continue
        seen.add(filename.lower())
        size = int(item.get("size") or 0)
        if size <= 0:
            continue
        resolved_files.append({
            "filename": filename,
            "source_filename": source,
            "size_bytes": size,
        })
    if not resolved_files or len(resolved_files) != len(matches):
        return None
    resolved_files.sort(key=lambda item: item["filename"])
    total = sum(int(item["size_bytes"]) for item in resolved_files)
    return {
        "quant": quant,
        "bits": _quant_bits(quant),
        "repo_id": repo,
        "filename": resolved_files[0]["filename"],
        "source_filename": resolved_files[0]["source_filename"],
        "size_bytes": total,
        "size_gib": _round(total / (1024 ** 3)),
        "files": resolved_files,
    }


def _candidate_repos(model_payload: dict[str, Any]) -> list[str]:
    repos: list[str] = []
    primary = str((model_payload.get("ggufFiles") or {}).get("repo") or "").strip()
    if primary:
        repos.append(primary)
    more = (model_payload.get("ggufFiles") or {}).get("more") or {}
    more_repo = str(more.get("repo") or "").strip() if isinstance(more, dict) else ""
    if more_repo and more_repo not in repos:
        repos.append(more_repo)
    return repos


def _repo_gib_map(model_payload: dict[str, Any], repo: str) -> dict[str, Any]:
    gguf = model_payload.get("ggufFiles") or {}
    if str(gguf.get("repo") or "") == repo:
        return dict(gguf.get("gib") or {})
    more = gguf.get("more") or {}
    if isinstance(more, dict) and str(more.get("repo") or "") == repo:
        return dict(more.get("gib") or {})
    return {}


def _select_quant_names(model_id: str, model_payload: dict[str, Any], max_download_gib: float) -> list[tuple[str, str, float]]:
    repos = _candidate_repos(model_payload)
    candidates: list[tuple[str, str, float]] = []
    if model_id == "qwen4-35b-a3b":
        for repo in repos:
            for quant, gib in _repo_gib_map(model_payload, repo).items():
                bits = _quant_bits(str(quant))
                if bits is None or not (4 <= bits <= 8):
                    continue
                if float(gib or 0) > max_download_gib:
                    continue
                candidates.append((str(quant), repo, float(gib)))
        seen: set[str] = set()
        result: list[tuple[str, str, float]] = []
        for quant, repo, gib in candidates:
            key = quant.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append((quant, repo, gib))
        return result

    for bits in (4, 5, 6, 8):
        for preferred in REPRESENTATIVE_QUANTS[bits]:
            chosen: tuple[str, str, float] | None = None
            for repo in repos:
                gib_map = _repo_gib_map(model_payload, repo)
                if preferred in gib_map and float(gib_map[preferred] or 0) <= max_download_gib:
                    chosen = (preferred, repo, float(gib_map[preferred] or 0))
                    break
            if chosen is not None:
                candidates.append(chosen)
                break
    return candidates


def _architecture_layers(architecture: str) -> int | None:
    match = re.search(r"(\d+)\s+layers", str(architecture or ""), re.IGNORECASE)
    return int(match.group(1)) if match else None


def _normalize_model(
    client: httpx.Client,
    *,
    model_id: str,
    model_payload: dict[str, Any],
    tree_cache: dict[str, list[dict[str, Any]]],
    max_download_gib: float,
) -> dict[str, Any] | None:
    quant_names = _select_quant_names(model_id, model_payload, max_download_gib)
    variants: list[dict[str, Any]] = []
    for quant, repo, site_gib in quant_names:
        resolved = _resolve_variant(client, repo=repo, quant=quant, tree_cache=tree_cache)
        if resolved is None:
            continue
        resolved["site_size_gib"] = _round(site_gib)
        resolved["quality_rank"] = _quant_bits(quant) or 0
        variants.append(resolved)
    if not variants:
        return None
    variants.sort(key=lambda item: (int(item.get("bits") or 0), float(item.get("size_gib") or 0)), reverse=True)

    parameters = _round(model_payload.get("parameters"), 2)
    active = model_payload.get("activeParameters")
    active_parameters = _round(active, 2) if active is not None else None
    is_moe = active_parameters is not None and parameters > 0 and active_parameters < parameters * 0.5
    architecture = str(model_payload.get("architecture") or "")
    layers = _architecture_layers(architecture)
    override = dict(MODEL_OVERRIDES.get(model_id) or {})
    moe_cfg = dict(override.get("moe") or {})
    if is_moe and not moe_cfg.get("enabled"):
        moe_cfg = {
            "enabled": True,
            "moe_layers": layers or 32,
            "expert_fraction": 0.75,
            "runtime_weight_fraction": 1.0,
            "disk_table": False,
            "mtp": False,
        }
    if not is_moe:
        moe_cfg = {"enabled": False}

    entry = {
        "id": model_id,
        "name": str(model_payload.get("name") or model_id),
        "repo": str(model_payload.get("repo") or ""),
        "family": "qwen",
        "parameters_b": parameters,
        "active_parameters_b": active_parameters,
        "max_context": int(model_payload.get("maxContext") or 32768),
        "architecture": architecture,
        "layers": layers,
        "weights_gib": dict(model_payload.get("weightsGiB") or {}),
        "kv_cache_gib_per_request": list(model_payload.get("kvCacheGiBPerRequest") or []),
        "recurrent_state_gib_per_request": _round(model_payload.get("recurrentStateGiBPerRequest")),
        "runs_with": list(model_payload.get("runsWith") or []),
        "provisional": bool(model_payload.get("provisional")),
        "page": str(model_payload.get("page") or ""),
        "calculator": str(model_payload.get("calculator") or ""),
        "updated": str(model_payload.get("updated") or ""),
        "moe": moe_cfg,
        "quantizations": variants,
    }
    return entry


def build_catalog(
    *,
    max_download_gib: float = 60.0,
    curated_ids: list[str] | None = None,
    output_path: Path = MODEL_CATALOG_PATH,
    roles_path: Path | None = None,
) -> dict[str, Any]:
    selected_ids = list(curated_ids or CURATED_MODEL_IDS)
    roles_file = roles_path or (Path(__file__).resolve().parent / "model_roles.json")
    roles = json.loads(roles_file.read_text(encoding="utf-8"))
    tree_cache: dict[str, list[dict[str, Any]]] = {}
    with httpx.Client(follow_redirects=True) as client:
        models_index = _fetch_json(client, SITE_MODELS_URL)
        gpus_payload = _fetch_json(client, SITE_GPUS_URL)
        gpus = _build_gpus(list(gpus_payload.get("gpus") or []))
        chat_models: list[dict[str, Any]] = []
        for model_id in selected_ids:
            try:
                payload = _fetch_json(client, SITE_MODEL_URL.format(model_id=model_id))
            except Exception:
                continue
            entry = _normalize_model(
                client,
                model_id=model_id,
                model_payload=payload,
                tree_cache=tree_cache,
                max_download_gib=max_download_gib,
            )
            if entry is not None:
                chat_models.append(entry)
    catalog = {
        "schema_version": 2,
        "source": {
            "name": "StudioTV LLM VRAM Calculator",
            "url": "https://studiotvai.com/llm-vram-calculator",
            "models_url": SITE_MODELS_URL,
            "gpus_url": SITE_GPUS_URL,
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "StudioTV, https://studiotvai.com",
            "rules_version": str(models_index.get("rulesVersion") or ""),
            "models_updated": str(models_index.get("updated") or ""),
            "generated_with": "backend.hardware.catalog_sync",
            "download_cap_gib": max_download_gib,
        },
        "gpus": gpus,
        "models": {
            "chat": chat_models,
            "embedding": list(roles.get("embedding") or []),
            "reranker": list(roles.get("reranker") or []),
            "vlm": list(roles.get("vlm") or []),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the local hardware/model catalog snapshot")
    parser.add_argument("--max-download-gib", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=MODEL_CATALOG_PATH)
    args = parser.parse_args()
    catalog = build_catalog(max_download_gib=args.max_download_gib, output_path=args.output)
    print(
        f"Wrote {args.output}: {len(catalog['models']['chat'])} chat models, "
        f"{sum(len(m.get('quantizations') or []) for m in catalog['models']['chat'])} variants, "
        f"{len(catalog['gpus'])} GPUs"
    )


if __name__ == "__main__":
    main()
