from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

from backend.config import BIN_DIR, MODEL_CATALOG_PATH, MODELS_DIR
from backend.platform_support import default_llama_server_path, subprocess_platform_kwargs

try:
    import pynvml  # type: ignore
except Exception:  # pragma: no cover
    pynvml = None

try:
    import cpuinfo  # type: ignore
except Exception:  # pragma: no cover
    cpuinfo = None

if sys.platform == "win32":
    try:
        import wmi  # type: ignore
    except Exception:  # pragma: no cover
        wmi = None
else:  # pragma: no cover
    wmi = None

GB = 1024 ** 3


@dataclass
class GpuInfo:
    name: str
    vendor: str
    vram_total_gb: float
    vram_free_gb: float
    cuda_capable: bool = False
    cuda_compute_capability: str | None = None
    vulkan_capable: bool = False
    driver_version: str | None = None
    is_display_active: bool = False
    source: str = "unknown"
    backend: str = "unknown"  # cuda|vulkan|cpu|unknown


@dataclass
class HardwareReport:
    os: str
    cpu_name: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    avx2: bool
    avx512: bool
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    llama_devices_raw: str = ""
    selected_gpu: GpuInfo | None = None
    safe_vram_budget_gb: float = 0.0
    budget_basis: str = "cpu_ram"  # vram|cpu_ram
    display_attached: bool = False
    notes: list[str] = field(default_factory=list)


def _bytes_to_gb(value: int | float | None) -> float:
    if not value:
        return 0.0
    return round(float(value) / GB, 2)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def detect_cpu() -> dict[str, Any]:
    name = platform.processor() or "Unknown CPU"
    avx2 = False
    avx512 = False
    if cpuinfo is not None:
        try:
            info = cpuinfo.get_cpu_info()
            name = info.get("brand_raw") or name
            flags = set(info.get("flags") or [])
            avx2 = "avx2" in flags
            avx512 = any(f.startswith("avx512") for f in flags)
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                reg_name = winreg.QueryValueEx(k, "ProcessorNameString")[0]
                if reg_name:
                    name = str(reg_name).strip()
        except Exception:
            pass
        if not avx2:
            avx2 = os.environ.get("BRIEFCASE_ASSUME_AVX2", "0") == "1"
        if not avx512:
            avx512 = os.environ.get("BRIEFCASE_ASSUME_AVX512", "0") == "1"
    return {
        "cpu_name": name,
        "cpu_cores_physical": psutil.cpu_count(logical=False) or 1,
        "cpu_cores_logical": psutil.cpu_count(logical=True) or 1,
        "avx2": avx2,
        "avx512": avx512,
    }


def _detect_nvidia_gpus() -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    if pynvml is None:
        return gpus
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            cc = None
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(h)
                cc = f"{major}.{minor}"
            except Exception:
                cc = None
            driver = None
            try:
                dv = pynvml.nvmlSystemGetDriverVersion()
                driver = dv.decode() if isinstance(dv, bytes) else str(dv)
            except Exception:
                pass
            display_active = False
            try:
                display_active = bool(pynvml.nvmlDeviceGetDisplayActive(h))
            except Exception:
                display_active = False
            gpus.append(
                GpuInfo(
                    name=str(name).strip(),
                    vendor="NVIDIA",
                    vram_total_gb=_bytes_to_gb(mem.total),
                    vram_free_gb=_bytes_to_gb(mem.free),
                    cuda_capable=True,
                    cuda_compute_capability=cc,
                    vulkan_capable=True,
                    driver_version=driver,
                    is_display_active=display_active,
                    source="pynvml",
                    backend="cuda",
                )
            )
    except Exception:
        return gpus
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return gpus


def _detect_wmi_gpus() -> list[GpuInfo]:
    results: list[GpuInfo] = []
    if sys.platform != "win32" or wmi is None:
        return results
    try:
        c = wmi.WMI()
        for vc in c.Win32_VideoController():
            name = (getattr(vc, "Name", None) or "Unknown GPU").strip()
            adapter_ram = getattr(vc, "AdapterRAM", None)
            vram_bytes = 0
            if adapter_ram is not None:
                try:
                    vram_bytes = int(adapter_ram)
                    if vram_bytes < 0 or vram_bytes > 4 * GB:
                        vram_bytes = 0
                except Exception:
                    vram_bytes = 0
            upper = name.upper()
            if "NVIDIA" in upper:
                vendor = "NVIDIA"
            elif "AMD" in upper or "RADEON" in upper:
                vendor = "AMD"
            elif "INTEL" in upper:
                vendor = "Intel"
            else:
                vendor = "Unknown"
            hres = getattr(vc, "CurrentHorizontalResolution", None)
            vres = getattr(vc, "CurrentVerticalResolution", None)
            bpp = getattr(vc, "CurrentBitsPerPixel", None)
            display_active = bool((hres and int(hres) > 0 and vres and int(vres) > 0) or (bpp and int(bpp) > 0))
            backend = "cuda" if vendor == "NVIDIA" else ("vulkan" if vendor in {"AMD", "Intel"} else "unknown")
            results.append(
                GpuInfo(
                    name=name,
                    vendor=vendor,
                    vram_total_gb=_bytes_to_gb(vram_bytes),
                    vram_free_gb=0.0,
                    cuda_capable=(vendor == "NVIDIA"),
                    vulkan_capable=(vendor in {"NVIDIA", "AMD", "Intel"}),
                    driver_version=getattr(vc, "DriverVersion", None),
                    is_display_active=display_active,
                    source="wmi",
                    backend=backend,
                )
            )
    except Exception:
        return results
    return results


def _merge_gpu_lists(nvidia: list[GpuInfo], wmi_gpus: list[GpuInfo]) -> list[GpuInfo]:
    merged: list[GpuInfo] = []
    wmi_by_norm = {re.sub(r"[^a-z0-9]+", "", g.name.lower()): g for g in wmi_gpus}
    used = set()
    for g in nvidia:
        key = re.sub(r"[^a-z0-9]+", "", g.name.lower())
        match = wmi_by_norm.get(key)
        if match is None:
            for k, w in wmi_by_norm.items():
                if key and (key in k or k in key):
                    match = w
                    key = k
                    break
        if match:
            used.add(key)
            g.is_display_active = bool(g.is_display_active or match.is_display_active)
            if g.vram_total_gb <= 0 and match.vram_total_gb > 0:
                g.vram_total_gb = match.vram_total_gb
            if not g.driver_version:
                g.driver_version = match.driver_version
        merged.append(g)
    for k, w in wmi_by_norm.items():
        if k in used:
            continue
        if w.vendor == "NVIDIA" and any(x.vendor == "NVIDIA" and re.sub(r"[^a-z0-9]+", "", x.name.lower()) == k for x in merged):
            continue
        merged.append(w)
    return merged


def _list_llama_devices(llama_server_path: Path | None = None) -> str:
    exe = llama_server_path or default_llama_server_path(BIN_DIR)
    if not exe.exists():
        return ""
    try:
        proc = subprocess.run(
            [str(exe), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=10,
            **subprocess_platform_kwargs(),
        )
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return out.strip()
    except Exception:
        return ""


def select_target_gpu(gpus: list[GpuInfo]) -> GpuInfo | None:
    if not gpus:
        return None
    def score(g: GpuInfo):
        discrete_bonus = 1 if g.vendor in {"NVIDIA", "AMD", "Intel"} else 0
        return (discrete_bonus, g.vram_total_gb, g.vram_free_gb)
    return sorted(gpus, key=score, reverse=True)[0]


def compute_safe_vram_budget_gb(*, total_vram_gb: float, display_attached: bool, co_resident_gb: float = 0.0) -> float:
    os_display_reserve = 1.75 if display_attached else 0.5
    compute_buffer = 0.6
    safe = total_vram_gb - os_display_reserve - co_resident_gb - compute_buffer
    return round(max(0.0, safe), 2)


def compute_cpu_ram_budget_gb(available_ram_gb: float) -> float:
    return round(max(0.0, available_ram_gb * 0.60), 2)


def load_model_catalog(path: Path = MODEL_CATALOG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def _resolve_local_model_path(filename: str, extra_dirs: list[Path] | None = None) -> str | None:
    dirs = [MODELS_DIR, BIN_DIR]
    if extra_dirs:
        dirs = extra_dirs + dirs
    for d in dirs:
        p = d / filename
        if p.exists():
            return str(p)
    return None


def embedding_backend_for_tier(tier: str | None) -> str:
    """Use the bundled local semantic embedder for every known hardware tier.

    Tier 1 runs Qwen3-Embedding-0.6B on CPU; higher tiers follow the catalog
    placement. The hashed embedder is only an explicit fast-mode/degraded
    fallback, not the default for balanced indexing.
    """
    value = str(tier or "").strip().lower()
    if value in {"tier1", "low", "low_end", "tier2", "medium", "mid", "tier3", "high", "high_end"}:
        return "llama"
    return "hash"


def select_model_tier(report: HardwareReport, catalog: dict[str, Any], model_source_dirs: list[Path] | None = None) -> dict[str, Any]:
    gpu = report.selected_gpu
    has_discrete = gpu is not None and gpu.vram_total_gb > 0
    total_vram = gpu.vram_total_gb if gpu else 0.0
    display_attached = bool(gpu.is_display_active) if gpu else report.display_attached
    if has_discrete:
        safe_vram = compute_safe_vram_budget_gb(total_vram_gb=total_vram, display_attached=display_attached)
        basis = "vram"
    else:
        safe_vram = compute_cpu_ram_budget_gb(report.ram_available_gb)
        basis = "cpu_ram"

    # Tier selection
    if (not has_discrete) or safe_vram < 7.5:
        tier = "tier1"
    elif safe_vram < 20:
        tier = "tier2"
    else:
        tier = "tier3"

    tier_cfg = catalog["models"][tier]
    # pick LLM based on safe_vram
    llm_choices = tier_cfg["llm"]
    chosen_llm = llm_choices[0]
    for cand in llm_choices:
        min_v = float(cand.get("min_safe_vram_gb", 0))
        if safe_vram >= min_v:
            chosen_llm = cand
    embedding = tier_cfg["embedding"][0]
    embedding_backend = str(tier_cfg.get("embedding_backend") or embedding_backend_for_tier(tier)).strip().lower()
    if embedding_backend not in {"hash", "llama"}:
        embedding_backend = embedding_backend_for_tier(tier)
    reranker = tier_cfg["reranker"][0]
    # placement rules
    llm_target = "gpu" if has_discrete else "cpu"
    embed_target = "cpu"
    rerank_target = "cpu"
    if tier == "tier2":
        embed_target = "cpu" if total_vram <= 12 else "gpu"
        rerank_target = "cpu" if total_vram <= 12 else "gpu"
    elif tier == "tier3":
        embed_target = "gpu" if has_discrete else "cpu"
        rerank_target = "gpu" if has_discrete else "cpu"

    vlm = catalog["models"]["vlm"][0]
    vlm_note = "Installed during setup; loaded on demand and never concurrent with main LLM on <24GB GPUs."
    if tier == "tier3":
        vlm = catalog["models"]["vlm"][1]

    def enrich(model: dict[str, Any], target: str) -> dict[str, Any]:
        m = dict(model)
        m["local_path"] = _resolve_local_model_path(m["filename"], model_source_dirs)
        m["target"] = target
        return m

    reranker_selection = enrich(reranker, rerank_target)
    tokenizer_filename = str(reranker.get("tokenizer_filename") or "")
    reranker_selection["tokenizer_local_path"] = (
        _resolve_local_model_path(tokenizer_filename, model_source_dirs) if tokenizer_filename else None
    )

    return {
        "tier": tier,
        "safe_vram_budget_gb": safe_vram,
        "budget_basis": basis,
        "display_attached": display_attached,
        "selected_gpu_name": gpu.name if gpu else None,
        "llm": enrich(chosen_llm, llm_target),
        "embedding": enrich(embedding, embed_target),
        "embedding_backend": embedding_backend,
        "reranker": reranker_selection,
        "vlm": enrich(vlm, "gpu" if has_discrete else "cpu"),
        "vlm_policy": {"on_demand": False, "installed_at_setup": True, "concurrent_with_main_llm": bool(tier == "tier3"), "note": vlm_note},
        "notes": [],
    }


@lru_cache(maxsize=1)
def cached_model_selection() -> dict[str, Any]:
    report = probe_hardware()
    catalog = load_model_catalog()
    return select_model_tier(report, catalog)


def reset_model_selection_cache() -> None:
    cached_model_selection.cache_clear()


def detect_gpus() -> list[GpuInfo]:
    nvidia = _detect_nvidia_gpus()
    wmi_gpus = _detect_wmi_gpus()
    return _merge_gpu_lists(nvidia, wmi_gpus)


def probe_hardware(llama_server_path: Path | None = None) -> HardwareReport:
    cpu = detect_cpu()
    vm = psutil.virtual_memory()
    gpus = detect_gpus()
    selected = select_target_gpu(gpus)
    llama_devices_raw = _list_llama_devices(llama_server_path)
    display_attached = bool(selected.is_display_active) if selected else any(g.is_display_active for g in gpus)
    notes: list[str] = []
    if not gpus:
        notes.append("No discrete GPU detected; using CPU/RAM budget.")
    if selected and selected.vendor != "NVIDIA":
        notes.append("Non-NVIDIA GPU selected; Vulkan backend may be required.")
    if llama_devices_raw:
        notes.append("llama-server --list-devices output captured.")
    return HardwareReport(
        os=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_name=cpu["cpu_name"],
        cpu_cores_physical=cpu["cpu_cores_physical"],
        cpu_cores_logical=cpu["cpu_cores_logical"],
        avx2=cpu["avx2"],
        avx512=cpu["avx512"],
        ram_total_gb=round(vm.total / GB, 2),
        ram_available_gb=round(vm.available / GB, 2),
        gpus=gpus,
        llama_devices_raw=llama_devices_raw,
        selected_gpu=selected,
        display_attached=display_attached,
        notes=notes,
    )


def hardware_report_to_dict(report: HardwareReport) -> dict[str, Any]:
    d = asdict(report)
    return d

