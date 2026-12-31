from __future__ import annotations

import asyncio
import copy
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from backend.config import MODELS_DIR
from backend.hardware.planner import cached_hardware_plan
from backend.inference.chat_priority import chat_priority_snapshot
from backend.inference.downloader import ModelDownloader
from backend.inference.llama_server import (
    LlamaServerSupervisor,
    ServerLaunchConfig,
    llama_server_supports_flag,
)
from backend.storage.sqlite_store import get_connection, get_setting, set_setting

logger = logging.getLogger(__name__)

LLAMA_SERVER_HOST = "127.0.0.1"
LLAMA_SERVER_PORT = 8081


def detect_quantization(filename: str) -> str:
    lower = filename.lower()
    patterns = [
        r"iq\d+(?:_[a-z0-9]+)*",
        r"q\d+(?:_[a-z0-9]+)*",
        r"f16|fp16|bf16|f32|fp32|q8_0",
    ]
    for pattern in patterns:
        match = re.search(pattern, lower)
        if match:
            return match.group(0).upper()
    return "UNKNOWN"


class InferenceManager:
    def __init__(self) -> None:
        self.supervisor = LlamaServerSupervisor()
        self.downloader = ModelDownloader()
        self.downloader.on_ready = self._on_download_ready
        self._active_model: dict[str, Any] | None = self._load_active_model()
        if self._active_model and self._active_model.get("path") and Path(str(self._active_model["path"])).exists():
            self.downloader.mark_ready(
                path=Path(str(self._active_model["path"])),
                size_bytes=int(self._active_model.get("size_bytes") or 0),
                sha256=str(self._active_model.get("sha256") or ""),
                model_id=str(self._active_model.get("name") or self._active_model.get("filename")),
            )
        self._start_lock = threading.Lock()
        self._state: dict[str, object] = {
            "loaded_model": self._active_model.get("filename") if self._active_model else None,
            "selected_gpu": None,
            "plan": None,
            "safe_vram_budget_gb": None,
            "n_ctx": None,
            "llm_target": None,
            "server_phase": "stopped",
            "server_error": None,
            "suspended_for_ingestion": False,
        }

    def _load_active_model(self) -> dict[str, Any] | None:
        try:
            conn = get_connection()
            try:
                path = get_setting(conn, "active_model_path", None)
                if not path:
                    return None
                if not Path(str(path)).exists():
                    return None
                size = get_setting(conn, "active_model_size_bytes", None)
                if size is None:
                    try:
                        size = Path(str(path)).stat().st_size
                    except Exception as exc:
                        logger.debug("Could not stat active model at %s: %s", path, exc)
                        size = 0
                return {
                    "name": Path(str(path)).stem,
                    "filename": Path(str(path)).name,
                    "path": str(path),
                    "size_bytes": int(size or 0),
                    "sha256": get_setting(conn, "active_model_sha256", None),
                    "quant": get_setting(conn, "active_model_quant", detect_quantization(Path(str(path)).name)),
                    "vram_footprint_gb": round(int(size or 0) / (1024 ** 3), 2),
                    "source": get_setting(conn, "active_model_source", "cache"),
                    "verified": bool(get_setting(conn, "active_model_verified", True)),
                }
            finally:
                conn.close()
        except Exception as exc:
            logger.warning("Failed to load active model metadata: %s", exc)
            return None

    def _persist_active_model(self, record: dict[str, Any], *, sqlite_path: Path | None = None) -> None:
        try:
            conn = get_connection(sqlite_path) if sqlite_path else get_connection()
            try:
                set_setting(conn, "active_model_path", record.get("path"))
                set_setting(conn, "active_model_sha256", record.get("sha256"))
                set_setting(conn, "active_model_quant", record.get("quant"))
                set_setting(conn, "active_model_size_bytes", record.get("size_bytes"))
                set_setting(conn, "active_model_source", record.get("source"))
                set_setting(conn, "active_model_verified", bool(record.get("verified", True)))
            finally:
                conn.close()
        except Exception as exc:
            logger.warning("Failed to persist active model metadata: %s", exc)

    def register_active_model(self, record: dict[str, Any], *, sqlite_path: Path | None = None) -> None:
        self._active_model = record
        self._state["loaded_model"] = record.get("filename")
        self._state["server_error"] = None
        self._persist_active_model(record, sqlite_path=sqlite_path)
        try:
            path = Path(str(record.get("path") or ""))
            if path.exists():
                self.downloader.mark_ready(
                    path=path,
                    size_bytes=int(record.get("size_bytes") or path.stat().st_size),
                    sha256=str(record.get("sha256") or ""),
                    model_id=str(record.get("name") or path.stem),
                )
        except Exception:
            pass

    def _on_download_ready(self, *, path: Path, size_bytes: int, sha256: str | None, model_id: str | None = None) -> None:
        record = {
            "name": Path(path).stem,
            "filename": Path(path).name,
            "path": str(path),
            "size_bytes": int(size_bytes),
            "sha256": sha256,
            "quant": detect_quantization(Path(path).name),
            "vram_footprint_gb": round(int(size_bytes) / (1024 ** 3), 2),
            "source": "download",
            "verified": True,
            "model_id": model_id,
            "imported_at": datetime.now(timezone.utc).isoformat(),
        }
        self.register_active_model(record)

    def _record_from_path(self, path: Path, *, source: str) -> dict[str, Any]:
        try:
            size = path.stat().st_size
        except Exception:
            size = 0
        return {
            "name": path.stem,
            "filename": path.name,
            "path": str(path),
            "size_bytes": int(size),
            "sha256": None,
            "quant": detect_quantization(path.name),
            "vram_footprint_gb": round(int(size) / (1024 ** 3), 2),
            "source": source,
            "verified": True,
        }

    def _planned_model_record(self, plan: dict[str, Any]) -> dict[str, Any] | None:
        llm = plan.get("llm") or {}
        files = llm.get("files") or []
        filenames = [str(item.get("filename") or "") for item in files if isinstance(item, dict) and item.get("filename")]
        if not filenames:
            filename = str(llm.get("filename") or "")
            if filename:
                filenames = [filename]
        if not filenames:
            return None
        search_dirs = [MODELS_DIR]
        local_path = llm.get("local_path")
        if local_path:
            parent = Path(str(local_path)).parent
            if parent not in search_dirs:
                search_dirs.insert(0, parent)
        for directory in search_dirs:
            if all((directory / name).exists() for name in filenames):
                record = self._record_from_path(directory / filenames[0], source="planned")
                record["name"] = str(llm.get("name") or record["name"])
                record["model_id"] = str(llm.get("id") or llm.get("name") or record["name"])
                record["files"] = filenames
                return record
        return None

    def _resolve_active_model(self) -> dict[str, Any] | None:
        try:
            plan = cached_hardware_plan()
        except Exception:
            plan = {}
        planned = self._planned_model_record(plan)
        if planned is not None:
            if (self._active_model or {}).get("path") != planned["path"]:
                self.register_active_model(planned)
            return planned

        active = self._active_model
        if active and active.get("path") and Path(str(active["path"])).exists():
            planned_names = {
                str(item.get("filename") or "")
                for item in ((plan.get("llm") or {}).get("files") or [])
                if isinstance(item, dict)
            }
            planned_filename = str((plan.get("llm") or {}).get("filename") or "")
            if planned_filename:
                planned_names.add(planned_filename)
            if planned_names and Path(str(active["path"])).name not in planned_names:
                return None
            return active

        snap = self.downloader.snapshot()
        dest = snap.get("destination")
        if snap.get("status") == "ready" and not snap.get("setup") and dest and Path(str(dest)).exists():
            record = self._record_from_path(Path(str(dest)), source="download")
            record["sha256"] = snap.get("sha256")
            self.register_active_model(record)
            return record
        return None

    def _build_launch_config(self, model_record: dict[str, Any], *, n_ctx_override: int | None = None) -> tuple[ServerLaunchConfig, dict[str, Any]]:
        model_path = Path(str(model_record["path"]))
        plan = copy.deepcopy(cached_hardware_plan())
        llm = plan.get("llm") or {}
        n_ctx = int(n_ctx_override or llm.get("n_ctx") or 32768)
        if n_ctx_override is not None:
            llm["n_ctx"] = n_ctx
            llm["context_override"] = True
            plan["llm"] = llm
        n_gpu_layers = int(llm.get("n_gpu_layers") or 0)
        target = str(llm.get("target") or "gpu")
        has_gpu = target in {"gpu", "hybrid"} and n_gpu_layers > 0
        exe = self.supervisor.exe_path
        load_mode = None
        if has_gpu and target == "gpu" and llama_server_supports_flag(exe, "--load-mode"):
            # Avoid keeping the memory-mapped GGUF resident in host RAM when all
            # layers are offloaded to VRAM (newer llama.cpp builds only).
            load_mode = "none"
        n_cpu_moe = int(llm.get("n_cpu_moe") or 0) if target == "hybrid" else None
        moe_cache_mib = int(llm.get("moe_cache_mib") or 0) if target == "hybrid" else None
        cfg = ServerLaunchConfig(
            model_path=model_path,
            host=LLAMA_SERVER_HOST,
            port=LLAMA_SERVER_PORT,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            cache_type_k=str(llm.get("cache_type_k") or "q8_0"),
            cache_type_v=str(llm.get("cache_type_v") or "q8_0"),
            fit_off=llama_server_supports_flag(exe, "--fit"),
            no_mmap=False,
            load_mode=load_mode,
            n_cpu_moe=n_cpu_moe,
            moe_cache_mib=moe_cache_mib,
        )
        llm_target = dict(llm)
        llm_target["resolved_path"] = str(model_path)
        llm_target["n_gpu_layers"] = cfg.n_gpu_layers
        llm_target["n_cpu_moe"] = cfg.n_cpu_moe
        meta = {
            "plan": plan,
            "n_ctx": n_ctx,
            "llm_target": llm_target,
            "has_gpu": has_gpu,
        }
        return cfg, meta

    def _wait_until_ready(self, timeout: float = 180.0) -> dict[str, Any]:
        url = f"http://{LLAMA_SERVER_HOST}:{LLAMA_SERVER_PORT}/health"
        deadline = time.monotonic() + max(1.0, timeout)
        while time.monotonic() < deadline:
            if not self.supervisor.is_running():
                tail = " | ".join(self.supervisor.logs(8))
                raise RuntimeError(f"llama-server exited during startup. {tail}".strip())
            try:
                with httpx.Client(timeout=2.0) as client:
                    resp = client.get(url)
                if resp.status_code == 200:
                    self._state["server_phase"] = "running"
                    self._state["server_error"] = None
                    return {"ok": True, "pid": self.supervisor.process.pid if self.supervisor.process else None}
            except Exception:
                pass
            time.sleep(0.5)
        tail = " | ".join(self.supervisor.logs(8))
        raise RuntimeError(f"Timed out waiting for llama-server to become ready. {tail}".strip())

    def restart_with_context(self, n_ctx: int, *, wait_timeout: float = 180.0) -> dict[str, Any]:
        """Restart the planned model server at a lower context while preserving launch flags."""
        with self._start_lock:
            active = self._resolve_active_model()
            if not active:
                raise RuntimeError("No local GGUF model is available. Download or import a model first.")
            cfg, meta = self._build_launch_config(active, n_ctx_override=int(n_ctx))
            if self.supervisor.is_running():
                self.supervisor.stop()
            started = self.supervisor.start(cfg)
            self._wait_until_ready(timeout=wait_timeout)
            self._state.update({
                "selected_gpu": meta["plan"].get("selected_gpu_name"),
                "plan": meta["plan"],
                "safe_vram_budget_gb": meta["plan"].get("safe_budget_gb"),
                "n_ctx": int(meta["n_ctx"]),
                "llm_target": meta["llm_target"],
                "server_phase": "running",
                "server_error": None,
                "suspended_for_ingestion": False,
            })
            return {"ok": True, "n_ctx": int(meta["n_ctx"]), "pid": started.get("pid")}

    def suspend_for_ingestion(self) -> dict[str, Any]:
        """Unload the local chat model so heavy indexing gets the whole GPU."""
        with self._start_lock:
            was_running = self.supervisor.is_running()
            if was_running:
                self.supervisor.stop()
            self._state["suspended_for_ingestion"] = was_running
            if was_running:
                self._state["server_phase"] = "suspended"
                self._state["server_error"] = None
            return {"ok": True, "suspended": was_running}

    def ensure_running(self, *, wait_timeout: float = 180.0) -> dict[str, Any]:
        with self._start_lock:
            if self.supervisor.is_running():
                try:
                    self._wait_until_ready(timeout=wait_timeout)
                    self._state["suspended_for_ingestion"] = False
                    return {"ok": True, "already_running": True, "n_ctx": self._state.get("n_ctx")}
                except Exception as e:
                    self._state["server_phase"] = "error"
                    self._state["server_error"] = str(e)
                    raise
            try:
                active = self._resolve_active_model()
                if not active:
                    raise RuntimeError("No local GGUF model is available. Download or import a model first.")
                exe = self.supervisor.exe_path
                if not exe.exists():
                    raise FileNotFoundError(
                        f"llama-server executable not found at {exe}. Install the llama.cpp server binary into bin/llama."
                    )
                cfg, meta = self._build_launch_config(active)
                self._state.update({
                    "selected_gpu": meta["plan"].get("selected_gpu_name"),
                    "plan": meta["plan"],
                    "safe_vram_budget_gb": meta["plan"].get("safe_budget_gb"),
                    "n_ctx": meta["n_ctx"],
                    "llm_target": meta["llm_target"],
                    "server_phase": "loading",
                    "server_error": None,
                })
                started = self.supervisor.start(cfg)
                self._wait_until_ready(timeout=wait_timeout)
                self._state["suspended_for_ingestion"] = False
                return {"ok": True, "n_ctx": meta["n_ctx"], "pid": started.get("pid")}
            except Exception as e:
                message = str(e)
                if "Application Control policy" in message or "WinError 4551" in message:
                    message = (
                        "Windows Smart App Control blocked llama-server.exe. Turn off Smart App Control "
                        "(Windows Security > App & browser control > Smart App Control settings) or allow "
                        "the llama.cpp binaries in bin\\llama, then restart MyFileCabiNet. "
                        f"Details: {message}"
                    )
                self._state["server_phase"] = "error"
                self._state["server_error"] = message
                raise RuntimeError(message) from e

    async def start_download(self, **kwargs: Any) -> dict[str, Any]:
        return await self.downloader.start(**kwargs)

    async def start_setup(self) -> dict[str, Any]:
        from backend.setup_components import build_setup_items, ensure_ocr_runtime

        items = await asyncio.to_thread(build_setup_items)
        return await self.downloader.start_setup(items=items, pre_install=ensure_ocr_runtime)

    async def ensure_setup_started(self) -> dict[str, Any] | None:
        raw = os.environ.get("BRIEFCASE_DISABLE_AUTO_SETUP", "")
        if raw.strip().lower() in {"1", "true", "yes", "on"}:
            return None
        snap = self.downloader.snapshot()
        if snap.get("status") in {"downloading", "verifying"}:
            return snap
        # Always reconcile the setup snapshot (missing components are downloaded,
        # existing ones are marked ready) so the UI never starts from a stale state.
        return await self.start_setup()

    def status(self) -> dict[str, object]:
        return {
            **self._state,
            "active_model": self._active_model,
            "download": self.downloader.snapshot(),
            "server": self.supervisor.status(),
            "gpu_mutex": chat_priority_snapshot(),
        }


_MANAGER: InferenceManager | None = None


def get_inference_manager() -> InferenceManager:
    from backend.runtime import current_runtime

    runtime = current_runtime()
    if runtime is not None:
        return runtime.inference_manager
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = InferenceManager()
    return _MANAGER
