from __future__ import annotations

import base64
import mimetypes
import os
import threading
import time
from pathlib import Path
from typing import Any

from backend.config import MODELS_DIR
from backend.hardware.probe import load_model_catalog


def _env_disabled() -> bool:
    value = os.environ.get("BRIEFCASE_DISABLE_VLM")
    if value is not None and value.strip() != "":
        return value.strip().lower() in {"1", "true", "yes", "on"}
    from backend.ingestion.modes import mode_allows_vlm

    return not mode_allows_vlm()


class LocalVlmCaptioner:
    """Optional local vision captioner backed by llama.cpp multimodal server."""

    def __init__(self, *, models_dir: Path | None = None, port: int | None = None) -> None:
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.port = int(port or os.environ.get("BRIEFCASE_VLM_PORT", "8082"))
        self._lock = threading.RLock()
        self._supervisor = None
        self._failed = False
        self._last_error: str | None = None
        self._files_cache: tuple[float, tuple[Path, Path, str] | None] | None = None

    def _resolve_files(self) -> tuple[Path, Path, str] | None:
        now = time.monotonic()
        if self._files_cache is not None and now - self._files_cache[0] < 5.0:
            return self._files_cache[1]
        resolved: tuple[Path, Path, str] | None = None
        env_model = os.environ.get("BRIEFCASE_VLM_MODEL")
        env_mmproj = os.environ.get("BRIEFCASE_VLM_MMPROJ")
        if env_model and env_mmproj:
            model_path = Path(env_model)
            mmproj_path = Path(env_mmproj)
            if model_path.exists() and mmproj_path.exists():
                resolved = (model_path, mmproj_path, model_path.stem)
        if resolved is None:
            try:
                catalog = load_model_catalog()
                entries = catalog.get("models", {}).get("vlm", []) or []
            except Exception:
                entries = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                filename = entry.get("filename")
                mmproj = entry.get("mmproj")
                if not filename or not mmproj:
                    continue
                model_path = self.models_dir / str(filename)
                mmproj_path = self.models_dir / str(mmproj)
                if model_path.exists() and mmproj_path.exists():
                    resolved = (model_path, mmproj_path, str(entry.get("name") or model_path.stem))
                    break
        self._files_cache = (now, resolved)
        return resolved

    def is_available(self) -> bool:
        if _env_disabled():
            return False
        return self._resolve_files() is not None

    def cache_version(self) -> str:
        files = self._resolve_files()
        if files is None:
            return "vlm:none"
        model_path, mmproj_path, name = files
        try:
            stamp = f"{model_path.stat().st_size}:{int(model_path.stat().st_mtime)}:{mmproj_path.stat().st_size}:{int(mmproj_path.stat().st_mtime)}"
        except Exception:
            stamp = "unknown"
        return f"vlm:{name}:{stamp}"

    def _ensure_started(self) -> bool:
        files = self._resolve_files()
        if files is None:
            return False
        with self._lock:
            if self._supervisor is not None and self._supervisor.is_running():
                return True
            if self._failed:
                return False
            from backend.inference.llama_server import LlamaServerSupervisor, ServerLaunchConfig, llama_server_supports_flag

            model_path, mmproj_path, _name = files
            try:
                from backend.hardware.planner import cached_hardware_plan

                vlm_policy = (cached_hardware_plan() or {}).get("vlm_policy") or {}
                concurrent = bool(vlm_policy.get("concurrent_with_main_llm"))
            except Exception:
                concurrent = False
            if not concurrent:
                try:
                    from backend.inference.manager import get_inference_manager

                    get_inference_manager().suspend_for_ingestion()
                except Exception:
                    pass
            try:
                from backend.hardware.probe import probe_hardware

                report = probe_hardware()
                has_gpu = bool(report.selected_gpu is not None and report.selected_gpu.vram_total_gb > 0)
            except Exception:
                has_gpu = False
            supervisor = LlamaServerSupervisor()
            if not supervisor.exe_path.exists():
                self._failed = True
                self._last_error = f"llama-server executable not found: {supervisor.exe_path}"
                return False
            cfg = ServerLaunchConfig(
                model_path=model_path,
                host="127.0.0.1",
                port=self.port,
                n_ctx=int(os.environ.get("BRIEFCASE_VLM_CTX", "4096")),
                n_gpu_layers=999 if has_gpu else 0,
                fit_off=llama_server_supports_flag(supervisor.exe_path, "--fit"),
                extra_args=["--mmproj", str(mmproj_path)],
            )
            try:
                supervisor.start(cfg)
                self._wait_ready()
                self._supervisor = supervisor
                return True
            except Exception as e:
                self._last_error = str(e)
                self._failed = True
                try:
                    supervisor.stop()
                except Exception:
                    pass
                return False

    def _wait_ready(self, timeout: float = 120.0) -> None:
        import httpx

        deadline = time.monotonic() + max(1.0, timeout)
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=2.0) as client:
                    resp = client.get(url)
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError("Timed out waiting for local VLM captioning server")

    def caption(self, path: str | Path, *, prompt: str | None = None) -> str:
        if _env_disabled() or not self.is_available():
            return ""
        if not self.port:
            return ""
        try:
            from backend.inference.chat_priority import wait_for_chat_idle

            wait_for_chat_idle(float(os.environ.get("BRIEFCASE_CHAT_PRIORITY_WAIT_S", "30")))
        except Exception:
            pass
        with self._lock:
            if self._failed:
                return ""
            if not self._ensure_started():
                return ""
            try:
                import httpx

                p = Path(path)
                raw = p.read_bytes()
                encoded = base64.b64encode(raw).decode("ascii")
                guessed = mimetypes.guess_type(p.name)[0] or ""
                mime = guessed if guessed.startswith("image/") else "image/jpeg"
                instruction = prompt or "Describe this image for search indexing. Extract any visible text, key entities, and important details concisely."
                payload = {
                    "model": "local-vlm",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": instruction},
                                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                            ],
                        }
                    ],
                    "temperature": 0.1,
                    "max_tokens": 256,
                    "stream": False,
                }
                with httpx.Client(timeout=float(os.environ.get("BRIEFCASE_VLM_TIMEOUT", "180"))) as client:
                    resp = client.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
                return str(content).strip()
            except Exception as e:
                self._last_error = str(e)
                self._failed = True
                try:
                    self.shutdown()
                except Exception:
                    pass
                raise RuntimeError(f"VLM captioning failed: {e}") from e

    def __call__(self, path: str | Path) -> str:
        return self.caption(path)

    def shutdown(self) -> None:
        with self._lock:
            supervisor = self._supervisor
            self._supervisor = None
            if supervisor is not None:
                try:
                    supervisor.stop()
                except Exception:
                    pass


_VLM_CAPTIONER: LocalVlmCaptioner | None = None
_VLM_LOCK = threading.Lock()


def get_default_vlm_captioner() -> LocalVlmCaptioner:
    global _VLM_CAPTIONER
    with _VLM_LOCK:
        if _VLM_CAPTIONER is None:
            _VLM_CAPTIONER = LocalVlmCaptioner()
        return _VLM_CAPTIONER


def vlm_version_for_captioner(captioner: Any) -> str:
    if captioner is None:
        return "vlm:none"
    try:
        if hasattr(captioner, "cache_version"):
            return str(captioner.cache_version())
        if hasattr(captioner, "is_available") and not captioner.is_available():
            return "vlm:none"
    except Exception:
        return "vlm:unknown"
    return f"vlm:{type(captioner).__name__}"


def shutdown_vlm_captioner() -> None:
    global _VLM_CAPTIONER
    with _VLM_LOCK:
        captioner = _VLM_CAPTIONER
        _VLM_CAPTIONER = None
    if captioner is not None:
        try:
            captioner.shutdown()
        except Exception:
            pass
