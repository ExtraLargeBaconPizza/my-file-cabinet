from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from backend.config import MODELS_DIR

EMBED_DIM = 1024


def _selected_backend() -> str:
    raw = os.environ.get("BRIEFCASE_EMBEDDING_BACKEND")
    if raw is not None and raw.strip():
        value = raw.strip().lower()
        if value in {"llama", "gpu", "auto", "local"}:
            return "llama"
        return "hash"
    from backend.ingestion.modes import mode_embedding_backend

    return mode_embedding_backend()


class GpuEmbeddingService:
    """Optional local embedding server using llama.cpp /v1/embeddings on the GPU."""

    def __init__(self, *, models_dir: Path | None = None, port: int | None = None) -> None:
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.port = int(port or os.environ.get("BRIEFCASE_EMBEDDING_PORT", "8083"))
        self.batch_size = max(1, int(os.environ.get("BRIEFCASE_EMBED_BATCH", "32")))
        self.dim = EMBED_DIM
        self._lock = threading.RLock()
        self._supervisor = None
        self._failed = False
        self._last_error: str | None = None
        self._files_cache: tuple[float, Path | None] | None = None
        self._placement: str | None = None

    def _preferred_embedding_filename(self) -> str | None:
        raw_override = os.environ.get("BRIEFCASE_EMBEDDING_BACKEND")
        explicit_llama = raw_override is not None and raw_override.strip().lower() in {"llama", "gpu", "auto", "local"}
        selection: dict[str, Any] = {}
        try:
            from backend.hardware.planner import cached_hardware_plan

            selection = cached_hardware_plan() or {}
        except Exception:
            selection = {}
        backend = selection.get("embedding_backend")
        if str(backend or "") == "hash" and not explicit_llama:
            return None
        embedding = selection.get("embedding") or {}
        filename = embedding.get("filename") if isinstance(embedding, dict) else None
        if filename:
            return str(filename)
        return "Qwen3-Embedding-0.6B-Q8_0.gguf"

    def _resolve_model(self) -> Path | None:
        now = time.monotonic()
        if self._files_cache is not None and now - self._files_cache[0] < 5.0:
            return self._files_cache[1]
        resolved: Path | None = None
        env_model = os.environ.get("BRIEFCASE_EMBEDDING_MODEL")
        if env_model:
            candidate = Path(env_model)
            if candidate.exists():
                resolved = candidate
        if resolved is None:
            preferred = self._preferred_embedding_filename()
            candidates: list[Path] = []
            if preferred:
                candidates.append(self.models_dir / preferred)
                if preferred == "Qwen3-Embedding-0.6B-Q8_0.gguf":
                    candidates.append(self.models_dir / "Qwen3-Embedding-0.6B-Q4_K_M.gguf")
            for candidate in candidates:
                if candidate.exists():
                    resolved = candidate
                    break
        self._files_cache = (now, resolved)
        return resolved

    def _fit_dimension(self, vector: list[Any]) -> list[float]:
        values = [float(x) for x in vector]
        if len(values) > self.dim:
            values = values[:self.dim]
        elif len(values) < self.dim:
            values = values + [0.0] * (self.dim - len(values))
        norm = sum(x * x for x in values) ** 0.5
        if norm > 0:
            values = [x / norm for x in values]
        return values

    def is_available(self) -> bool:
        return _selected_backend() == "llama" and self._resolve_model() is not None

    def version(self) -> str:
        if _selected_backend() != "llama":
            return "hash:v3"
        model = self._resolve_model()
        if model is None:
            return "hash:v3"
        try:
            stamp = f"{model.stat().st_size}:{int(model.stat().st_mtime)}"
        except Exception:
            stamp = "unknown"
        return f"llama:{model.name}:{stamp}"

    def _ensure_started(self, placement: str = "gpu") -> bool:
        model_path = self._resolve_model()
        if model_path is None:
            return False
        requested = str(placement or "gpu").lower()
        with self._lock:
            if self._supervisor is not None and self._supervisor.is_running() and self._placement == requested:
                return True
            if self._supervisor is not None and self._supervisor.is_running() and self._placement != requested:
                try:
                    self._supervisor.stop()
                except Exception:
                    pass
                self._supervisor = None
                self._placement = None
            if self._failed and self._placement is not None:
                self._failed = False
                self._last_error = None
            if self._failed:
                return False
            from backend.inference.llama_server import LlamaServerSupervisor, ServerLaunchConfig, llama_server_supports_flag

            supervisor = LlamaServerSupervisor()
            if not supervisor.exe_path.exists():
                self._failed = True
                self._last_error = f"llama-server executable not found: {supervisor.exe_path}"
                return False
            use_gpu = requested == "gpu"
            if use_gpu:
                try:
                    from backend.hardware.probe import probe_hardware

                    report = probe_hardware()
                    has_gpu = bool(report.selected_gpu is not None and report.selected_gpu.vram_total_gb > 0)
                except Exception:
                    has_gpu = False
                use_gpu = has_gpu
            cfg = ServerLaunchConfig(
                model_path=model_path,
                host="127.0.0.1",
                port=self.port,
                n_ctx=int(os.environ.get("BRIEFCASE_EMBED_CTX", "2048")),
                n_gpu_layers=999 if use_gpu else 0,
                fit_off=llama_server_supports_flag(supervisor.exe_path, "--fit"),
                extra_args=["--embedding", "--pooling", "last"],
            )
            try:
                supervisor.start(cfg)
                self._wait_ready()
                self._supervisor = supervisor
                self._placement = requested
                return True
            except Exception as e:
                self._last_error = str(e)
                self._failed = True
                self._placement = requested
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
        raise RuntimeError("Timed out waiting for local embedding server")

    def embed_texts(self, texts: list[str], *, placement: str | None = None, progress_cb=None) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > 1:
            try:
                from backend.inference.chat_priority import wait_for_chat_idle

                wait_for_chat_idle(float(os.environ.get("BRIEFCASE_CHAT_PRIORITY_WAIT_S", "30")))
            except Exception:
                pass
        requested_placement = placement
        if requested_placement is None:
            try:
                from backend.hardware.planner import cached_hardware_plan

                residency = (cached_hardware_plan() or {}).get("residency") or {}
                requested_placement = str(residency.get("embedding_ingest_placement") or "gpu")
            except Exception:
                requested_placement = "gpu"
        with self._lock:
            if not self._ensure_started(requested_placement):
                raise RuntimeError(self._last_error or "Local GPU embedding model is unavailable")
            import httpx

            vectors: list[list[float]] = []
            max_chars = max(256, int(os.environ.get("BRIEFCASE_EMBED_MAX_CHARS", "6000")))

            def embed_batch(client: Any, batch: list[str]) -> list[list[float]]:
                payload = {"model": "local-embedding", "input": batch}
                try:
                    resp = client.post(f"http://127.0.0.1:{self.port}/v1/embeddings", json=payload)
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 400 and len(batch) > 1:
                        mid = len(batch) // 2
                        return embed_batch(client, batch[:mid]) + embed_batch(client, batch[mid:])
                    if exc.response.status_code == 400 and len(batch[0]) > 512:
                        half = len(batch[0]) // 2
                        return embed_batch(client, [batch[0][:half]])
                    raise
                data = resp.json()
                items = sorted(data.get("data") or [], key=lambda item: int(item.get("index", 0)))
                out: list[list[float]] = []
                for item in items:
                    vector = item.get("embedding")
                    if not isinstance(vector, list) or not vector:
                        raise RuntimeError("Embedding server returned an invalid vector")
                    out.append(self._fit_dimension(vector))
                return out

            with httpx.Client(timeout=float(os.environ.get("BRIEFCASE_EMBED_TIMEOUT", "180"))) as client:
                for start in range(0, len(texts), self.batch_size):
                    batch = [str(t or "")[:max_chars] for t in texts[start:start + self.batch_size]]
                    vectors.extend(embed_batch(client, batch))
                    if progress_cb is not None:
                        try:
                            progress_cb(min(len(texts), start + len(batch)), len(texts))
                        except Exception:
                            pass
            if len(vectors) != len(texts):
                raise RuntimeError("Embedding server returned an incomplete batch")
            return vectors

    def shutdown(self) -> None:
        with self._lock:
            supervisor = self._supervisor
            self._supervisor = None
            self._placement = None
            if supervisor is not None:
                try:
                    supervisor.stop()
                except Exception:
                    pass


_GPU_EMBEDDER: GpuEmbeddingService | None = None
_EMBED_LOCK = threading.Lock()


def get_gpu_embedding_service() -> GpuEmbeddingService:
    global _GPU_EMBEDDER
    with _EMBED_LOCK:
        if _GPU_EMBEDDER is None:
            _GPU_EMBEDDER = GpuEmbeddingService()
        return _GPU_EMBEDDER


class PlacementEmbedder:
    def __init__(self, service: GpuEmbeddingService, placement: str) -> None:
        self.service = service
        self.placement = placement
        self.version = service.version

    def embed_texts(self, texts: list[str], *, progress_cb=None) -> list[list[float]]:
        return self.service.embed_texts(texts, placement=self.placement, progress_cb=progress_cb)


def _embedding_placement(role: str) -> str:
    try:
        from backend.hardware.planner import cached_hardware_plan

        residency = (cached_hardware_plan() or {}).get("residency") or {}
        key = "embedding_query_placement" if role == "query" else "embedding_ingest_placement"
        return str(residency.get(key) or ("gpu" if role != "query" else "cpu"))
    except Exception:
        return "gpu" if role != "query" else "cpu"


def resolve_embedder(embedder: Any = None, *, role: str = "ingest") -> Any:
    if embedder is not None:
        return embedder
    if _selected_backend() == "llama":
        service = get_gpu_embedding_service()
        if service.is_available():
            return PlacementEmbedder(service, _embedding_placement(role))
    from backend.ingestion.indexer import LocalEmbedder

    return LocalEmbedder()


def current_embedding_version() -> str:
    if _selected_backend() == "llama":
        service = get_gpu_embedding_service()
        if service.is_available():
            return service.version()
    return "hash:v3"


def embedding_version_for(embedder: Any = None) -> str:
    if embedder is None:
        return current_embedding_version()
    version = getattr(embedder, "version", None)
    if callable(version):
        try:
            return str(version())
        except Exception:
            pass
    return current_embedding_version()


def embedding_status() -> dict[str, Any]:
    selected = _selected_backend()
    service = get_gpu_embedding_service() if selected == "llama" else None
    available = bool(service and service.is_available()) if service is not None else False
    model = service._resolve_model() if service is not None and hasattr(service, "_resolve_model") else None
    tier: str | None = None
    policy: str | None = None
    expected_model: str | None = None
    try:
        from backend.hardware.planner import cached_hardware_plan

        selection = cached_hardware_plan() or {}
        policy = str(selection.get("embedding_backend") or "")
        if policy == "llama":
            expected_model = str((selection.get("embedding") or {}).get("filename") or "") or None
    except Exception:
        pass
    degraded = selected == "llama" and not available
    return {
        "selected_backend": selected,
        "available": available,
        "effective_backend": "llama" if available else "hash",
        "degraded": degraded,
        "warning": (
            "Semantic embeddings are selected but the local embedding model is unavailable; using the hash fallback."
            if degraded
            else None
        ),
        "version": current_embedding_version(),
        "model": str(model) if model else None,
        "model_name": model.name if model else None,
        "policy": policy or None,
        "expected_model": expected_model,
        "ingest_placement": _embedding_placement("ingest"),
        "query_placement": _embedding_placement("query"),
    }


def shutdown_gpu_embedding_service() -> None:
    global _GPU_EMBEDDER
    with _EMBED_LOCK:
        service = _GPU_EMBEDDER
        _GPU_EMBEDDER = None
    if service is not None:
        try:
            service.shutdown()
        except Exception:
            pass
