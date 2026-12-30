from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any

from backend.config import BIN_DIR

DEFAULT_RERANK_PORT = 8084
_MIN_DOC_CHARS = 256


def sigmoid(value: float) -> float:
    value = float(value)
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class LlamaRerankService:
    """Cross-encoder reranker served by `llama-server --rerank` with GPU offload."""

    backend = "llama_rerank"

    def __init__(
        self,
        model_path: Path,
        *,
        model_name: str = "",
        port: int | None = None,
        n_ctx: int = 2048,
        score_transform: str = "sigmoid",
        max_chars: int = 6000,
        timeout: float = 120.0,
    ):
        self.model_path = Path(model_path)
        self.model_name = model_name or self.model_path.stem
        self.port = int(port or os.environ.get("BRIEFCASE_RERANKER_PORT", str(DEFAULT_RERANK_PORT)))
        self.n_ctx = max(256, int(n_ctx or 2048))
        self.score_transform = str(score_transform or "sigmoid").strip().lower()
        self.max_chars = max(256, int(max_chars or 6000))
        self._doc_char_limit = self.max_chars
        self.timeout = float(timeout)
        self._lock = threading.RLock()
        self._supervisor: Any = None
        self._failed = False
        self._last_error: str | None = None

    @staticmethod
    def _resolve_exe() -> Path:
        from backend.platform_support import default_llama_server_path

        return default_llama_server_path(BIN_DIR)

    def _ensure_started(self) -> bool:
        with self._lock:
            if self._supervisor is not None and self._supervisor.is_running():
                return True
            if self._failed:
                return False
            from backend.inference.llama_server import LlamaServerSupervisor, ServerLaunchConfig

            supervisor = LlamaServerSupervisor(self._resolve_exe())
            if not supervisor.exe_path.exists():
                self._failed = True
                self._last_error = f"llama-server executable not found: {supervisor.exe_path}"
                return False
            if not self.model_path.exists():
                self._failed = True
                self._last_error = f"Reranker model not found: {self.model_path}"
                return False
            config = ServerLaunchConfig(
                model_path=self.model_path,
                host="127.0.0.1",
                port=self.port,
                n_ctx=self.n_ctx,
                n_gpu_layers=999,
                extra_args=["--rerank", "--pooling", "rank"],
            )
            try:
                supervisor.start(config)
                self._wait_ready(supervisor)
                self._supervisor = supervisor
                return True
            except Exception as e:
                self._last_error = f"{type(e).__name__}: {e}"[:300]
                self._failed = True
                try:
                    supervisor.stop()
                except Exception:
                    pass
                return False

    def _wait_ready(self, supervisor: Any, timeout: float = 60.0) -> None:
        import httpx

        deadline = time.monotonic() + max(1.0, timeout)
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if not supervisor.is_running():
                tail = " | ".join(supervisor.logs(6))
                raise RuntimeError(f"rerank server exited during startup. {tail}".strip()[:300])
            try:
                with httpx.Client(timeout=2.0) as client:
                    if client.get(url).status_code == 200:
                        return
            except Exception:
                pass
            time.sleep(0.3)
        raise RuntimeError("Timed out waiting for the local rerank server")

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"http://127.0.0.1:{self.port}/v1/rerank", json=payload)
            resp.raise_for_status()
            return resp.json()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        import httpx

        with self._lock:
            if not self._ensure_started():
                raise RuntimeError(self._last_error or "Local rerank server is unavailable")
            limit = self._doc_char_limit
            while True:
                documents = [str(text or "")[:limit] for text in texts]
                try:
                    data = self._post({"model": self.model_name, "query": str(query or ""), "documents": documents})
                except httpx.HTTPStatusError:
                    if limit <= _MIN_DOC_CHARS:
                        raise
                    limit = max(_MIN_DOC_CHARS, limit // 2)
                    continue
                self._doc_char_limit = limit
                break
            results = sorted(data.get("results") or [], key=lambda item: int(item.get("index", 0)))
            if len(results) != len(documents):
                raise RuntimeError("Rerank server returned an incomplete result set")
            scores: list[float] = []
            for item in results:
                value = float(item.get("relevance_score"))
                scores.append(sigmoid(value) if self.score_transform == "sigmoid" else value)
            return scores

    def shutdown(self) -> None:
        with self._lock:
            supervisor = self._supervisor
            self._supervisor = None
            if supervisor is not None:
                try:
                    supervisor.stop()
                except Exception:
                    pass


def load_llama_reranker(
    model_path: Path,
    *,
    model_name: str = "",
    score_transform: str = "sigmoid",
    n_ctx: int = 2048,
) -> LlamaRerankService:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reranker model not found: {path}")
    return LlamaRerankService(
        path,
        model_name=model_name,
        score_transform=score_transform,
        n_ctx=n_ctx,
    )
