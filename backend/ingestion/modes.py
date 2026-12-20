from __future__ import annotations

import os
import threading

from backend.storage.sqlite_store import get_connection, get_setting, set_setting

VALID_INDEXING_MODES = ("fast", "balanced", "quality")
DEFAULT_INDEXING_MODE = "balanced"

_MODE_LOCK = threading.Lock()
_MODE_CACHE: str | None = None


def _normalize(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    return value if value in VALID_INDEXING_MODES else DEFAULT_INDEXING_MODE


def _env_mode() -> str | None:
    value = os.environ.get("BRIEFCASE_INDEXING_MODE", "").strip().lower()
    return value if value in VALID_INDEXING_MODES else None


def get_indexing_mode() -> str:
    global _MODE_CACHE
    env_value = _env_mode()
    if env_value is not None:
        return env_value
    with _MODE_LOCK:
        if _MODE_CACHE is not None:
            return _MODE_CACHE
    mode = DEFAULT_INDEXING_MODE
    try:
        conn = get_connection()
        try:
            mode = _normalize(get_setting(conn, "indexing_mode", DEFAULT_INDEXING_MODE))
        finally:
            conn.close()
    except Exception:
        mode = DEFAULT_INDEXING_MODE
    with _MODE_LOCK:
        _MODE_CACHE = mode
    return mode


def set_indexing_mode(mode: str) -> str:
    global _MODE_CACHE
    normalized = _normalize(mode)
    conn = get_connection()
    try:
        set_setting(conn, "indexing_mode", normalized)
    finally:
        conn.close()
    with _MODE_LOCK:
        _MODE_CACHE = normalized
    return normalized


def reset_indexing_mode_cache() -> None:
    global _MODE_CACHE
    with _MODE_LOCK:
        _MODE_CACHE = None


def mode_worker_count() -> int:
    mode = get_indexing_mode()
    cpus = os.cpu_count() or 2
    if mode == "fast":
        return max(1, min(2, cpus))
    if mode == "quality":
        return max(1, min(3, cpus))
    return max(1, min(4, cpus))


def mode_hash_workers() -> int:
    mode = get_indexing_mode()
    cpus = os.cpu_count() or 2
    if mode == "fast":
        return max(1, min(2, cpus))
    return max(1, min(4, cpus))


def mode_embedding_backend() -> str:
    """Return the embedding backend for the active indexing mode.

    Balanced and quality use the local semantic embedder selected by hardware
    tier. Fast mode is the only explicit hash-embedding path.
    """
    if get_indexing_mode() == "fast":
        return "hash"
    try:
        from backend.hardware.probe import cached_model_selection, embedding_backend_for_tier

        selection = cached_model_selection() or {}
        configured = str(selection.get("embedding_backend") or "").strip().lower()
        if configured in {"hash", "llama"}:
            return configured
        return embedding_backend_for_tier(str(selection.get("tier") or ""))
    except Exception:
        return "hash"


def mode_allows_vlm() -> bool:
    return get_indexing_mode() != "fast"
