from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from backend.config import LOG_DIR, LOG_LEVEL

_HANDLER_MARK = "_myfilecabinet_handler"
_LOCK = threading.Lock()
_CONFIGURED = False

_NOISY_LOGGERS = {
    "httpx": logging.WARNING,
    "httpcore": logging.WARNING,
    "watchdog": logging.WARNING,
    "lancedb": logging.WARNING,
    "urllib3": logging.WARNING,
    "PIL": logging.WARNING,
}

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s"
_MAX_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


def resolve_log_level(level: str | int | None = None) -> int:
    raw = level if level is not None else (os.environ.get("BRIEFCASE_LOG_LEVEL") or LOG_LEVEL)
    if isinstance(raw, int):
        return raw
    name = str(raw or "INFO").strip().upper()
    value = logging.getLevelName(name)
    return value if isinstance(value, int) else logging.INFO


def _remove_installed_handlers(root: logging.Logger) -> None:
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


def configure_logging(
    *,
    level: str | int | None = None,
    log_dir: Path | None = None,
    log_path: Path | None = None,
) -> Path:
    """Configure local file + stderr logging. Safe to call repeatedly."""
    global _CONFIGURED
    resolved_level = resolve_log_level(level)
    target_dir = Path(log_dir) if log_dir is not None else LOG_DIR
    target_path = Path(log_path) if log_path is not None else target_dir / "backend.log"
    formatter = logging.Formatter(_LOG_FORMAT)

    with _LOCK:
        root = logging.getLogger()
        _remove_installed_handlers(root)
        root.setLevel(resolved_level)

        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        setattr(stream_handler, _HANDLER_MARK, True)
        root.addHandler(stream_handler)

        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                target_path,
                maxBytes=_MAX_BYTES,
                backupCount=_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            setattr(file_handler, _HANDLER_MARK, True)
            root.addHandler(file_handler)
        except Exception as exc:
            # File logging is best-effort; keep stderr logging working.
            root.warning("File logging unavailable at %s: %s", target_path, exc)

        for name, logger_level in _NOISY_LOGGERS.items():
            logging.getLogger(name).setLevel(logger_level)

        _CONFIGURED = True
    return target_path


def reset_logging() -> None:
    """Remove installed handlers (used by tests and teardown)."""
    global _CONFIGURED
    with _LOCK:
        _remove_installed_handlers(logging.getLogger())
        _CONFIGURED = False


def is_configured() -> bool:
    return _CONFIGURED


def log_file_path() -> Path:
    return LOG_DIR / "backend.log"
