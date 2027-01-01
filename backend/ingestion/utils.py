from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Callable


def normalize_windows_path(path: str | Path) -> str:
    p = Path(path)
    # Resolve when possible but don't fail on missing
    try:
        p = p.resolve()
    except Exception:
        p = p.absolute()
    s = str(p)
    if sys.platform == "win32" and not s.startswith("\\\\?\\") and len(s) >= 240:
        if s.startswith("\\\\"):
            return "\\\\?\\UNC\\" + s[2:]
        return "\\\\?\\" + s
    return s


def sha256_file(
    path: str | Path,
    chunk_size: int = 1024 * 1024,
    progress_cb: Callable[[int, int], None] | None = None,
) -> str:
    h = hashlib.sha256()
    try:
        total = int(Path(path).stat().st_size)
    except Exception:
        total = 0
    done = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
            done += len(chunk)
            if progress_cb is not None:
                try:
                    progress_cb(done, total)
                except Exception:
                    pass
    return h.hexdigest()


def wait_for_file_readable(path: str | Path, *, attempts: int = 6, base_delay: float = 0.5, max_delay: float = 4.0) -> None:
    """Raise last error if file cannot be opened for reading after retries (Windows lock guard)."""
    last_err: Exception | None = None
    delay = base_delay
    for i in range(attempts):
        try:
            with open(path, "rb"):
                return
        except PermissionError as e:
            last_err = e
        except OSError as e:
            last_err = e
        if i < attempts - 1:
            time.sleep(delay)
            delay = min(max_delay, delay * 2)
    if last_err:
        raise last_err


_CLOUD_PLACEHOLDER_FLAGS = 0x1000 | 0x40000 | 0x400000  # OFFLINE | RECALL_ON_OPEN | RECALL_ON_DATA_ACCESS


def is_cloud_only_placeholder(path: str | Path) -> bool:
    """Detect OneDrive/SharePoint placeholder files without hydrating them."""
    try:
        attrs = None
        if sys.platform == "win32":
            try:
                st = os.stat(path)
                attrs = getattr(st, "st_file_attributes", None)
            except Exception:
                attrs = None
            if attrs is None:
                import ctypes

                value = ctypes.windll.kernel32.GetFileAttributesW(str(path))
                if value == 0xFFFFFFFF:
                    return False
                attrs = int(value)
        else:
            return False
        return bool(int(attrs) & _CLOUD_PLACEHOLDER_FLAGS)
    except Exception:
        return False
