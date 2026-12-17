from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any


def is_windows(system: str | None = None) -> bool:
    target = (system or sys.platform).lower()
    return target.startswith("win")


def llama_server_binary_name(system: str | None = None) -> str:
    return "llama-server.exe" if is_windows(system) else "llama-server"


def default_llama_server_path(bin_dir: Path, system: str | None = None) -> Path:
    return Path(bin_dir) / llama_server_binary_name(system)


def subprocess_platform_kwargs(system: str | None = None) -> dict[str, Any]:
    if not is_windows(system):
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


def _linux_child_preexec() -> None:
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(1, signal.SIGKILL)
    except Exception:
        return


def process_spawn_kwargs(system: str | None = None) -> dict[str, Any]:
    target = (system or sys.platform).lower()
    if target.startswith("win"):
        return subprocess_platform_kwargs(target)
    kwargs: dict[str, Any] = {"start_new_session": True}
    if target.startswith("linux"):
        kwargs["preexec_fn"] = _linux_child_preexec
    return kwargs
