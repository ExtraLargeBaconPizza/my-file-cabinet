from __future__ import annotations

from pathlib import Path

from backend.ingestion.utils import normalize_windows_path
from backend.platform_support import (
    default_llama_server_path,
    is_windows,
    llama_server_binary_name,
    process_spawn_kwargs,
    subprocess_platform_kwargs,
)


def test_llama_server_binary_name_is_platform_specific():
    assert is_windows("win32") is True
    assert is_windows("darwin") is False
    assert is_windows("linux") is False
    assert llama_server_binary_name("win32") == "llama-server.exe"
    assert llama_server_binary_name("darwin") == "llama-server"
    assert llama_server_binary_name("linux") == "llama-server"


def test_default_llama_server_path_uses_pathlib():
    base = Path("bin") / "llama"
    win_path = default_llama_server_path(base, "win32")
    unix_path = default_llama_server_path(base, "linux")
    assert win_path == base / "llama-server.exe"
    assert win_path.name == "llama-server.exe"
    assert unix_path == base / "llama-server"
    assert unix_path.name == "llama-server"
    assert unix_path.suffix == ""


def test_platform_spawn_kwargs_isolate_os_specific_options():
    win_options = process_spawn_kwargs("win32")
    assert "creationflags" in win_options
    assert "start_new_session" not in win_options
    assert "creationflags" in subprocess_platform_kwargs("win32")

    darwin_options = process_spawn_kwargs("darwin")
    assert darwin_options == {"start_new_session": True}
    assert subprocess_platform_kwargs("darwin") == {}

    linux_options = process_spawn_kwargs("linux")
    assert linux_options["start_new_session"] is True
    assert callable(linux_options["preexec_fn"])


def test_pathlib_path_normalization_roundtrip(tmp_path: Path):
    nested = tmp_path / "clients" / "contract.pdf"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("contract", encoding="utf-8")
    normalized = normalize_windows_path(nested)
    assert Path(normalized).resolve() == nested.resolve()
