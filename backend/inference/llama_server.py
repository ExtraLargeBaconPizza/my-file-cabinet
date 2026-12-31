from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import BIN_DIR
from backend.platform_support import default_llama_server_path, process_spawn_kwargs, subprocess_platform_kwargs

GB_BYTES = 1024 ** 3


@dataclass
class ServerLaunchConfig:
    model_path: Path
    host: str = "127.0.0.1"
    port: int = 8081
    n_ctx: int = 8192
    n_gpu_layers: int = 999
    flash_attention: bool = True
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    parallel: int = 1
    fit_off: bool = False
    no_mmap: bool = False
    load_mode: str | None = None
    n_cpu_moe: int | None = None
    moe_cache_mib: int | None = None
    extra_args: list[str] = field(default_factory=list)


class WindowsJobObject:
    def __init__(self) -> None:
        self._handle = None
        self._enabled = sys.platform == "win32"
        if not self._enabled:
            return
        import ctypes
        import ctypes.wintypes as wt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", wt.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wt.LARGE_INTEGER),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in [
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount"
            ]]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JobObjectExtendedLimitInformation = 9
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError("CreateJobObjectW failed")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        res = kernel32.SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not res:
            kernel32.CloseHandle(handle)
            raise OSError("SetInformationJobObject failed")
        self._handle = handle
        self._kernel32 = kernel32

    def assign(self, process: subprocess.Popen) -> None:
        if not self._enabled or self._handle is None:
            return
        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        access = PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION
        hproc = self._kernel32.OpenProcess(access, False, process.pid)
        if not hproc:
            ok = self._kernel32.AssignProcessToJobObject(self._handle, int(process._handle))  # type: ignore[attr-defined]
            if not ok:
                raise OSError("AssignProcessToJobObject failed")
            return
        try:
            ok = self._kernel32.AssignProcessToJobObject(self._handle, hproc)
            if not ok:
                raise OSError("AssignProcessToJobObject failed")
        finally:
            self._kernel32.CloseHandle(hproc)

    def close(self) -> None:
        if self._enabled and self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def build_llama_server_command(exe_path: Path, cfg: ServerLaunchConfig) -> list[str]:
    cmd = [
        str(exe_path),
        "-m", str(cfg.model_path),
        "--host", cfg.host,
        "--port", str(cfg.port),
        "-c", str(cfg.n_ctx),
        "-ngl", str(cfg.n_gpu_layers),
        "--parallel", str(cfg.parallel),
        "-ctk", cfg.cache_type_k,
        "-ctv", cfg.cache_type_v,
    ]
    if cfg.flash_attention:
        cmd.extend(["-fa", "on"])
    if cfg.fit_off:
        cmd.extend(["--fit", "off"])
    if cfg.no_mmap:
        cmd.append("--no-mmap")
    if cfg.load_mode:
        cmd.extend(["--load-mode", str(cfg.load_mode)])
    if cfg.n_cpu_moe is not None and cfg.n_cpu_moe >= 0:
        cmd.extend(["--n-cpu-moe", str(cfg.n_cpu_moe)])
    if cfg.moe_cache_mib is not None and cfg.moe_cache_mib > 0:
        cmd.extend(["--moe-cache-mib", str(cfg.moe_cache_mib)])
    cmd.extend(cfg.extra_args)
    return cmd


def estimate_kv_cache_gb(n_ctx: int, n_layer: int = 36, n_kv_head: int = 8, head_dim: int = 128, bytes_per_elem: float = 1.0) -> float:
    # Conservative fallback used only when no model architecture metadata is available.
    kv_bytes = 2 * n_layer * n_kv_head * head_dim * n_ctx * bytes_per_elem
    overhead = 0.25 * GB_BYTES
    return round((kv_bytes + overhead) / GB_BYTES, 2)


def estimate_model_weights_gb(file_size_bytes: int) -> float:
    return round(file_size_bytes / GB_BYTES, 2)


def choose_context_size(*, safe_vram_gb: float, model_file_size_bytes: int, compute_buffer_gb: float = 0.6, candidates: list[int] | None = None) -> dict[str, Any]:
    candidates = candidates or [8192, 16384, 32768, 65536]
    chosen = candidates[0]
    weights_gb = estimate_model_weights_gb(model_file_size_bytes)
    details = []
    for n_ctx in candidates:
        kv_gb = estimate_kv_cache_gb(n_ctx)
        total = round(weights_gb + kv_gb + compute_buffer_gb, 2)
        fits = total <= safe_vram_gb
        details.append({"n_ctx": n_ctx, "weights_gb": weights_gb, "kv_cache_gb": kv_gb, "compute_buffer_gb": compute_buffer_gb, "total_gb": total, "fits": fits})
        if fits:
            chosen = n_ctx
    return {"chosen_n_ctx": chosen, "safe_vram_gb": safe_vram_gb, "weights_gb": weights_gb, "candidates": details}


def llama_server_supports_flag(exe_path: Path, flag: str) -> bool:
    if not exe_path.exists():
        return False
    try:
        proc = subprocess.run([str(exe_path), "--help"], capture_output=True, text=True, timeout=10, **subprocess_platform_kwargs())
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return flag in text
    except Exception:
        return False


def parse_offload_status(log_text: str) -> dict[str, Any]:
    m = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", log_text, re.IGNORECASE)
    if not m:
        return {"verified": False, "offloaded": None, "total": None}
    offloaded = int(m.group(1))
    total = int(m.group(2))
    return {"verified": total > 0 and offloaded == total, "offloaded": offloaded, "total": total}


def parse_eval_tokens_per_second(line: str) -> float | None:
    """Read generation speed from a llama.cpp timing log line."""
    text = str(line or "")
    lowered = text.lower()
    if "eval time" not in lowered or "prompt eval time" in lowered:
        return None
    match = re.search(
        r"eval\s+time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens\s*\([^)]*?([0-9.]+)\s*tokens\s+per\s+second",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    try:
        tokens = int(match.group(1))
        speed = float(match.group(2))
    except Exception:
        return None
    return speed if tokens > 0 and speed > 0 else None


def terminate_process_tree(proc: subprocess.Popen, *, timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        proc.terminate()
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            with contextlib.suppress(Exception):
                proc.terminate()
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            proc.kill()
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=timeout)


class LlamaServerSupervisor:
    def __init__(self, exe_path: Path | None = None) -> None:
        self.exe_path = exe_path or default_llama_server_path(BIN_DIR)
        self.process: subprocess.Popen | None = None
        self.job: WindowsJobObject | None = None
        self._log_lines: list[str] = []
        self._log_lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None
        self._stop_reader = threading.Event()
        self.last_config: dict[str, Any] | None = None
        self.last_eval_tokens_per_second: float | None = None
        self.last_offload_status: dict[str, Any] = {"verified": False, "offloaded": None, "total": None}

    def _append_log(self, line: str) -> None:
        with self._log_lock:
            self._log_lines.append(line.rstrip())
            if len(self._log_lines) > 2000:
                self._log_lines = self._log_lines[-2000:]
            self.last_offload_status = parse_offload_status("\n".join(self._log_lines[-200:]))
            speed = parse_eval_tokens_per_second(line)
            if speed is not None:
                self.last_eval_tokens_per_second = speed

    def logs(self, tail: int = 200) -> list[str]:
        with self._log_lock:
            return list(self._log_lines[-tail:])

    def _reader(self) -> None:
        assert self.process is not None
        pipe = self.process.stdout
        if pipe is None:
            return
        for line in iter(pipe.readline, ""):
            if self._stop_reader.is_set():
                break
            if not line:
                break
            self._append_log(line)
        with contextlib.suppress(Exception):
            pipe.close()

    def start(self, cfg: ServerLaunchConfig) -> dict[str, Any]:
        if self.process and self.process.poll() is None:
            raise RuntimeError("llama-server is already running")
        if not self.exe_path.exists():
            raise FileNotFoundError(f"llama-server executable not found: {self.exe_path}")
        if not cfg.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {cfg.model_path}")

        cmd = build_llama_server_command(self.exe_path, cfg)
        self._log_lines = []
        self.last_eval_tokens_per_second = None
        self.last_offload_status = {"verified": False, "offloaded": None, "total": None}
        self._stop_reader.clear()
        self.last_config = {"command": cmd, "cwd": str(self.exe_path.parent), "n_ctx": cfg.n_ctx, "model_path": str(cfg.model_path)}

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
            **process_spawn_kwargs(),
        }
        self.process = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
        try:
            if sys.platform == "win32":
                self.job = WindowsJobObject()
                self.job.assign(self.process)
        except Exception as e:
            with contextlib.suppress(Exception):
                self.process.terminate()
                self.process.wait(timeout=5)
            self.process = None
            raise RuntimeError(f"Failed to assign llama-server to Windows Job Object: {e}") from e

        self._reader_thread = threading.Thread(target=self._reader, daemon=True)
        self._reader_thread.start()
        time.sleep(0.2)
        return {"pid": self.process.pid, "command": cmd}

    def stop(self, timeout: float = 5.0) -> None:
        proc = self.process
        self.process = None
        self._stop_reader.set()
        try:
            if proc and proc.poll() is None:
                terminate_process_tree(proc, timeout=timeout)
            if self._reader_thread and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=1)
        finally:
            if self.job:
                self.job.close()
                self.job = None

    def is_running(self) -> bool:
        return bool(self.process and self.process.poll() is None)

    def status(self) -> dict[str, Any]:
        pid = self.process.pid if self.process and self.process.poll() is None else None
        return {
            "running": self.is_running(),
            "pid": pid,
            "exe_path": str(self.exe_path),
            "last_config": self.last_config,
            "offload_status": self.last_offload_status,
            "eval_tokens_per_second": self.last_eval_tokens_per_second,
            "log_tail": self.logs(40),
        }
