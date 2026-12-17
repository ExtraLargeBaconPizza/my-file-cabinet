from __future__ import annotations

import sys
from pathlib import Path

import backend.inference.llama_server as llama_server
from backend.inference.llama_server import LlamaServerSupervisor, ServerLaunchConfig


def test_windows_job_object_creates_kill_on_close_handle():
    if sys.platform != "win32":
        return
    job = llama_server.WindowsJobObject()
    assert job._enabled is True
    assert job._handle
    job.close()
    assert job._handle is None


def test_windows_job_object_is_noop_off_windows(monkeypatch):
    monkeypatch.setattr(llama_server.sys, "platform", "darwin")
    job = llama_server.WindowsJobObject()
    assert job._enabled is False
    assert job._handle is None
    job.close()


class FakeStdout:
    def readline(self):
        return ""

    def close(self):
        return None


class FakePopen:
    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs
        self.pid = 4242
        self.returncode = None
        self.stdout = FakeStdout()
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class FakeJob:
    instances: list["FakeJob"] = []

    def __init__(self):
        self.assigned = None
        self.closed = False
        FakeJob.instances.append(self)

    def assign(self, process):
        self.assigned = process

    def close(self):
        self.closed = True


def test_supervisor_spawn_assigns_job_and_cleans_up_on_stop(tmp_path: Path, monkeypatch):
    exe = tmp_path / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    exe.write_bytes(b"fake")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    captured = {}
    FakeJob.instances = []

    def fake_popen(cmd, **kwargs):
        proc = FakePopen(cmd, **kwargs)
        captured["proc"] = proc
        return proc

    monkeypatch.setattr(llama_server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(llama_server.time, "sleep", lambda seconds: None)
    if sys.platform == "win32":
        monkeypatch.setattr(llama_server, "WindowsJobObject", FakeJob)
    else:
        monkeypatch.setattr(llama_server.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(llama_server.os, "killpg", lambda pid, sig: None)

    supervisor = LlamaServerSupervisor(exe_path=exe)
    result = supervisor.start(ServerLaunchConfig(model_path=model, n_ctx=8192))
    proc = captured["proc"]
    assert result["pid"] == proc.pid
    assert result["command"][0] == str(exe)
    if sys.platform == "win32":
        assert "creationflags" in proc.kwargs
        assert "start_new_session" not in proc.kwargs
        assert FakeJob.instances[0].assigned is proc
        assert supervisor.job is FakeJob.instances[0]
    else:
        assert proc.kwargs.get("start_new_session") is True

    supervisor.stop()
    assert proc.terminated is True
    assert supervisor.process is None
    if sys.platform == "win32":
        assert FakeJob.instances[0].closed is True
        assert supervisor.job is None


def test_supervisor_terminates_process_if_job_assignment_fails(tmp_path: Path, monkeypatch):
    if sys.platform != "win32":
        return
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"fake")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    created = []

    class FailingJob:
        def __init__(self):
            raise OSError("job creation failed")

    def fake_popen(cmd, **kwargs):
        proc = FakePopen(cmd, **kwargs)
        created.append(proc)
        return proc

    monkeypatch.setattr(llama_server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(llama_server.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(llama_server, "WindowsJobObject", FailingJob)
    supervisor = LlamaServerSupervisor(exe_path=exe)
    try:
        supervisor.start(ServerLaunchConfig(model_path=model, n_ctx=8192))
        assert False, "expected job assignment failure"
    except RuntimeError:
        pass
    assert created and created[0].terminated is True
    assert supervisor.process is None
