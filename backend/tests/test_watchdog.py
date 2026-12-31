from __future__ import annotations

import asyncio

from backend.hardware.watchdog import SpilloverWatchdog


class FakeSupervisor:
    def __init__(self, speed=None):
        self.last_eval_tokens_per_second = speed
        self.stopped = False
        self.started = None

    def is_running(self):
        return not self.stopped

    def stop(self):
        self.stopped = True

    def start(self, cfg=None, **kwargs):
        self.stopped = False
        if cfg is not None and not kwargs:
            kwargs = {"model_path": str(cfg.model_path), "n_ctx": cfg.n_ctx, "n_gpu_layers": cfg.n_gpu_layers}
        self.started = kwargs
        return {"ok": True, "n_ctx": kwargs.get("n_ctx")}


class FakeInferenceManager:
    def __init__(self, *, plan=None, n_ctx=32768, running=True, speed=None):
        self.supervisor = FakeSupervisor(speed=speed)
        self._running = running
        self._state = {
            "n_ctx": n_ctx,
            "plan": plan if plan is not None else {},
            "llm_target": {
                "resolved_path": "C:/models/model.gguf",
                "n_gpu_layers": 999,
                "target": "hybrid",
            },
        }
        self.restart_calls: list[int] = []
        self.suspended = False

    def status(self):
        return {
            "plan": self._state["plan"],
            "n_ctx": self._state["n_ctx"],
            "llm_target": self._state["llm_target"],
            "server": {"running": self._running and not self.supervisor.stopped},
        }

    def restart_with_context(self, n_ctx):
        self.restart_calls.append(n_ctx)
        self._state["n_ctx"] = n_ctx
        plan = dict(self._state.get("plan") or {})
        llm = dict(plan.get("llm") or {})
        llm["n_ctx"] = n_ctx
        plan["llm"] = llm
        self._state["plan"] = plan
        self.supervisor.stop()
        return {"ok": True, "n_ctx": n_ctx}

    def suspend_for_ingestion(self):
        self.suspended = True
        self._running = False
        self.supervisor.stop()
        return {"ok": True, "suspended": True}


def _plan(*, policy="low_memory", gpu_mem=13.4, ram_mem=11.2, safe=13.65, aux=False):
    return {
        "device": {"kind": "gpu", "memory_gb": 16.0},
        "safe_budget_gb": safe,
        "budget_basis": "vram",
        "estimated_baseline_tps": 37.6,
        "llm": {
            "id": "qwen4-35b-a3b",
            "target": "hybrid",
            "gpu_memory_gb": gpu_mem,
            "ram_memory_gb": ram_mem,
            "n_ctx": 16384,
        },
        "residency": {
            "policy": policy,
            "chat_during_indexing": aux,
            "aux_resident_on_gpu": aux,
        },
    }


def _gpu(*, total=16.0, free=1.0):
    used = max(0.0, total - free)
    return type("G", (), {"name": "GPU", "vram_total_gb": total, "vram_used_gb": used, "vram_free_gb": free})()


class _VM:
    def __init__(self, *, total_gb=32.0, available_gb=12.0, percent=60.0):
        self.total = int(total_gb * 1024**3)
        self.available = int(available_gb * 1024**3)
        self.percent = percent


def _run(wd, monkeypatch, manager, *, gpu=None, vm=None, indexing=""):
    import backend.hardware.watchdog as wdmod

    monkeypatch.setattr(wdmod, "get_inference_manager", lambda: manager)
    monkeypatch.setattr(wdmod, "detect_gpus", lambda: [gpu or _gpu()])
    monkeypatch.setattr(wdmod.psutil, "virtual_memory", lambda: vm or _VM())
    monkeypatch.setattr(wd, "_indexing_state", lambda: indexing)
    return asyncio.run(wd.check_once())


def test_hybrid_plan_at_normal_high_gpu_usage_does_not_alert(monkeypatch):
    wd = SpilloverWatchdog()
    manager = FakeInferenceManager(plan=_plan())
    sample = _run(wd, monkeypatch, manager, gpu=_gpu(total=16.0, free=0.8), vm=_VM(total_gb=32.0, available_gb=12.0))
    assert sample["residency_policy"] == "low_memory"
    assert sample["expected_gpu_used_gb"] is not None
    assert wd.alerts() == []


def test_real_vram_exhaustion_and_ram_pressure_alert(monkeypatch):
    wd = SpilloverWatchdog()
    manager = FakeInferenceManager(plan=_plan())
    sample = _run(wd, monkeypatch, manager, gpu=_gpu(total=16.0, free=0.15), vm=_VM(total_gb=32.0, available_gb=0.5, percent=98.0))
    assert sample["vram_free_gb"] == 0.15
    alerts = wd.alerts()
    assert any(alert["code"] == "VRAM_SPILLOVER_RISK" for alert in alerts)
    alert = [a for a in alerts if a["code"] == "VRAM_SPILLOVER_RISK"][0]
    assert alert["action"] == "optimize_memory"
    assert any("GPU memory" in reason for reason in alert["meta"]["reasons"])
    assert any("system memory" in reason for reason in alert["meta"]["reasons"])


def test_low_memory_indexing_suppresses_memory_alerts(monkeypatch):
    wd = SpilloverWatchdog()
    manager = FakeInferenceManager(plan=_plan(policy="low_memory", aux=False))
    sample = _run(
        wd,
        monkeypatch,
        manager,
        gpu=_gpu(total=16.0, free=0.05),
        vm=_VM(total_gb=32.0, available_gb=0.2, percent=99.0),
        indexing="indexing",
    )
    assert sample["indexing_active"] is True
    assert sample["chat_during_indexing"] is False
    assert wd.alerts() == []


def test_speed_drop_uses_observed_baseline_not_optimistic_plan_estimate(monkeypatch):
    wd = SpilloverWatchdog()
    plan = _plan(policy="high_memory", gpu_mem=18.0, ram_mem=0.0, safe=29.65, aux=True)
    plan["device"]["memory_gb"] = 32.0
    plan["estimated_baseline_tps"] = 250.0
    manager = FakeInferenceManager(plan=plan, n_ctx=32768, speed=60.0)
    gpu = _gpu(total=32.0, free=5.0)

    first = _run(wd, monkeypatch, manager, gpu=gpu, vm=_VM(total_gb=32.0, available_gb=12.0))
    assert first["eval_tokens_per_second"] == 60.0
    assert wd.alerts() == []
    second = _run(wd, monkeypatch, manager, gpu=gpu, vm=_VM(total_gb=32.0, available_gb=12.0))
    assert second["speed_sample_count"] == 2
    assert wd.alerts() == []

    manager.supervisor.last_eval_tokens_per_second = 20.0
    third = _run(wd, monkeypatch, manager, gpu=gpu, vm=_VM(total_gb=32.0, available_gb=12.0))
    assert third["observed_peak_toks_per_second"] == 60.0
    alerts = wd.alerts()
    assert any("Response speed dropped" in reason for alert in alerts for reason in (alert.get("meta") or {}).get("reasons", []))


def test_speed_drop_is_suppressed_while_indexing(monkeypatch):
    wd = SpilloverWatchdog()
    plan = _plan(policy="high_memory", gpu_mem=18.0, ram_mem=0.0, safe=29.65, aux=True)
    plan["device"]["memory_gb"] = 32.0
    manager = FakeInferenceManager(plan=plan, n_ctx=32768, speed=60.0)
    gpu = _gpu(total=32.0, free=5.0)
    _run(wd, monkeypatch, manager, gpu=gpu, vm=_VM(total_gb=32.0, available_gb=12.0))
    _run(wd, monkeypatch, manager, gpu=gpu, vm=_VM(total_gb=32.0, available_gb=12.0))
    manager.supervisor.last_eval_tokens_per_second = 10.0
    _run(wd, monkeypatch, manager, gpu=gpu, vm=_VM(total_gb=32.0, available_gb=12.0), indexing="indexing")
    assert wd.alerts() == []


def test_optimize_memory_pauses_indexing_shuts_down_aux_and_reduces_context(monkeypatch):
    wd = SpilloverWatchdog()
    plan = _plan(policy="high_memory", gpu_mem=18.0, ram_mem=0.0, safe=29.65, aux=True)
    plan["device"]["memory_gb"] = 32.0
    manager = FakeInferenceManager(plan=plan, n_ctx=32768)
    calls: list[str] = []

    class FakeIngestion:
        def __init__(self):
            self.controller = type("C", (), {"status": self._status})()
        def _status(self):
            return {"status": "indexing"}
        def pause_indexing(self):
            calls.append("pause_indexing")
            return {"status": "paused"}

    import backend.hardware.watchdog as wdmod
    import backend.ingestion.manager as ingmod
    import backend.ingestion.embeddings as embmod
    import backend.ingestion.vlm as vlmod
    import backend.rag.retriever as retrmod

    monkeypatch.setattr(wdmod, "get_inference_manager", lambda: manager)
    monkeypatch.setattr(ingmod, "get_ingestion_manager", lambda: FakeIngestion())
    monkeypatch.setattr(embmod, "shutdown_gpu_embedding_service", lambda: calls.append("shutdown_embedding"))
    monkeypatch.setattr(vlmod, "shutdown_vlm_captioner", lambda: calls.append("shutdown_vlm"))
    monkeypatch.setattr(retrmod, "shutdown_default_reranker", lambda: calls.append("shutdown_reranker"))

    res = asyncio.run(wd.optimize_memory())
    assert res["ok"] is True
    assert res["paused_indexing"] is True
    assert res["shutdown_aux_models"] is True
    assert res["restarted_llama_server"] is True
    assert manager.restart_calls == [16384]
    assert "pause_indexing" in calls
    assert "shutdown_embedding" in calls
    assert "shutdown_reranker" in calls
    assert wd.alerts() == []


def test_optimize_memory_stops_server_at_context_floor(monkeypatch):
    wd = SpilloverWatchdog()
    manager = FakeInferenceManager(plan=_plan(), n_ctx=16384)
    import backend.hardware.watchdog as wdmod
    import backend.ingestion.manager as ingmod

    class FakeIngestion:
        def __init__(self):
            self.controller = type("C", (), {"status": lambda self: {"status": "idle"}})()

    monkeypatch.setattr(wdmod, "get_inference_manager", lambda: manager)
    monkeypatch.setattr(ingmod, "get_ingestion_manager", lambda: FakeIngestion())
    res = asyncio.run(wd.optimize_memory())
    assert res["restarted_llama_server"] is False
    assert res["stopped_llama_server"] is True
    assert manager.suspended is True
