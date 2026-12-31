from __future__ import annotations

import asyncio

from backend.hardware.watchdog import SpilloverWatchdog


class FakeSupervisor:
    def __init__(self):
        self.last_eval_tokens_per_second = 2.0
        self.stopped = False
        self.started = None
    def stop(self):
        self.stopped = True
    def start(self, cfg=None, **kwargs):
        # accept ServerLaunchConfig or kwargs
        if cfg is not None and not kwargs:
            kwargs = {"model_path": str(cfg.model_path), "n_ctx": cfg.n_ctx, "n_gpu_layers": cfg.n_gpu_layers}
        self.started = kwargs
        return {"ok": True, "n_ctx": kwargs.get("n_ctx")}


class FakeInferenceManager:
    def __init__(self):
        self.supervisor = FakeSupervisor()
        self._state = {
            "n_ctx": 32768,
            "plan": {
                "device": {"kind": "gpu"},
                "residency": {"policy": "low_memory"},
                "estimated_baseline_tps": 6.0,
            },
            "llm_target": {"resolved_path": "C:/models/model.gguf", "n_gpu_layers": 999, "target": "gpu"},
        }
    def status(self):
        return {"plan": self._state["plan"], "n_ctx": self._state["n_ctx"], "llm_target": self._state["llm_target"], "server": {"running": True}}


def test_watchdog_emits_spillover_alert_and_optimize(monkeypatch):
    wd = SpilloverWatchdog()
    fake = FakeInferenceManager()

    import backend.hardware.watchdog as wdmod
    monkeypatch.setattr(wdmod, "get_inference_manager", lambda: fake)
    monkeypatch.setattr(wdmod, "detect_gpus", lambda: [type("G", (), {"name":"GPU","vram_total_gb":8.0,"vram_used_gb":7.6,"vram_free_gb":0.4})()])
    class VM: percent = 93.0; available = 2 * 1024**3
    monkeypatch.setattr(wdmod.psutil, "virtual_memory", lambda: VM())

    sample = asyncio.run(wd.check_once())
    assert sample["vram_used_pct"] >= 90
    alerts = wd.alerts()
    assert any(a["code"] == "VRAM_SPILLOVER_RISK" for a in alerts)
    alert = [a for a in alerts if a["code"] == "VRAM_SPILLOVER_RISK"][0]
    assert alert["action"] == "optimize_memory"

    # optimize should restart with lower context
    # patch ingestion manager import used inside optimize_memory
    class FakeIngestion:
        def _broadcast(self, *args, **kwargs):
            return None
    import backend.ingestion.manager as ingmod
    monkeypatch.setattr(ingmod, "get_ingestion_manager", lambda: FakeIngestion())

    res = asyncio.run(wd.optimize_memory())
    assert res["ok"] is True
    assert fake.supervisor.stopped is True
    assert fake.supervisor.started["n_ctx"] == 16384
    assert wd.alerts() == []


def test_watchdog_uses_actual_inference_and_gpu_shapes(monkeypatch):
    class MinimalSupervisor:
        def stop(self):
            pass

        def start(self, cfg=None, **kwargs):
            return {"ok": True}

    class LowercaseManager:
        def __init__(self):
            self.supervisor = MinimalSupervisor()
            self._state = {
                "n_ctx": 16384,
                "plan": {
                    "device": {"kind": "unified"},
                    "residency": {"policy": "high_memory"},
                    "estimated_baseline_tps": 12.5,
                },
                "llm_target": {"resolved_path": "C:/models/model.gguf", "n_gpu_layers": 999, "target": "gpu"},
            }

        def status(self):
            return {
                "plan": self._state["plan"],
                "n_ctx": self._state["n_ctx"],
                "llm_target": self._state["llm_target"],
                "server": {"running": True},
            }

    import backend.hardware.watchdog as wdmod

    monkeypatch.setattr(wdmod, "get_inference_manager", lambda: LowercaseManager())
    monkeypatch.setattr(
        wdmod,
        "detect_gpus",
        lambda: [type("G", (), {"name": "GPU", "vram_total_gb": 8.0, "vram_free_gb": 1.0})()],
    )

    class VM:
        percent = 50.0
        available = 8 * 1024**3

    monkeypatch.setattr(wdmod.psutil, "virtual_memory", lambda: VM())
    sample = asyncio.run(SpilloverWatchdog().check_once())
    assert sample["device_kind"] == "unified"
    assert sample["residency_policy"] == "high_memory"
    assert sample["vram_used_pct"] == 87.5
    assert sample["eval_tokens_per_second"] is None
    assert sample["baseline_toks_per_second"] == 12.5
