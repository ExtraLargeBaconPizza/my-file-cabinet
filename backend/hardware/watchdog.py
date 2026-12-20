from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any

import psutil

from backend.config import WATCHDOG_POLL_SECONDS
from backend.hardware.probe import detect_gpus, probe_hardware
from backend.inference.manager import get_inference_manager


@dataclass
class RuntimeAlert:
    id: str
    level: str  # info|warning|critical
    code: str
    message: str
    action_label: str | None = None
    action: str | None = None
    created_at: float = 0.0
    active: bool = True
    meta: dict[str, Any] | None = None


class SpilloverWatchdog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._alerts: dict[str, RuntimeAlert] = {}
        self._history: list[dict[str, Any]] = []
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._baseline_toks = 6.0
        self._last_action_result: dict[str, Any] | None = None
        self._tier_baselines = {
            "tier1": 18.0, "low": 18.0, "low_end": 18.0, "tier_1_fast": 18.0,
            "tier2": 10.0, "medium": 10.0, "mid": 10.0, "tier_2_balanced": 10.0,
            "tier3": 6.0, "high": 6.0, "high_end": 6.0, "tier_3_quality": 6.0,
        }

    def _baseline_for_tier(self, tier: str) -> float:
        normalized = str(tier or "").strip().lower()
        return float(self._tier_baselines.get(normalized, self._baseline_toks))

    def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="spillover-watchdog")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except Exception:
                pass

    def alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(a) for a in self._alerts.values() if a.active]

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            last = self._history[-1] if self._history else None
            return {"last_sample": last, "baseline_toks_per_sec": self._baseline_toks, "last_action_result": self._last_action_result}

    def _set_alert(self, alert: RuntimeAlert) -> None:
        alert.created_at = alert.created_at or time.time()
        with self._lock:
            self._alerts[alert.id] = alert

    def _clear_alert(self, alert_id: str) -> None:
        with self._lock:
            if alert_id in self._alerts:
                self._alerts[alert_id].active = False

    def _push_history(self, sample: dict[str, Any]) -> None:
        with self._lock:
            self._history.append(sample)
            if len(self._history) > 120:
                self._history = self._history[-120:]

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.check_once()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=WATCHDOG_POLL_SECONDS)
            except asyncio.TimeoutError:
                pass

    def _detect_spillover(self, sample: dict[str, Any]) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        vram_pct = sample.get("vram_used_pct")
        toks = sample.get("eval_tokens_per_second")
        baseline = float(sample.get("baseline_toks_per_second") or self._baseline_toks or 1.0)
        ram_pct = float(sample.get("ram_used_pct") or 0.0)
        if isinstance(vram_pct, (int, float)) and vram_pct >= 92:
            reasons.append(f"GPU memory is very full ({vram_pct:.0f}% used)")
        if isinstance(toks, (int, float)) and toks > 0 and baseline > 0 and toks < (baseline * 0.45):
            reasons.append(f"Response speed dropped to {toks:.1f} tok/s (below 45% of normal)")
        if ram_pct >= 92 and isinstance(vram_pct, (int, float)) and vram_pct >= 85:
            reasons.append("System memory pressure is high while GPU memory is near full")
        return (len(reasons) > 0), reasons

    async def check_once(self) -> dict[str, Any]:
        gpus = detect_gpus()
        vm = psutil.virtual_memory()
        inf = get_inference_manager()
        status = inf.status()
        server = status.get("server") if isinstance(status.get("server"), dict) else {}
        tier = str(status.get("tier") or "")
        self._baseline_toks = self._baseline_for_tier(tier)
        toks = getattr(inf.supervisor, "last_eval_tokens_per_second", None)
        if toks is None and isinstance(server, dict):
            toks = server.get("eval_tokens_per_second") or server.get("tokens_per_second")
        if not isinstance(toks, (int, float)):
            toks = None
        n_ctx = status.get("n_ctx") if isinstance(status.get("n_ctx"), int) else None

        sample: dict[str, Any] = {
            "ts": time.time(),
            "ram_used_pct": vm.percent,
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "eval_tokens_per_second": toks,
            "baseline_toks_per_second": self._baseline_toks,
            "tier": tier,
            "n_ctx": n_ctx,
        }
        if gpus:
            g = gpus[0]
            total = float(getattr(g, "vram_total_gb", 0.0) or 0.0)
            free = float(getattr(g, "vram_free_gb", 0.0) or 0.0)
            used_raw = getattr(g, "vram_used_gb", None)
            used = float(used_raw) if isinstance(used_raw, (int, float)) else max(0.0, total - free)
            free = free if free >= 0 else max(0.0, total - used)
            sample.update({
                "gpu_name": getattr(g, "name", ""),
                "vram_total_gb": total,
                "vram_used_gb": used,
                "vram_free_gb": free,
                "vram_used_pct": round((used / total) * 100, 1) if total else None,
            })
        self._push_history(sample)

        spillover, reasons = self._detect_spillover(sample)
        if spillover:
            self._set_alert(RuntimeAlert(
                id="memory_pressure",
                level="warning",
                code="VRAM_SPILLOVER_RISK",
                message="This PC is running low on graphics memory for the assistant. Other apps may be slowing it down. " + " ".join(reasons),
                action_label="Optimize Memory",
                action="optimize_memory",
                meta={"sample": sample, "reasons": reasons},
            ))
        else:
            self._clear_alert("memory_pressure")
        return sample

    async def optimize_memory(self) -> dict[str, Any]:
        """Non-destructive self-healing: pause heavy work and reduce context size/restart model if running."""
        inf = get_inference_manager()
        # 1) Pause/evict ingestion GPU-heavy work signal via mutex + stop heavy ops cooperatively.
        # (Actual OCR/VLM eviction is cooperative; we emit pause signal and stop ingestion manager work.)
        try:
            from backend.ingestion.manager import get_ingestion_manager
            ing = get_ingestion_manager()
            # No hard cancel API; status reflects pause by mutex. We at least broadcast a warning.
            ing._broadcast("warning", {"message": "Optimizing memory: pausing heavy background indexing while chat recovers."})  # noqa: SLF001
        except Exception:
            pass

        # 2) If server running, restart with one-step lower n_ctx.
        st = inf.status()
        server = st.get("server") or {}
        running = bool(server.get("running"))
        result: dict[str, Any] = {"ok": True, "actions": [], "running": running}
        if running:
            current_ctx = int(st.get("n_ctx") or 8192)
            ladder = [8192, 16384, 32768, 65536]
            lower = 8192
            for v in ladder:
                if v < current_ctx:
                    lower = v
            if lower == current_ctx and current_ctx > 8192:
                lower = 8192
            target = st.get("llm_target") or {}
            model_path = target.get("resolved_path") or target.get("model_path")
            if model_path:
                from pathlib import Path
                from backend.inference.llama_server import ServerLaunchConfig
                inf.supervisor.stop()
                cfg = ServerLaunchConfig(model_path=Path(model_path), n_ctx=lower, n_gpu_layers=int(target.get("n_gpu_layers", 999)))
                res = inf.supervisor.start(cfg)
                inf._state["n_ctx"] = lower  # noqa: SLF001
                result["actions"].append({"action": "restarted_llama_server", "n_ctx": lower, "start": res})
            else:
                result["actions"].append({"action": "no_model_path", "note": "Model path unavailable; skipped restart."})
        else:
            result["actions"].append({"action": "no_restart_needed", "note": "Local model server is not running."})

        with self._lock:
            self._last_action_result = {**result, "ts": time.time()}
        # Clear alert proactively; next poll will reassert if needed.
        self._clear_alert("memory_pressure")
        return result


_WATCHDOG: SpilloverWatchdog | None = None


def get_spillover_watchdog() -> SpilloverWatchdog:
    global _WATCHDOG
    if _WATCHDOG is None:
        _WATCHDOG = SpilloverWatchdog()
    return _WATCHDOG

