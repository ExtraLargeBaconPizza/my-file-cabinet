from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any

import psutil

from backend.config import WATCHDOG_POLL_SECONDS
from backend.hardware.planner import SMALL_CONTEXT_TARGET
from backend.hardware.probe import detect_gpus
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
        self._planned_baseline_toks = 6.0
        self._observed_peak_toks: float | None = None
        self._speed_sample_count = 0
        self._run_signature: tuple[Any, ...] | None = None
        self._last_action_result: dict[str, Any] | None = None

    def _baseline_for_plan(self, plan: dict[str, Any] | None) -> float:
        if not isinstance(plan, dict):
            return float(self._baseline_toks or 6.0)
        try:
            value = float(plan.get("estimated_baseline_tps") or (plan.get("llm") or {}).get("estimated_tps") or 0.0)
        except Exception:
            value = 0.0
        return value if value > 0 else float(self._baseline_toks or 6.0)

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
            return {
                "last_sample": last,
                "baseline_toks_per_sec": self._baseline_toks,
                "planned_baseline_toks_per_sec": self._planned_baseline_toks,
                "observed_peak_toks_per_sec": self._observed_peak_toks,
                "last_action_result": self._last_action_result,
            }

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

    def _indexing_state(self) -> str:
        try:
            from backend.ingestion.manager import get_ingestion_manager

            manager = get_ingestion_manager()
            controller = getattr(manager, "controller", None)
            if controller is None:
                return ""
            return str((controller.status() or {}).get("status") or "")
        except Exception:
            return ""

    def _detect_spillover(self, sample: dict[str, Any]) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        indexing_active = bool(sample.get("indexing_active"))
        chat_during_indexing = sample.get("chat_during_indexing")
        if indexing_active and chat_during_indexing is False:
            # Low-memory indexing owns the GPU and chat is intentionally unavailable.
            return False, []

        vram_total = float(sample.get("vram_total_gb") or 0.0)
        vram_free = sample.get("vram_free_gb")
        vram_used = sample.get("vram_used_gb")
        vram_pct = sample.get("vram_used_pct")
        expected_gpu = sample.get("expected_gpu_used_gb")
        if vram_total > 0 and isinstance(vram_free, (int, float)):
            min_free = max(0.35, vram_total * 0.02)
            if vram_free < min_free:
                reasons.append(f"Free GPU memory is very low ({vram_free:.2f} GB)")
            elif expected_gpu is not None:
                if (
                    isinstance(vram_used, (int, float))
                    and isinstance(vram_pct, (int, float))
                    and vram_used > float(expected_gpu) + 0.75
                    and vram_pct >= 92
                ):
                    reasons.append(
                        f"GPU memory use ({vram_used:.1f} GB) is above the planned footprint ({float(expected_gpu):.1f} GB)"
                    )
            elif isinstance(vram_pct, (int, float)) and vram_pct >= 92:
                reasons.append(f"GPU memory is very full ({vram_pct:.0f}% used)")

        ram_available = sample.get("ram_available_gb")
        ram_total = float(sample.get("ram_total_gb") or 0.0)
        if isinstance(ram_available, (int, float)) and ram_total > 0:
            min_ram = max(0.75, ram_total * 0.03)
            if ram_available < min_ram:
                reasons.append(f"Available system memory is very low ({ram_available:.2f} GB)")

        toks = sample.get("eval_tokens_per_second")
        observed = sample.get("observed_peak_toks_per_second")
        count = int(sample.get("speed_sample_count") or 0)
        if (
            not indexing_active
            and sample.get("server_running")
            and isinstance(toks, (int, float))
            and toks > 0
            and isinstance(observed, (int, float))
            and observed > 0
            and count >= 2
        ):
            ratio = 0.40 if sample.get("llm_target") == "hybrid" else 0.45
            if toks < observed * ratio:
                reasons.append(
                    f"Response speed dropped to {toks:.1f} tok/s (below {int(ratio * 100)}% of observed {observed:.1f} tok/s)"
                )
        return (len(reasons) > 0), reasons

    async def check_once(self) -> dict[str, Any]:
        gpus = detect_gpus()
        vm = psutil.virtual_memory()
        inf = get_inference_manager()
        status = inf.status()
        server = status.get("server") if isinstance(status.get("server"), dict) else {}
        plan = status.get("plan") if isinstance(status.get("plan"), dict) else None
        plan_llm = (plan or {}).get("llm") if isinstance(plan, dict) else {}
        if not isinstance(plan_llm, dict):
            plan_llm = {}
        residency = (plan or {}).get("residency") if isinstance(plan, dict) else {}
        if not isinstance(residency, dict):
            residency = {}
        planned_ram = float(plan_llm.get("ram_memory_gb") or 0.0)
        planned_gpu = float(plan_llm.get("gpu_memory_gb") or 0.0)
        safe_budget = float((plan or {}).get("safe_budget_gb") or 0.0) if isinstance(plan, dict) else 0.0
        device_plan = (plan or {}).get("device") if isinstance(plan, dict) else {}
        if not isinstance(device_plan, dict):
            device_plan = {}
        indexing_state = self._indexing_state()
        indexing_active = indexing_state in {"indexing", "paused"}
        policy = str(residency.get("policy") or "") or None
        chat_during_indexing = residency.get("chat_during_indexing")
        aux_resident = bool(residency.get("aux_resident_on_gpu"))
        llm_target_info = status.get("llm_target") if isinstance(status.get("llm_target"), dict) else {}
        llm_target = str(llm_target_info.get("target") or plan_llm.get("target") or "") or None
        server_running = bool(server.get("running")) if isinstance(server, dict) else bool(getattr(inf.supervisor, "is_running", lambda: False)())

        planned_baseline = self._baseline_for_plan(plan)
        self._planned_baseline_toks = planned_baseline
        n_ctx = status.get("n_ctx") if isinstance(status.get("n_ctx"), int) else None
        run_signature = (
            llm_target_info.get("resolved_path") or plan_llm.get("id") or status.get("loaded_model"),
            n_ctx,
            policy,
            llm_target,
            server_running,
        )
        if self._run_signature != run_signature:
            self._run_signature = run_signature
            self._observed_peak_toks = None
            self._speed_sample_count = 0

        toks = getattr(inf.supervisor, "last_eval_tokens_per_second", None)
        if toks is None and isinstance(server, dict):
            toks = server.get("eval_tokens_per_second") or server.get("tokens_per_second")
        if not isinstance(toks, (int, float)) or toks <= 0:
            toks = None
        if toks is not None and not indexing_active:
            self._speed_sample_count += 1
            if self._observed_peak_toks is None or toks > self._observed_peak_toks:
                self._observed_peak_toks = float(toks)
        self._baseline_toks = float(self._observed_peak_toks or planned_baseline)

        sample: dict[str, Any] = {
            "ts": time.time(),
            "ram_used_pct": vm.percent,
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "eval_tokens_per_second": toks,
            "baseline_toks_per_second": self._baseline_toks,
            "planned_baseline_toks_per_second": planned_baseline,
            "observed_peak_toks_per_second": self._observed_peak_toks,
            "speed_sample_count": self._speed_sample_count,
            "device_kind": device_plan.get("kind"),
            "residency_policy": policy,
            "chat_during_indexing": chat_during_indexing,
            "aux_resident_on_gpu": aux_resident,
            "server_running": server_running,
            "indexing_active": indexing_active,
            "indexing_paused": indexing_state == "paused",
            "llm_target": llm_target,
            "n_ctx": n_ctx,
            "safe_budget_gb": safe_budget or None,
            "planned_gpu_memory_gb": planned_gpu or None,
            "planned_ram_memory_gb": planned_ram or None,
        }
        if vm.total > 0:
            os_reserve = max(4.0, (vm.total / (1024**3)) * 0.25)
            sample["expected_ram_used_gb"] = round(planned_ram + os_reserve, 2) if planned_ram > 0 else None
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
        device_memory = float(device_plan.get("memory_gb") or sample.get("vram_total_gb") or 0.0)
        sample["device_memory_gb"] = device_memory or None
        if planned_gpu > 0 and device_memory > 0 and safe_budget > 0:
            reserve = max(0.0, device_memory - safe_budget)
            aux_reserve = 1.5 if aux_resident else 0.0
            sample["expected_gpu_used_gb"] = round(planned_gpu + reserve + aux_reserve, 2)
        else:
            sample["expected_gpu_used_gb"] = None
        self._push_history(sample)

        spillover, reasons = self._detect_spillover(sample)
        if spillover:
            self._set_alert(RuntimeAlert(
                id="memory_pressure",
                level="warning",
                code="VRAM_SPILLOVER_RISK",
                message="This computer is under memory pressure for the assistant. " + " ".join(reasons),
                action_label="Free Up Memory",
                action="optimize_memory",
                meta={"sample": sample, "reasons": reasons},
            ))
        else:
            self._clear_alert("memory_pressure")
        return sample

    async def optimize_memory(self) -> dict[str, Any]:
        """Free memory according to the active planner/residency policy."""
        inf = get_inference_manager()
        result: dict[str, Any] = {
            "ok": True,
            "actions": [],
            "paused_indexing": False,
            "shutdown_aux_models": False,
            "restarted_llama_server": False,
            "stopped_llama_server": False,
        }

        # 1) Pause real background indexing instead of only broadcasting a warning.
        try:
            from backend.ingestion.manager import get_ingestion_manager

            ing = get_ingestion_manager()
            controller = getattr(ing, "controller", None)
            status_value = str((controller.status() or {}).get("status") or "") if controller is not None else ""
            if status_value in {"indexing", "paused"}:
                if callable(getattr(ing, "pause_indexing", None)):
                    snapshot = ing.pause_indexing()
                elif controller is not None and callable(getattr(controller, "pause", None)):
                    snapshot = controller.pause()
                else:
                    snapshot = {}
                result["paused_indexing"] = True
                result["actions"].append({"action": "paused_indexing", "status": snapshot})
            else:
                result["actions"].append({"action": "no_indexing_to_pause", "note": "Background indexing is not active."})
        except Exception as e:
            result["actions"].append({"action": "pause_indexing_failed", "error": str(e)})

        st = inf.status()
        plan = st.get("plan") if isinstance(st.get("plan"), dict) else {}
        residency = plan.get("residency") if isinstance(plan.get("residency"), dict) else {}

        # 2) On high-memory plans, drop GPU auxiliary models first.
        if residency.get("aux_resident_on_gpu"):
            stopped: list[str] = []
            try:
                from backend.ingestion.embeddings import shutdown_gpu_embedding_service

                shutdown_gpu_embedding_service()
                stopped.append("embedding")
            except Exception:
                pass
            try:
                from backend.rag.retriever import shutdown_default_reranker

                shutdown_default_reranker()
                stopped.append("reranker")
            except Exception:
                pass
            try:
                from backend.ingestion.vlm import shutdown_vlm_captioner

                shutdown_vlm_captioner()
                stopped.append("vlm")
            except Exception:
                pass
            result["shutdown_aux_models"] = bool(stopped)
            result["actions"].append({"action": "shutdown_aux_models", "models": stopped})

        # 3) Reduce context one planner step; at the floor, stop the server to free memory.
        server = st.get("server") or {}
        running = bool(server.get("running"))
        result["running"] = running
        if running:
            current_ctx = int(st.get("n_ctx") or SMALL_CONTEXT_TARGET)
            min_ctx = 4096 if str(plan.get("budget_basis") or "") == "cpu_ram" else SMALL_CONTEXT_TARGET
            ladder = [4096, 8192, 16384, 32768, 65536, 131072]
            lower_candidates = [value for value in ladder if min_ctx <= value < current_ctx]
            lower = max(lower_candidates) if lower_candidates else None
            if lower is not None:
                try:
                    if callable(getattr(inf, "restart_with_context", None)):
                        res = inf.restart_with_context(lower)
                    else:
                        raise RuntimeError("restart_with_context is unavailable")
                    result["restarted_llama_server"] = True
                    result["actions"].append({"action": "restarted_llama_server", "n_ctx": lower, "result": res})
                except Exception as e:
                    result["actions"].append({"action": "restart_failed", "n_ctx": lower, "error": str(e)})
            else:
                try:
                    res = inf.suspend_for_ingestion()
                    result["stopped_llama_server"] = True
                    result["actions"].append({"action": "stopped_llama_server", "n_ctx": current_ctx, "result": res})
                except Exception as e:
                    result["actions"].append({"action": "stop_failed", "error": str(e)})
        else:
            result["actions"].append({"action": "no_restart_needed", "note": "Local model server is not running."})

        with self._lock:
            self._last_action_result = {**result, "ts": time.time()}
        # Clear alert proactively; next poll reasserts only if real pressure remains.
        self._clear_alert("memory_pressure")
        return result


_WATCHDOG: SpilloverWatchdog | None = None


def get_spillover_watchdog() -> SpilloverWatchdog:
    from backend.runtime import current_runtime

    runtime = current_runtime()
    if runtime is not None:
        return runtime.watchdog
    global _WATCHDOG
    if _WATCHDOG is None:
        _WATCHDOG = SpilloverWatchdog()
    return _WATCHDOG

