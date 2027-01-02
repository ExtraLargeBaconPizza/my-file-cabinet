#!/usr/bin/env python3
"""MyFileCabiNet benchmark runner for dev/eval cases.

Runs the cases in data/eval/<domain>/test_cases.json against the local RAG
service and records per-case results plus aggregate research metrics.

Primary metrics (see reports/*_summary.md for definitions):
  - Gold-Answer Accuracy (%)
  - Accuracy on answerable/non-negative cases (%)
  - Hallucination Rate (%)
  - Intent Routing Accuracy (%)
  - TTFT and Total Response Time (mean/median/P90/P95)
  - Source-document hit rate / citation precision
  - Abstention false-answer and over-abstention rates
  - Throughput estimate, route distribution, error rate
  - Peak/average system RAM and GPU VRAM during the run

The runner uses isolated copies of data/state.db, data/tabular.duckdb, and
data/lancedb_data by default so evaluation sessions do not pollute runtime
storage or share tables across domains. Pass --rebuild-stores to ingest only
the selected evaluation domains into a fresh temporary store.

Requirements:
  - Backend virtualenv Python: backend/.venv/Scripts/python.exe (Windows)
  - Local llama-server running at --llm-base-url (default 127.0.0.1:8081).
    Starting the desktop app/backend warms the model server automatically.

Example:
  backend\\.venv\\Scripts\\python.exe data\\eval\\run_benchmark.py
  backend\\.venv\\Scripts\\python.exe data\\eval\\run_benchmark.py multihop_reasoning accounting_finance --llm-judge
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVAL_ROOT_DEFAULT = PROJECT_ROOT / "data" / "eval"
DEFAULT_OUTPUT_DIR = EVAL_ROOT_DEFAULT / "reports"
DEFAULT_DOMAINS = [
    "explicit_abstention",
    "multihop_reasoning",
    "real_estate_trades",
    "healthcare",
    "clinic_info",
    "accounting_finance",
    "legal_compliance",
    "general_business",
]
INTENTS = {"META", "DIRECT_LOOKUP", "MULTIHOP_REASONING", "TABULAR_ANALYTICS"}

REFUSAL_PATTERNS = [
    r"\bi don'?t know\b",
    r"\bcannot answer\b",
    r"\bcan'?t answer\b",
    r"\bnot provided\b",
    r"\bnot enough information\b",
    r"\binsufficient (?:information|evidence|data)\b",
    r"\bunanswerable\b",
    r"\bno reliable information\b",
    r"\bcould not find\b",
    r"\bcouldn'?t find\b",
    r"\bnot mentioned\b",
    r"\bno such clause\b",
    r"\b(?:does|do|did) not (?:(?:directly|explicitly|specifically|expressly)\s+)*(?:contain|mention|state|specify|address|provide|include|describe|identify|indicate|confirm|refer to)\b",
    r"\bunable to (?:answer|determine|find)\b",
    r"\bno information\b",
    r"\bno evidence\b",
    r"\bnot (?:(?:directly|explicitly|specifically|expressly)\s+)*(?:addressed|discussed|stated|specified|mentioned|described)\b",
    r"\bcould not be found\b",
    r"\bcould not be determined\b",
    r"\bcould not (?:compute|calculate|determine)\b",
    r"\bnot found in the (?:provided )?evidence\b",
    r"\bno (?:passage|document|documents|evidence|source|sources|text|record|records|section|excerpt)\s+(?:states?|says?|mentions?|addresses?|identifies?|specifies?|indicates?|contains?|provides?|shows?|confirms?|describes?|references?)\b",
    r"\b(?:documents?|sources?|records?)\s+(?:do|does) not (?:(?:directly|explicitly|specifically|expressly)\s+)*(?:contain|mention|state|specify|address|provide|include|describe|identify|indicate|confirm|refer to)\b",
    r"\bnone (?:of the [a-z][a-z ]{0,40}\s?)?(?:address|addresses|mention|mentions|state|states|indicate|indicates|contain|contains|provide|provides|specify|specifies)\b",
]

GREEK_MAP = str.maketrans(
    {
        "α": "alpha",
        "β": "beta",
        "γ": "gamma",
        "δ": "delta",
        "ε": "epsilon",
        "ζ": "zeta",
        "η": "eta",
        "θ": "theta",
        "ι": "iota",
        "κ": "kappa",
        "λ": "lambda",
        "μ": "mu",
        "ν": "nu",
        "ξ": "xi",
        "ο": "omicron",
        "π": "pi",
        "ρ": "rho",
        "σ": "sigma",
        "τ": "tau",
        "υ": "upsilon",
        "φ": "phi",
        "χ": "chi",
        "ψ": "psi",
        "ω": "omega",
    }
)


def norm(text: Any) -> str:
    s = str(text or "")
    s = re.sub(r"\[\[cite:[^\]]+\]\]", " ", s)
    s = unicodedata.normalize("NFKC", s).lower().translate(GREEK_MAP)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    s = re.sub(r"[*_`#>]+", " ", s)
    s = re.sub(r"\bdue to\b", "attributable to", s)
    s = re.sub(r"\bprimarily\b", "mainly", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def numbers(text: str) -> list[float]:
    found: list[float] = []
    for m in re.finditer(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?", text):
        try:
            found.append(float(m.group(0).replace(",", "")))
        except Exception:
            pass
    return found


def piece_matches(candidate: Any, answer: str, *, exact: bool = False) -> bool:
    c = norm(candidate)
    if not c:
        return False
    a = norm(answer)
    if not a:
        return False
    # Short non-numeric labels/tokens (yes/no/maybe/M/F/labels) require word boundaries.
    if re.fullmatch(r"[a-z0-9.%-]+", c) and len(c) <= 4 and not re.search(r"\d", c):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", a))
    if exact and a == c:
        return True
    if c in a:
        return True
    if re.sub(r"[, $]", "", c) in re.sub(r"[, $]", "", a):
        return True
    c_alpha = re.sub(r"[^a-z0-9]+", " ", c).strip()
    a_alpha = re.sub(r"[^a-z0-9]+", " ", a).strip()
    if len(c_alpha) >= 4 and c_alpha in a_alpha:
        return True
    c_words = [
        w
        for w in re.findall(r"[a-z0-9]+", c)
        if w
        not in {
            "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "by", "as",
            "at", "from", "is", "are", "was", "were", "be", "been", "being", "that", "these",
            "those", "with", "within", "via", "our", "its", "their", "his", "her",
        }
    ]
    a_word_set = set(re.findall(r"[a-z0-9]+", a))
    if len(c_words) >= 3 and all(w in a_word_set for w in c_words):
        return True
    c_nums = numbers(c)
    a_nums = numbers(a)
    if c_nums and a_nums:
        all_found = True
        for cn in c_nums:
            tol = max(0.011, 0.005 * abs(cn))
            if ("%" in c or "percent" in c) and abs(cn - round(cn)) < 1e-9:
                tol = max(tol, 0.5)
            if not any(abs(cn - an) <= max(tol, 0.005 * max(abs(cn), abs(an))) for an in a_nums):
                all_found = False
                break
        if all_found:
            return True
    return False


SOFT_REFUSAL_PATTERNS = [
    r"\bnot available\b",
]
SUBSTANTIVE_ANSWER_MIN_CHARS = 180


def is_refusal(answer: str) -> bool:
    raw = str(answer or "")
    a = norm(raw)
    if any(re.search(pat, a) for pat in REFUSAL_PATTERNS):
        return True
    if len(a) >= SUBSTANTIVE_ANSWER_MIN_CHARS or re.search(r"\[\[cite:[^\]]+\]\]", raw):
        return False
    return any(re.search(pat, a) for pat in SOFT_REFUSAL_PATTERNS)


def grade_case(case: dict[str, Any], answer: str) -> tuple[bool, str]:
    scoring = str(case.get("scoring") or "contains").lower()
    expected = str(case.get("expected_answer") or "")
    acceptable = [str(x) for x in (case.get("acceptable_answers") or []) if str(x).strip()]
    if not acceptable:
        acceptable = [expected]
    if scoring == "abstain":
        if any(piece_matches(c, answer) for c in acceptable):
            return True, "matched acceptable/refusal answer"
        if is_refusal(answer):
            return True, "refusal phrase"
        return False, f"expected abstain ({expected!r})"
    parts = [p.strip() for p in re.split(r";", expected) if p.strip()]
    if len(parts) > 1:
        if all(piece_matches(part, answer) for part in parts):
            return True, "matched all list parts"
        if any(piece_matches(part, answer) for part in parts):
            return False, "matched only some list parts"
        return False, f"expected list {expected!r}"
    if any(piece_matches(c, answer, exact=(scoring == "exact")) for c in acceptable):
        return True, "matched acceptable answer"
    return False, f"expected {expected!r}"


def infer_expected_intent(case: dict[str, Any]) -> str:
    """Use explicit expected_intent when present, else documented fallback."""
    raw = str(case.get("expected_intent") or "").strip().upper()
    if raw in INTENTS:
        return raw
    domain = str(case.get("domain") or "")
    dataset = str(case.get("source_dataset") or "")
    if domain == "multihop_reasoning":
        return "MULTIHOP_REASONING"
    if domain == "real_estate_trades" and dataset in {"NYC DOB Permits", "Open Toronto Permits"}:
        return "TABULAR_ANALYTICS"
    if domain == "accounting_finance":
        md = case.get("metadata") or {}
        answer_type = str(md.get("answer_type") or "").lower()
        if (
            answer_type in {"arithmetic", "counting", "comparison"}
            or str(md.get("answer_from") or "").lower() == "table"
            or "program" in md
            or str(case.get("scoring") or "").lower() == "numeric"
        ):
            return "TABULAR_ANALYTICS"
        return "DIRECT_LOOKUP"
    return "DIRECT_LOOKUP"


def basename(path: Any) -> str:
    return str(path or "").replace("\\", "/").split("/")[-1].lower()


def pct(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return round(100.0 * float(numerator) / float(denominator), 2)


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        return round(vals[0], 3)
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(vals[lo], 3)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo), 3)


def latency_stats(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": mean(values),
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "p95": percentile(values, 0.95),
    }


class ResourceMonitor:
    def __init__(self, interval: float = 2.0) -> None:
        self.interval = max(0.5, float(interval))
        self.samples: list[dict[str, Any]] = []
        self.baseline: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_ok = False
        self._gpu_count = 0
        self._gpu_names: list[str] = []
        self._cpu_primed = False

    def _init_nvml(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._gpu_count = int(pynvml.nvmlDeviceGetCount())
            self._gpu_names = [
                str(pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(i)))
                for i in range(self._gpu_count)
            ]
            self._nvml_ok = True
        except Exception:
            self._nvml_ok = False
            self._gpu_count = 0

    def _sample(self) -> None:
        sample: dict[str, Any] = {"t": time.time()}
        try:
            import psutil  # type: ignore

            vm = psutil.virtual_memory()
            sample["ram_used_mb"] = round(vm.used / (1024 * 1024), 1)
            sample["ram_total_mb"] = round(vm.total / (1024 * 1024), 1)
            if not self._cpu_primed:
                psutil.cpu_percent(interval=None)
                self._cpu_primed = True
            else:
                sample["cpu_percent"] = round(float(psutil.cpu_percent(interval=None)), 1)
        except Exception:
            pass
        if self._nvml_ok:
            try:
                import pynvml  # type: ignore

                gpu_mem: list[dict[str, Any]] = []
                for i in range(self._gpu_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_mem.append(
                        {
                            "index": i,
                            "name": self._gpu_names[i] if i < len(self._gpu_names) else f"gpu{i}",
                            "used_mb": round(mem.used / (1024 * 1024), 1),
                            "total_mb": round(mem.total / (1024 * 1024), 1),
                        }
                    )
                sample["gpus"] = gpu_mem
            except Exception:
                pass
        self.samples.append(sample)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self) -> None:
        self._init_nvml()
        self._sample()
        # First sample is the baseline: all reported deltas are usage above
        # what the PC was already using before the benchmark started.
        self.baseline = dict(self.samples[0]) if self.samples else None
        self._thread = threading.Thread(target=self._run, daemon=True, name="eval-resource-monitor")
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval * 2))
        self._sample()
        baseline = self.baseline or (self.samples[0] if self.samples else {})
        ram = [float(s["ram_used_mb"]) for s in self.samples if "ram_used_mb" in s]
        ram_base = float(baseline["ram_used_mb"]) if baseline.get("ram_used_mb") is not None else 0.0
        ram_deltas = [max(0.0, v - ram_base) for v in ram]
        ram_total = next((s["ram_total_mb"] for s in self.samples if "ram_total_mb" in s), None)
        cpu = [float(s["cpu_percent"]) for s in self.samples if s.get("cpu_percent") is not None]
        cpu_nonzero = [v for v in cpu if v > 0.0] or cpu
        base_gpu: dict[int, float] = {}
        for g in baseline.get("gpus") or []:
            base_gpu[int(g["index"])] = float(g["used_mb"])
        gpu_used: dict[int, list[float]] = defaultdict(list)
        gpu_names: dict[int, str] = {}
        gpu_total: dict[int, float] = {}
        for s in self.samples:
            for g in s.get("gpus") or []:
                idx = int(g["index"])
                gpu_used[idx].append(float(g["used_mb"]))
                gpu_names[idx] = str(g["name"])
                gpu_total[idx] = float(g["total_mb"])
        try:
            if self._nvml_ok:
                import pynvml  # type: ignore

                pynvml.nvmlShutdown()
        except Exception:
            pass
        gpus: list[dict[str, Any]] = []
        for idx, vals in sorted(gpu_used.items()):
            base = base_gpu.get(idx, 0.0)
            deltas = [max(0.0, v - base) for v in vals]
            gpus.append(
                {
                    "index": idx,
                    "name": gpu_names.get(idx, f"gpu{idx}"),
                    "vram_total_mb": round(gpu_total.get(idx, 0.0), 1),
                    "vram_baseline_mb": round(base, 1),
                    "vram_used_peak_mb": round(max(vals), 1),
                    "vram_used_avg_mb": round(sum(vals) / len(vals), 1),
                    "vram_delta_peak_mb": round(max(deltas), 1),
                    "vram_delta_avg_mb": round(sum(deltas) / len(deltas), 1),
                }
            )
        baseline_gpus = [
            {"index": int(g["index"]), "name": str(g.get("name") or ""), "vram_used_mb": float(g["used_mb"])}
            for g in (baseline.get("gpus") or [])
        ]
        return {
            "samples": len(self.samples),
            "baseline": {
                "ram_used_mb": round(ram_base, 1),
                "cpu_percent": baseline.get("cpu_percent"),
                "gpus": baseline_gpus,
            },
            "ram_total_mb": ram_total,
            "ram_used_peak_mb": round(max(ram), 1) if ram else None,
            "ram_used_avg_mb": round(sum(ram) / len(ram), 1) if ram else None,
            "ram_delta_peak_mb": round(max(ram_deltas), 1) if ram_deltas else None,
            "ram_delta_avg_mb": round(sum(ram_deltas) / len(ram_deltas), 1) if ram_deltas else None,
            "cpu_percent_peak": round(max(cpu_nonzero), 1) if cpu_nonzero else None,
            "cpu_percent_avg": round(sum(cpu_nonzero) / len(cpu_nonzero), 1) if cpu_nonzero else None,
            "gpus": gpus,
        }


def collect_environment(args: argparse.Namespace) -> dict[str, Any]:
    env: dict[str, Any] = {
        "project_root": str(PROJECT_ROOT),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "llm_base_url": args.llm_base_url,
        "n_ctx": args.n_ctx,
        "n_ctx_source": getattr(args, "n_ctx_source", None),
    }
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            env["git_commit"] = out.stdout.strip()
    except Exception:
        pass
    try:
        from backend.ingestion.embeddings import current_embedding_version
        from backend.ingestion.modes import get_indexing_mode

        env["embedding_version"] = current_embedding_version()
        env["indexing_mode"] = get_indexing_mode()
    except Exception:
        pass
    try:
        import httpx

        resp = httpx.get("http://127.0.0.1:8000/api/system/models/status", timeout=2.0)
        if resp.status_code == 200:
            status = resp.json()
            env["model"] = status.get("loaded_model")
            env["server_phase"] = status.get("server_phase")
            env["selected_gpu"] = status.get("selected_gpu")
            env["safe_vram_budget_gb"] = status.get("safe_vram_budget_gb")
    except Exception:
        pass
    if not env.get("model"):
        try:
            import httpx

            resp = httpx.get(f"{args.llm_base_url.rstrip('/')}/v1/models", timeout=2.0)
            if resp.status_code == 200:
                models = resp.json().get("data") or resp.json().get("models") or []
                if models and isinstance(models[0], dict):
                    env["model"] = models[0].get("id") or models[0].get("model")
        except Exception:
            pass
    return env


async def llm_available(base_url: str) -> bool:
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3.0) as client:
            for path in ("/health", "/v1/models"):
                try:
                    resp = await client.get(f"{base_url.rstrip('/')}{path}")
                    if resp.status_code < 500:
                        return True
                except Exception:
                    continue
    except Exception:
        pass
    return False


async def _detect_server_n_ctx(base_url: str) -> tuple[int | None, str]:
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/props")
            if resp.status_code < 400:
                data = resp.json()
                candidates: list[Any] = []
                if isinstance(data, dict):
                    defaults = data.get("default_generation_settings")
                    if isinstance(defaults, dict):
                        candidates.append(defaults.get("n_ctx"))
                    candidates.extend([data.get("n_ctx"), data.get("context_size")])
                for value in candidates:
                    try:
                        n_ctx = int(value)
                    except (TypeError, ValueError):
                        continue
                    if n_ctx > 0:
                        return n_ctx, "server_props"
    except Exception:
        pass
    try:
        from backend.inference.manager import get_inference_manager

        status = await asyncio.to_thread(get_inference_manager().status)
        if isinstance(status, dict):
            value = status.get("n_ctx")
            try:
                n_ctx = int(value)
            except (TypeError, ValueError):
                n_ctx = 0
            if n_ctx > 0:
                return n_ctx, "inference_manager"
    except Exception:
        pass
    return None, ""


async def _resolve_n_ctx(args: argparse.Namespace) -> tuple[int, str]:
    requested = getattr(args, "n_ctx", None)
    requested_int: int | None = None
    try:
        if requested is not None and int(requested) > 0:
            requested_int = int(requested)
    except (TypeError, ValueError):
        requested_int = None
    detected, source = await _detect_server_n_ctx(args.llm_base_url)
    if detected is not None:
        if requested_int is not None and requested_int != detected:
            print(
                f"Warning: requested --n-ctx {requested_int} ignored; running llama-server uses n_ctx={detected} ({source}).",
                file=sys.stderr,
                flush=True,
            )
        return detected, source
    if requested_int is not None:
        print(
            f"Warning: could not detect running server n_ctx; using --n-ctx {requested_int}.",
            file=sys.stderr,
            flush=True,
        )
        return requested_int, "arg"
    fallback = 16384
    print(
        f"Warning: could not detect running server n_ctx; assuming {fallback}.",
        file=sys.stderr,
        flush=True,
    )
    return fallback, "fallback"


def copy_state_db(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not src.exists():
        return
    source = sqlite3.connect(str(src))
    target = sqlite3.connect(str(dst))
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def copy_runtime_stores(temp_dir: Path, *, sqlite_path: Path, duckdb_path: Path, lancedb_dir: Path) -> None:
    import shutil

    copy_state_db(PROJECT_ROOT / "data" / "state.db", sqlite_path)
    src_duck = PROJECT_ROOT / "data" / "tabular.duckdb"
    if src_duck.exists():
        shutil.copy2(src_duck, duckdb_path)
        wal = Path(str(src_duck) + ".wal")
        if wal.exists():
            shutil.copy2(wal, Path(str(duckdb_path) + ".wal"))
    src_lance = PROJECT_ROOT / "data" / "lancedb_data"
    if src_lance.exists():
        shutil.copytree(src_lance, lancedb_dir, dirs_exist_ok=True)


def _build_fresh_eval_stores(
    cases: list[dict[str, Any]],
    eval_root: Path,
    temp_dir: Path,
) -> tuple[Path, Path, Path]:
    """Create clean stores containing only the selected evaluation domains."""
    from backend.ingestion.embeddings import resolve_embedder
    from backend.ingestion.service import ingest_file
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.lancedb_store import init_lancedb
    from backend.storage.sqlite_store import get_connection, init_sqlite, _utc_now

    sqlite_path = temp_dir / "state.db"
    duckdb_path = temp_dir / "tabular.duckdb"
    lancedb_dir = temp_dir / "lancedb_data"
    init_sqlite(sqlite_path)
    init_duckdb(duckdb_path)
    init_lancedb(lancedb_dir)

    domains = sorted({str(c.get("domain") or "") for c in cases if c.get("domain")})
    ingest_jobs: list[tuple[Path, int, Path]] = []
    watched_roots: list[str] = []
    conn = get_connection(sqlite_path)
    try:
        for domain in domains:
            docs_dir = eval_root / domain / "docs"
            entries: list[tuple[Path, int, Path]] = []
            if docs_dir.is_dir():
                root = docs_dir.resolve()
                files = sorted(p for p in root.rglob("*") if p.is_file())
                entries = [(p, 0, root) for p in files]
            else:
                source_paths: set[Path] = set()
                for case in cases:
                    if str(case.get("domain") or "") != domain:
                        continue
                    for rel in case.get("source_docs") or []:
                        candidate = (eval_root / domain / str(rel)).resolve()
                        if candidate.is_file():
                            source_paths.add(candidate)
                for candidate in sorted(source_paths):
                    root = candidate.parent.resolve()
                    entries.append((candidate, 0, root))
            if not entries:
                continue
            root = entries[0][2]
            watched_roots.append(str(root))
            now = _utc_now()
            row = conn.execute("SELECT id FROM watched_folders WHERE path=?", (str(root),)).fetchone()
            if row:
                folder_id = int(row["id"])
            else:
                cur = conn.execute(
                    "INSERT INTO watched_folders(path, enabled, created_at, updated_at) VALUES (?,?,?,?)",
                    (str(root), 1, now, now),
                )
                folder_id = int(cur.lastrowid)
            ingest_jobs.extend((path, folder_id, root) for path, _, _ in entries)
        conn.commit()
    finally:
        conn.close()

    embedder = resolve_embedder()
    print(f"Rebuilding fresh evaluation stores with {len(ingest_jobs)} source files...", flush=True)
    for path, folder_id, _root in ingest_jobs:
        try:
            ingest_file(
                path,
                sqlite_path=sqlite_path,
                lancedb_dir=lancedb_dir,
                duckdb_path=duckdb_path,
                watched_roots=watched_roots,
                embedder=embedder,
                folder_id=folder_id,
                reason="rescan",
            )
        except Exception as exc:
            print(f"  skipped {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return sqlite_path, duckdb_path, lancedb_dir


_JUDGE_SYSTEM_PROMPT = "You grade answers objectively. Return JSON only."
_JUDGE_MAX_TOKENS = 120
_JUDGE_CONTEXT_MARGIN_TOKENS = 256
_JUDGE_CHARS_PER_TOKEN = 2.7


def _estimate_prompt_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / _JUDGE_CHARS_PER_TOKEN))


def _trim_for_context(text: str, max_chars: int) -> str:
    if not text or max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = "\n[...truncated for judge context...]"
    if max_chars <= len(marker):
        return text[:max_chars]
    return text[: max_chars - len(marker)].rstrip() + marker


def _render_judge_prompt(
    case: dict[str, Any],
    answer_text: str,
    source_excerpt: str,
    *,
    semantic_mode: bool,
) -> str:
    if semantic_mode:
        return (
            "You are grading a QA benchmark answer. The gold reference answer is one acceptable "
            "reference and may not mention every correct detail present in the source document. "
            "Judge whether the model answer correctly answers the question and is supported by the "
            "source document and/or gold reference. Do not penalize extra correct details from the source; "
            "penalize contradictions, unsupported claims, or missing key points requested by the question. "
            "For meeting/transcript summaries, additional accurate details from the source (including word-form "
            "numbers paraphrased as digits, e.g. 'twenty two' -> 22) are acceptable and must not be treated as "
            "unsupported merely because the concise gold reference omits them. "
            'Return JSON only: {"verdict": "CORRECT" or "INCORRECT", "rationale": "short reason"}.\n\n'
            f"Question:\n{case.get('question', '')}\n\n"
            f"Gold reference answer:\n{case.get('expected_answer', '')}\n\n"
            + (f"Source document excerpt:\n{source_excerpt}\n\n" if source_excerpt else "")
            + f"Model answer:\n{answer_text}"
        )
    return (
        "You are grading a QA benchmark answer. Decide whether the model answer is "
        "semantically correct and supported by the gold reference, even if wording differs. "
        'Return JSON only: {"verdict": "CORRECT" or "INCORRECT", "rationale": "short reason"}.\n\n'
        f"Question:\n{case.get('question', '')}\n\n"
        f"Gold reference answer:\n{case.get('expected_answer', '')}\n\n"
        f"Model answer:\n{answer_text}"
    )


def _fit_judge_prompt(
    case: dict[str, Any],
    answer: str,
    source_excerpt: str,
    *,
    semantic_mode: bool,
    n_ctx: int | None,
) -> str:
    answer_text = str(answer or "")[:4000]
    if not n_ctx or int(n_ctx) <= 0:
        return _render_judge_prompt(case, answer_text, source_excerpt, semantic_mode=semantic_mode)
    total_budget = max(
        512,
        int(n_ctx) - _JUDGE_MAX_TOKENS - _JUDGE_CONTEXT_MARGIN_TOKENS,
    )
    system_tokens = _estimate_prompt_tokens(_JUDGE_SYSTEM_PROMPT)

    def prompt_tokens(source: str, answer_value: str) -> int:
        prompt = _render_judge_prompt(case, answer_value, source, semantic_mode=semantic_mode)
        return system_tokens + _estimate_prompt_tokens(prompt)

    while answer_text and prompt_tokens("", answer_text) > total_budget:
        next_len = max(0, int(len(answer_text) * 0.75) - 1)
        if next_len >= len(answer_text):
            next_len = len(answer_text) - 1
        answer_text = _trim_for_context(answer_text, next_len)

    available_source_tokens = max(0, total_budget - prompt_tokens("", answer_text))
    if source_excerpt and available_source_tokens > 0:
        source_excerpt = _trim_for_context(
            source_excerpt,
            int(available_source_tokens * _JUDGE_CHARS_PER_TOKEN),
        )
    else:
        source_excerpt = ""

    while source_excerpt and prompt_tokens(source_excerpt, answer_text) > total_budget:
        next_chars = max(0, int(len(source_excerpt) * 0.8) - 1)
        next_source = _trim_for_context(source_excerpt, next_chars)
        if next_source == source_excerpt:
            next_source = ""
        source_excerpt = next_source
    return _render_judge_prompt(case, answer_text, source_excerpt, semantic_mode=semantic_mode)


def _is_context_overflow_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "exceeds the available context size" in text or "exceed_context_size" in text


async def judge_answer(
    llm,
    case: dict[str, Any],
    answer: str,
    *,
    eval_root: Path | None = None,
    semantic_mode: bool = False,
    max_source_chars: int = 60000,
    n_ctx: int | None = None,
) -> tuple[bool | None, str]:
    source_excerpt = ""
    if semantic_mode and eval_root is not None:
        parts: list[str] = []
        for rel in case.get("source_docs") or []:
            path = eval_root / str(case.get("domain") or "") / str(rel)
            try:
                if path.is_file():
                    parts.append(path.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
        if parts:
            source_excerpt = "\n\n".join(parts)[:max_source_chars]
    prompt = _fit_judge_prompt(
        case,
        answer,
        source_excerpt,
        semantic_mode=semantic_mode,
        n_ctx=n_ctx,
    )
    resp = None
    for attempt in range(2):
        try:
            resp = await llm.chat_completion(
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=_JUDGE_MAX_TOKENS,
                enable_thinking=False,
            )
            break
        except Exception as exc:
            if attempt == 0 and _is_context_overflow_error(exc):
                retry_source = _trim_for_context(source_excerpt, max(0, len(source_excerpt) // 2))
                prompt = _fit_judge_prompt(
                    case,
                    str(answer or "")[:2000],
                    retry_source,
                    semantic_mode=semantic_mode,
                    n_ctx=n_ctx,
                )
                continue
            return None, f"judge error: {type(exc).__name__}: {exc}"
    if resp is None:
        return None, "judge error: judge request did not complete"
    content = str(getattr(resp, "content", "") or "").strip()
    verdict = ""
    rationale = ""
    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            verdict = str(obj.get("verdict") or "").upper()
            rationale = str(obj.get("rationale") or "")
    except Exception:
        pass
    if not verdict:
        if re.search(r"\bINCORRECT\b", content, re.I):
            verdict = "INCORRECT"
        elif re.search(r"\bCORRECT\b", content, re.I):
            verdict = "CORRECT"
    if verdict == "CORRECT":
        return True, rationale or content[:200]
    if verdict == "INCORRECT":
        return False, rationale or content[:200]
    return None, f"unparsed judge response: {content[:200]}"


async def run_case(service, case: dict[str, Any], args: argparse.Namespace, llm, eval_root: Path, *, effort: str = "standard") -> dict[str, Any]:
    answer = ""
    thinking = ""
    citations: list[dict[str, Any]] = []
    route: dict[str, Any] = {}
    scope: dict[str, Any] = {}
    retrieval: dict[str, Any] = {}
    sql_queries: list[str] = []
    sql_attempts: list[dict[str, Any]] = []
    sql_diagnostics: list[dict[str, Any]] = []
    sql_result: dict[str, Any] = {}
    statuses: list[str] = []
    done: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    verification_events: list[dict[str, Any]] = []
    confidence: dict[str, Any] = {}
    error: str | None = None
    start = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    verification_at: float | None = None
    route_at: float | None = None
    done_at: float | None = None
    try:
        async for chunk in service.answer_stream(message=case["question"], session_id=None, filters=None, effort=effort):
            if not chunk.startswith("event: "):
                continue
            head, _, payload = chunk.partition("\ndata: ")
            event = head.split("event: ", 1)[1].strip()
            try:
                data = json.loads(payload.strip())
            except Exception:
                continue
            now = time.perf_counter()
            if event == "route":
                route = data
                route_at = now
            elif event == "scope":
                scope = dict(data)
            elif event == "retrieval":
                retrieval = dict(data)
            elif event == "sql":
                sql = str(data.get("sql") or "").strip()
                if sql:
                    sql_queries.append(sql)
            elif event == "sql_attempt":
                sql_attempts.append(dict(data))
            elif event == "sql_diagnostics":
                sql_diagnostics.append(dict(data))
            elif event == "sql_result":
                sql_result = dict(data)
            elif event == "status":
                statuses.append(str(data.get("message") or ""))
            elif event == "thinking":
                thinking += str(data.get("text") or "")
            elif event == "token":
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
                answer += str(data.get("text") or "")
            elif event == "citations":
                citations = list(data.get("citations") or [])
            elif event == "verification":
                verification = dict(data)
                verification_events.append(dict(data))
                verification_at = now
            elif event == "confidence":
                confidence = dict(data)
            elif event == "done":
                done = data
                done_at = now
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    total_response_time = (done_at if done_at is not None else end) - start
    ttft = (first_token_at - start) if first_token_at is not None else None
    route_latency = (route_at - start) if route_at is not None else None

    det_correct, reason = grade_case(case, answer)
    if error:
        det_correct = False
        reason = f"error: {error}"
    expected_intent = infer_expected_intent(case)
    actual_intent = str(route.get("intent") or "").upper()
    intent_correct = actual_intent == expected_intent
    refused = is_refusal(answer)
    scoring = str(case.get("scoring") or "contains").lower()
    semantic_mode = scoring in {"semantic", "judge", "llm"}
    negative_case = scoring == "abstain" or case.get("answerable") is False

    expected_sources = {basename(x) for x in (case.get("source_docs") or []) if str(x).strip()}
    cited_sources = {basename(c.get("file_path")) for c in citations if c.get("file_path")}
    retrieved_sources = {basename(p) for p in (retrieval.get("file_paths") or []) if str(p).strip()}
    retrieval_present = bool(retrieval)
    retrieval_source_hit = (
        bool(expected_sources & retrieved_sources) if (expected_sources and retrieval_present) else None
    )
    retrieval_source_recall = (
        len(expected_sources & retrieved_sources) / len(expected_sources)
        if (expected_sources and retrieval_present)
        else None
    )
    source_hit = bool(expected_sources & cited_sources)
    source_recall = (
        len(expected_sources & cited_sources) / len(expected_sources) if expected_sources else None
    )
    citation_precision = (
        len(expected_sources & cited_sources) / len(cited_sources) if cited_sources else None
    )
    source_hit_answered = bool(source_hit) if (expected_sources and not refused) else None
    source_recall_answered = source_recall if (expected_sources and not refused) else None
    citation_precision_answered_zero = (
        (len(expected_sources & cited_sources) / len(cited_sources)) if cited_sources else 0.0
    ) if (expected_sources and not refused) else None

    judge_correct: bool | None = None
    judge_rationale = ""
    expected_text = str(case.get("expected_answer") or "")
    should_judge = (
        bool(args.llm_judge)
        and not negative_case
        and not error
        and not det_correct
        and (semantic_mode or len(expected_text) >= args.judge_min_expected_chars)
    )
    if should_judge:
        judge_correct, judge_rationale = await judge_answer(
            llm,
            case,
            answer,
            eval_root=eval_root,
            semantic_mode=semantic_mode,
            n_ctx=getattr(args, "n_ctx", None),
        )
    if semantic_mode:
        gold_correct = bool(det_correct or judge_correct)
        if judge_correct is not None:
            reason = f"semantic judge {'correct' if judge_correct else 'incorrect'}: {judge_rationale[:200]}"
        elif not det_correct:
            suffix = "semantic judge not run" if not bool(getattr(args, "llm_judge", False)) else "semantic judge unavailable"
            reason = reason + f" ({suffix})"
    else:
        gold_correct = det_correct
    effective_correct = gold_correct or bool(judge_correct)
    hallucination = (not effective_correct) and not refused and not error
    effective_hallucination = hallucination

    verification_added_seconds = None
    if verification_at is not None and last_token_at is not None:
        verification_added_seconds = max(0.0, verification_at - last_token_at)

    tokens_est = max(1, math.ceil(len(answer) / 4)) if answer else 0
    return {
        "id": case.get("id"),
        "domain": case.get("domain"),
        "effort": effort,
        "source_dataset": case.get("source_dataset"),
        "question": case.get("question"),
        "expected_answer": case.get("expected_answer"),
        "acceptable_answers": case.get("acceptable_answers"),
        "scoring": case.get("scoring"),
        "answerable": case.get("answerable"),
        "answer": answer,
        "thinking": thinking[:4000],
        "route": route,
        "scope": scope,
        "sql_queries": sql_queries,
        "sql_attempts": sql_attempts,
        "sql_diagnostics": sql_diagnostics,
        "sql_result": sql_result,
        "retrieval": retrieval,
        "retrieval_present": retrieval_present,
        "retrieval_source_hit": retrieval_source_hit,
        "retrieval_source_recall": retrieval_source_recall,
        "expected_intent": expected_intent,
        "intent_correct": intent_correct,
        "statuses": statuses,
        "citations": citations,
        "verification": verification,
        "verification_events": verification_events,
        "confidence": confidence,
        "confidence_level": confidence.get("level"),
        "confidence_score": confidence.get("score"),
        "verifier_stage": verification.get("stage"),
        "verifier_escalated": bool(verification.get("escalated")),
        "verifier_deterministic_verdict": verification.get("verdict"),
        "verifier_llm_verdict": verification.get("llm_verdict"),
        "verification_added_seconds": (
            round(verification_added_seconds, 4) if verification_added_seconds is not None else None
        ),
        "done": done,
        "finish_reason": done.get("finish_reason") if isinstance(done, dict) else None,
        "empty_answer": bool(done.get("empty_answer")) if isinstance(done, dict) else False,
        "cleanup_seconds": done.get("cleanup_seconds") if isinstance(done, dict) else None,
        "error": error,
        "cancelled": bool(done.get("cancelled")),
        "refused": refused,
        "negative_case": negative_case,
        "det_correct": det_correct,
        "semantic_mode": semantic_mode,
        "semantic_unjudged": bool(semantic_mode and not det_correct and judge_correct is None),
        "gold_correct": gold_correct,
        "judge_correct": judge_correct,
        "judge_rationale": judge_rationale,
        "effective_correct": effective_correct,
        "hallucination": hallucination,
        "effective_hallucination": effective_hallucination,
        "reason": reason,
        "source_hit": source_hit,
        "source_recall": source_recall,
        "source_hit_answered": source_hit_answered,
        "source_recall_answered": source_recall_answered,
        "citation_precision": citation_precision,
        "citation_precision_answered_zero": citation_precision_answered_zero,
        "citation_count": len(citations),
        "ttft_seconds": round(ttft, 4) if ttft is not None else None,
        "route_latency_seconds": round(route_latency, 4) if route_latency is not None else None,
        "total_response_time_seconds": round(total_response_time, 4),
        "answer_chars": len(answer),
        "thinking_chars": len(thinking),
        "thinking_estimated_tokens": max(1, math.ceil(len(thinking) / 4)) if thinking else 0,
        "tokens_est": tokens_est,
        "tokens_per_second_est": round(tokens_est / max(0.001, total_response_time), 2) if tokens_est else None,
    }


def _group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"cases": 0}
    gold = sum(1 for r in records if r["gold_correct"])
    effective = sum(1 for r in records if r["effective_correct"])
    halluc = sum(1 for r in records if r["hallucination"])
    effective_halluc = sum(1 for r in records if r["effective_hallucination"])
    judged = [r for r in records if r.get("judge_correct") is not None]
    semantic_cases = [r for r in records if r.get("semantic_mode")]
    semantic_unjudged = [r for r in semantic_cases if r.get("semantic_unjudged")]
    intent_cases = [r for r in records if r.get("expected_intent")]
    intent_ok = sum(1 for r in intent_cases if r.get("intent_correct"))
    negative = [r for r in records if r.get("negative_case")]
    non_negative = [r for r in records if not r.get("negative_case")]
    negative_correct = sum(1 for r in negative if r["gold_correct"])
    negative_halluc = sum(1 for r in negative if r["hallucination"])
    non_negative_correct = sum(1 for r in non_negative if r["gold_correct"])
    over_abstain = sum(1 for r in non_negative if r.get("refused"))
    errors = sum(1 for r in records if r.get("error"))
    refused = sum(1 for r in records if r.get("refused"))

    source_cases = [r for r in records if r.get("source_recall") is not None]
    source_hits = sum(1 for r in source_cases if r.get("source_hit"))
    retrieval_cases = [r for r in records if r.get("retrieval_present")]
    retrieval_source_cases = [r for r in records if r.get("retrieval_source_recall") is not None]
    retrieval_source_hits = sum(1 for r in retrieval_source_cases if r.get("retrieval_source_hit"))
    answered_source_cases = [r for r in records if r.get("source_hit_answered") is not None]
    answered_source_hits = sum(1 for r in answered_source_cases if r.get("source_hit_answered"))
    citation_precisions = [float(r["citation_precision"]) for r in records if r.get("citation_precision") is not None]
    citation_precisions_answered_zero = [
        float(r["citation_precision_answered_zero"])
        for r in records
        if r.get("citation_precision_answered_zero") is not None
    ]
    citations_present = sum(1 for r in records if r.get("citation_count", 0) > 0)
    ttfts = [float(r["ttft_seconds"]) for r in records if r.get("ttft_seconds") is not None]
    totals = [float(r["total_response_time_seconds"]) for r in records if r.get("total_response_time_seconds") is not None]
    route_latencies = [float(r["route_latency_seconds"]) for r in records if r.get("route_latency_seconds") is not None]
    throughputs = [float(r["tokens_per_second_est"]) for r in records if r.get("tokens_per_second_est") is not None]
    verification_records = [r for r in records if r.get("verification")]
    verifier_checked = [
        r for r in verification_records if str((r.get("verification") or {}).get("stage") or "") != "skipped"
    ]
    verifier_triggered = [r for r in verifier_checked if r.get("verifier_escalated")]
    verifier_llm_cases = [r for r in verifier_checked if r.get("verifier_stage") == "llm"]
    verifier_added_latencies = [
        float(r["verification_added_seconds"])
        for r in verifier_checked
        if r.get("verification_added_seconds") is not None
    ]
    confidence_records = [r for r in records if r.get("confidence")]
    confidence_distribution: dict[str, int] = {}
    confidence_accuracy: dict[str, Any] = {}
    for level in ("high", "medium", "low"):
        subset = [r for r in confidence_records if str(r.get("confidence_level") or "") == level]
        confidence_distribution[level] = len(subset)
        confidence_accuracy[level] = {
            "cases": len(subset),
            "gold_answer_accuracy_pct": pct(sum(1 for r in subset if r.get("gold_correct")), len(subset)),
            "hallucination_rate_pct": pct(sum(1 for r in subset if r.get("hallucination")), len(subset)),
        }

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in intent_cases:
        actual = str((r.get("route") or {}).get("intent") or "UNKNOWN")
        confusion[str(r.get("expected_intent"))][actual] += 1
    route_distribution = Counter(str((r.get("route") or {}).get("intent") or "UNKNOWN") for r in records)
    source_intent: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in intent_cases:
        source = str((r.get("route") or {}).get("route_source") or "unknown")
        source_intent[source][1] += 1
        if r.get("intent_correct"):
            source_intent[source][0] += 1
    intent_accuracy_by_source = {
        source: {
            "cases": total,
            "accuracy_pct": pct(correct, total),
        }
        for source, (correct, total) in sorted(source_intent.items())
    }

    return {
        "cases": n,
        "gold_answer_accuracy_pct": pct(gold, n),
        "answer_accuracy_pct": pct(non_negative_correct, len(non_negative)),
        "answerable_cases": len(non_negative),
        "answerable_correct_cases": non_negative_correct,
        "effective_answer_accuracy_pct": pct(effective, n),
        "llm_judge_cases": len(judged),
        "llm_judge_accuracy_pct": pct(sum(1 for r in judged if r.get("judge_correct")), len(judged)),
        "semantic_cases": len(semantic_cases),
        "semantic_unjudged_cases": len(semantic_unjudged),
        "hallucination_rate_pct": pct(halluc, n),
        "effective_hallucination_rate_pct": pct(effective_halluc, n),
        "intent_routing_accuracy_pct": pct(intent_ok, len(intent_cases)),
        "intent_confusion_matrix": {
            expected: dict(actuals) for expected, actuals in sorted(confusion.items())
        },
        "intent_accuracy_by_route_source": intent_accuracy_by_source,
        "route_distribution": dict(sorted(route_distribution.items())),
        "negative_cases": len(negative),
        "negative_accuracy_pct": pct(negative_correct, len(negative)),
        "abstention_false_answer_rate_pct": pct(negative_halluc, len(negative)),
        "over_abstention_rate_pct": pct(over_abstain, len(non_negative)),
        "refusal_rate_pct": pct(refused, n),
        "retrieval_event_coverage_pct": pct(len(retrieval_cases), n),
        "retrieval_source_doc_hit_rate_pct": pct(retrieval_source_hits, len(retrieval_source_cases)),
        "retrieval_source_doc_recall_mean_pct": (
            round(
                100.0
                * sum(float(r["retrieval_source_recall"]) for r in retrieval_source_cases)
                / len(retrieval_source_cases),
                2,
            )
            if retrieval_source_cases
            else None
        ),
        "source_doc_hit_rate_pct": pct(source_hits, len(source_cases)),
        "source_doc_hit_rate_answered_pct": pct(answered_source_hits, len(answered_source_cases)),
        "source_doc_recall_mean_pct": (
            round(100.0 * sum(float(r["source_recall"]) for r in source_cases) / len(source_cases), 2)
            if source_cases
            else None
        ),
        "citation_precision_mean_pct": (
            round(100.0 * sum(citation_precisions) / len(citation_precisions), 2)
            if citation_precisions
            else None
        ),
        "citation_precision_answered_zero_mean_pct": (
            round(100.0 * sum(citation_precisions_answered_zero) / len(citation_precisions_answered_zero), 2)
            if citation_precisions_answered_zero
            else None
        ),
        "citation_presence_pct": pct(citations_present, n),
        "mean_citations_per_answer": round(sum(r.get("citation_count", 0) for r in records) / n, 2),
        "verifier_checked_cases": len(verifier_checked),
        "verifier_triggered_cases": len(verifier_triggered),
        "verifier_trigger_rate_pct": pct(len(verifier_triggered), len(verifier_checked)),
        "verifier_llm_cases": len(verifier_llm_cases),
        "verifier_added_latency_seconds": latency_stats(verifier_added_latencies),
        "confidence_distribution": confidence_distribution,
        "confidence_accuracy": confidence_accuracy,
        "ttft_seconds": latency_stats(ttfts),
        "route_latency_seconds": latency_stats(route_latencies),
        "total_response_time_seconds": latency_stats(totals),
        "tokens_per_second_est_mean": mean(throughputs),
        "error_count": errors,
        "error_rate_pct": pct(errors, n),
        "cancelled_count": sum(1 for r in records if r.get("cancelled")),
    }


def aggregate(records: list[dict[str, Any]], *, resources: dict[str, Any] | None = None) -> dict[str, Any]:
    overall = _group_summary(records)
    by_domain: dict[str, Any] = {}
    by_dataset: dict[str, Any] = {}
    for domain in sorted({str(r.get("domain")) for r in records}):
        by_domain[domain] = _group_summary([r for r in records if str(r.get("domain")) == domain])
    for dataset in sorted({str(r.get("source_dataset")) for r in records if r.get("source_dataset")}):
        by_dataset[dataset] = _group_summary([r for r in records if str(r.get("source_dataset")) == dataset])
    deep_block = None
    retried = [r for r in records if isinstance(r.get("deep_retry"), dict)]
    if retried:
        fixed = [r for r in retried if r["deep_retry"].get("effective_correct")]
        still = [r for r in retried if not r["deep_retry"].get("effective_correct")]
        deep_times = [float(r["deep_retry"].get("total_response_time_seconds") or 0.0) for r in retried]
        std_times = [float(r.get("total_response_time_seconds") or 0.0) for r in retried]
        fixed_by_domain: dict[str, int] = {}
        failed_by_domain: dict[str, int] = {}
        for r in retried:
            domain = str(r.get("domain"))
            failed_by_domain[domain] = failed_by_domain.get(domain, 0) + 1
            if r["deep_retry"].get("effective_correct"):
                fixed_by_domain[domain] = fixed_by_domain.get(domain, 0) + 1
        original_correct = sum(1 for r in records if r.get("effective_correct"))
        deep_block = {
            "failed_cases": len(retried),
            "fixed_by_deep_retry": len(fixed),
            "still_failing": len(still),
            "fix_rate_pct": pct(len(fixed), len(retried)),
            "gold_accuracy_after_deep_retry_pct": pct(original_correct + len(fixed), len(records)),
            "original_total_time_mean_seconds": round(sum(std_times) / len(std_times), 2),
            "deep_total_time_mean_seconds": round(sum(deep_times) / len(deep_times), 2),
            "failed_by_domain": failed_by_domain,
            "fixed_by_domain": fixed_by_domain,
            "fixed_case_ids": [r.get("id") for r in fixed],
            "still_failing_case_ids": [r.get("id") for r in still],
        }
    return {
        "overall": overall,
        "by_domain": by_domain,
        "by_source_dataset": by_dataset,
        "resources": resources or {},
        "deep_retry": deep_block,
    }


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        if isinstance(value, int) and not isinstance(value, bool):
            return f"{value}{suffix}"
        return f"{value:.{digits}f}{suffix}"
    return str(value)


def write_markdown_report(
    path: Path,
    *,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    overall = summary["overall"]
    lines: list[str] = []
    lines.append("# MyFileCabiNet Benchmark Report")
    lines.append("")
    lines.append(f"- Run: `{metadata.get('run_name')}`")
    lines.append(f"- Started (UTC): `{metadata.get('started_at')}`")
    lines.append(f"- Duration: `{metadata.get('duration_seconds')} s`")
    lines.append(f"- Model: `{metadata.get('environment', {}).get('model')}`")
    lines.append(f"- Embedding version: `{metadata.get('environment', {}).get('embedding_version')}`")
    lines.append(f"- Indexing mode: `{metadata.get('environment', {}).get('indexing_mode')}`")
    env = metadata.get("environment", {})
    n_ctx_line = f"- n_ctx: `{env.get('n_ctx')}`"
    if env.get("n_ctx_source"):
        n_ctx_line += f" ({env.get('n_ctx_source')})"
    lines.append(n_ctx_line)
    lines.append(f"- Verification mode: `{metadata.get('verification_mode')}`")
    lines.append(f"- Commit: `{metadata.get('environment', {}).get('git_commit')}`")
    lines.append("")
    lines.append("## Overall Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | ---: |")
    lines.append(f"| Cases | {overall.get('cases')} |")
    lines.append(f"| Gold-Answer Accuracy (%) | {_fmt(overall.get('gold_answer_accuracy_pct'))} |")
    lines.append(f"| Accuracy (answerable cases, %) | {_fmt(overall.get('answer_accuracy_pct'))} |")
    lines.append(f"| Effective Answer Accuracy incl. LLM judge (%) | {_fmt(overall.get('effective_answer_accuracy_pct'))} |")
    lines.append(f"| LLM Judged Cases / Accuracy (%) | {overall.get('llm_judge_cases')} / {_fmt(overall.get('llm_judge_accuracy_pct'))} |")
    lines.append(f"| Unjudged Semantic Cases | {overall.get('semantic_unjudged_cases', 0)} / {overall.get('semantic_cases', 0)} |")
    lines.append(f"| Hallucination Rate (%) | {_fmt(overall.get('hallucination_rate_pct'))} |")
    lines.append(f"| Intent Routing Accuracy (%) | {_fmt(overall.get('intent_routing_accuracy_pct'))} |")
    ttft = overall.get("ttft_seconds") or {}
    total = overall.get("total_response_time_seconds") or {}
    lines.append(f"| TTFT mean / median / P90 / P95 (s) | {_fmt(ttft.get('mean'), 3)} / {_fmt(ttft.get('median'), 3)} / {_fmt(ttft.get('p90'), 3)} / {_fmt(ttft.get('p95'), 3)} |")
    lines.append(f"| Total Response Time mean / median / P90 / P95 (s) | {_fmt(total.get('mean'), 3)} / {_fmt(total.get('median'), 3)} / {_fmt(total.get('p90'), 3)} / {_fmt(total.get('p95'), 3)} |")
    lines.append(f"| Retrieval Event Coverage (%) | {_fmt(overall.get('retrieval_event_coverage_pct'))} |")
    lines.append(f"| Retrieval Source-doc Hit Rate (%) | {_fmt(overall.get('retrieval_source_doc_hit_rate_pct'))} |")
    lines.append(f"| Retrieval Source-doc Recall Mean (%) | {_fmt(overall.get('retrieval_source_doc_recall_mean_pct'))} |")
    lines.append(f"| Source-doc Hit Rate (%) | {_fmt(overall.get('source_doc_hit_rate_pct'))} |")
    lines.append(f"| Source-doc Hit Rate (answered only, %) | {_fmt(overall.get('source_doc_hit_rate_answered_pct'))} |")
    lines.append(f"| Source-doc Recall Mean (%) | {_fmt(overall.get('source_doc_recall_mean_pct'))} |")
    lines.append(f"| Citation Precision Mean (%) | {_fmt(overall.get('citation_precision_mean_pct'))} |")
    lines.append(f"| Citation Precision incl. zero-citation answered (%) | {_fmt(overall.get('citation_precision_answered_zero_mean_pct'))} |")
    lines.append(
        f"| Verifier Checked / Triggered / Trigger Rate (%) | {overall.get('verifier_checked_cases')} / "
        f"{overall.get('verifier_triggered_cases')} / {_fmt(overall.get('verifier_trigger_rate_pct'))} |"
    )
    lines.append(f"| Verifier LLM Calls | {overall.get('verifier_llm_cases')} |")
    verifier_added = overall.get("verifier_added_latency_seconds") or {}
    lines.append(f"| Verifier Added Latency mean / P90 (s) | {_fmt(verifier_added.get('mean'), 3)} / {_fmt(verifier_added.get('p90'), 3)} |")
    conf_dist = overall.get("confidence_distribution") or {}
    conf_acc = overall.get("confidence_accuracy") or {}
    lines.append(
        f"| Confidence High / Medium / Low cases | {conf_dist.get('high', 0)} / {conf_dist.get('medium', 0)} / {conf_dist.get('low', 0)} |"
    )
    lines.append(
        "| Confidence Accuracy High / Medium / Low (%) | "
        f"{_fmt((conf_acc.get('high') or {}).get('gold_answer_accuracy_pct'))} / "
        f"{_fmt((conf_acc.get('medium') or {}).get('gold_answer_accuracy_pct'))} / "
        f"{_fmt((conf_acc.get('low') or {}).get('gold_answer_accuracy_pct'))} |"
    )
    lines.append(f"| Negative Accuracy (%) | {_fmt(overall.get('negative_accuracy_pct'))} |")
    lines.append(f"| Abstention False-Answer Rate (%) | {_fmt(overall.get('abstention_false_answer_rate_pct'))} |")
    lines.append(f"| Over-Abstention Rate (%) | {_fmt(overall.get('over_abstention_rate_pct'))} |")
    lines.append(f"| Throughput est. mean (tokens/s) | {_fmt(overall.get('tokens_per_second_est_mean'))} |")
    lines.append(f"| Error Rate (%) | {_fmt(overall.get('error_rate_pct'))} |")
    lines.append("")
    deep = summary.get("deep_retry")
    if deep:
        lines.append("## Deep Retry (effort=deep on initially failed cases)")
        lines.append("")
        lines.append(f"- Failed cases retried: {deep.get('failed_cases')}")
        lines.append(f"- Fixed by deep retry: {deep.get('fixed_by_deep_retry')} ({_fmt(deep.get('fix_rate_pct'))}%)")
        lines.append(f"- Still failing after deep retry: {deep.get('still_failing')}")
        lines.append(f"- Gold accuracy after deep retry: {_fmt(deep.get('gold_accuracy_after_deep_retry_pct'))}%")
        lines.append(
            f"- Retried cases total time mean: standard {_fmt(deep.get('original_total_time_mean_seconds'))} s vs deep "
            f"{_fmt(deep.get('deep_total_time_mean_seconds'))} s"
        )
        lines.append("")
        lines.append("| Case | Domain | Standard | Deep | Deep Time s | Deep Answer / Reason |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | :--- |")
        for r in records:
            d = r.get("deep_retry")
            if not isinstance(d, dict):
                continue
            outcome = "PASS" if d.get("effective_correct") else "FAIL"
            snippet = str(d.get("answer") or "") if d.get("effective_correct") else str(d.get("reason") or "")
            snippet = snippet.replace("|", "\\|").replace("\n", " ")[:140]
            lines.append(
                f"| `{r.get('id')}` | {r.get('domain')} | {'PASS' if r.get('effective_correct') else 'FAIL'} | "
                f"{outcome} | {_fmt(d.get('total_response_time_seconds'), 1)} | {snippet} |"
            )
        lines.append("")
    lines.append("## Per-Domain Metrics")
    lines.append("")
    lines.append("| Domain | Cases | Gold Acc % | Answer Acc % | Halluc % | Intent Acc % | Top-1 Source Hit % | TTFT mean s | Total mean s |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for domain, m in summary.get("by_domain", {}).items():
        lines.append(
            "| `{d}` | {n} | {g} | {a} | {h} | {i} | {s} | {t} | {r} |".format(
                d=domain,
                n=m.get("cases"),
                g=_fmt(m.get("gold_answer_accuracy_pct")),
                a=_fmt(m.get("answer_accuracy_pct")),
                h=_fmt(m.get("hallucination_rate_pct")),
                i=_fmt(m.get("intent_routing_accuracy_pct")),
                s=_fmt(m.get("source_doc_hit_rate_pct")),
                t=_fmt((m.get("ttft_seconds") or {}).get("mean"), 3),
                r=_fmt((m.get("total_response_time_seconds") or {}).get("mean"), 3),
            )
        )
    lines.append("")
    lines.append("## Intent Confusion Matrix")
    lines.append("")
    lines.append("| Expected \\ Actual | META | DIRECT_LOOKUP | MULTIHOP_REASONING | TABULAR_ANALYTICS |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    cm = overall.get("intent_confusion_matrix") or {}
    for expected in sorted(cm):
        row = cm[expected]
        lines.append(
            f"| {expected} | {row.get('META', 0)} | {row.get('DIRECT_LOOKUP', 0)} | "
            f"{row.get('MULTIHOP_REASONING', 0)} | {row.get('TABULAR_ANALYTICS', 0)} |"
        )
    lines.append("")
    lines.append("## Per-Source-Dataset Metrics")
    lines.append("")
    lines.append("| Dataset | Cases | Gold Acc % | Intent Acc % | Source Hit % | TTFT mean s |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for dataset, m in summary.get("by_source_dataset", {}).items():
        lines.append(
            f"| {dataset} | {m.get('cases')} | {_fmt(m.get('gold_answer_accuracy_pct'))} | "
            f"{_fmt(m.get('intent_routing_accuracy_pct'))} | {_fmt(m.get('source_doc_hit_rate_pct'))} | "
            f"{_fmt((m.get('ttft_seconds') or {}).get('mean'), 3)} |"
        )
    resources = summary.get("resources") or {}
    lines.append("")
    lines.append("## Resource Usage")
    lines.append("")
    baseline = resources.get("baseline") or {}
    lines.append(f"- Baseline before benchmark: RAM `{_fmt(baseline.get('ram_used_mb'))}` MB; CPU `{_fmt(baseline.get('cpu_percent'))}`%")
    for g in baseline.get("gpus") or []:
        lines.append(f"- Baseline GPU {g.get('index')} ({g.get('name')}): VRAM `{_fmt(g.get('vram_used_mb'))}` MB")
    lines.append(f"- Net RAM above baseline peak / avg: `{_fmt(resources.get('ram_delta_peak_mb'))}` / `{_fmt(resources.get('ram_delta_avg_mb'))}` MB (raw peak/avg `{_fmt(resources.get('ram_used_peak_mb'))}` / `{_fmt(resources.get('ram_used_avg_mb'))}` MB of `{_fmt(resources.get('ram_total_mb'))}` MB)")
    lines.append(f"- CPU usage peak / avg: `{_fmt(resources.get('cpu_percent_peak'))}`% / `{_fmt(resources.get('cpu_percent_avg'))}`%")
    for gpu in resources.get("gpus") or []:
        lines.append(
            f"- GPU {gpu.get('index')} ({gpu.get('name')}): net VRAM above baseline peak / avg `{_fmt(gpu.get('vram_delta_peak_mb'))}` / "
            f"`{_fmt(gpu.get('vram_delta_avg_mb'))}` MB (raw peak/avg `{_fmt(gpu.get('vram_used_peak_mb'))}` / "
            f"`{_fmt(gpu.get('vram_used_avg_mb'))}` MB of `{_fmt(gpu.get('vram_total_mb'))}` MB; baseline `{_fmt(gpu.get('vram_baseline_mb'))}` MB)"
        )
    lines.append("")
    lines.append("## Metric Definitions")
    lines.append("")
    lines.append("- **Gold-Answer Accuracy (%)**: cases graded correct by deterministic rubric (`acceptable_answers` / `expected_answer`, scoring modes `contains`, `exact`, `numeric`, `abstain`); `semantic` cases use the local LLM judge by default for benchmark runs (disable with `--no-llm-judge`).")
    lines.append("- **Accuracy (answerable cases, %)**: correct answers on non-negative/non-abstention cases only; complements Gold-Answer Accuracy, which includes unanswerable/refusal cases.")
    lines.append("- **Hallucination Rate (%)**: incorrect answers that do not abstain/refuse (after semantic judge when enabled); for negative/unanswerable cases this is the false-answer rate.")
    lines.append("- **Intent Routing Accuracy (%)**: route intent equals `expected_intent` (case field when present; otherwise documented domain/source/scoring fallback in `run_benchmark.py`).")
    lines.append("- **TTFT**: seconds from question submission to first emitted answer token. **Total Response Time**: seconds to final `done` event.")
    lines.append("- **Source-doc Hit Rate**: cases whose returned citations include at least one expected source document; **answered only** excludes refused/abstained answers. **Source-doc Recall Mean**: mean fraction of expected source documents cited across all cases with expected sources. **Citation Precision**: fraction of returned citations that are expected source documents, averaged over cases with citations; the **incl. zero-citation answered** variant counts answered cases with no citations as 0 so dropping citations cannot inflate precision.")
    lines.append("- **Effective Answer Accuracy**: deterministic accuracy plus LLM-judge overrides for judged long-form failures; judge runs by default and can be disabled with `--no-llm-judge`.")
    lines.append("- **Verifier Trigger Rate**: share of checked answers where the deterministic verifier returned `escalate`/`fail` and verification was triggered (LLM verifier runs only in `enforce` mode).")
    lines.append("- **Verifier Added Latency**: seconds from the last streamed token to the `verification` event (LLM verifier time on escalated answers).")
    lines.append("- **Confidence**: heuristic 0–100 score emitted by the `confidence` SSE event (combining rerank score vs threshold, verifier verdict, and supporting citations; SQL path uses row result); used to check whether high/medium/low buckets are calibrated.")
    lines.append("")
    lines.append("## Failed Cases")
    lines.append("")
    failures = [r for r in records if not r.get("effective_correct")]
    if not failures:
        lines.append("All cases passed.")
    else:
        lines.append("| Case | Domain | Expected | Answer | Intent | Reason |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in failures:
            answer = str(r.get("answer") or "").replace("|", "\\|").replace("\n", " ")[:180]
            expected = str(r.get("expected_answer") or "").replace("|", "\\|").replace("\n", " ")[:140]
            reason = str(r.get("reason") or "").replace("|", "\\|")[:140]
            lines.append(
                f"| `{r.get('id')}` | {r.get('domain')} | {expected} | {answer} | {r.get('route', {}).get('intent')} | {reason} |"
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def discover_cases(eval_root: Path, selected_domains: list[str]) -> list[dict[str, Any]]:
    manifest_path = eval_root / "manifest.json"
    ordered: list[str] = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ordered = list((manifest.get("domains") or {}).keys())
        except Exception:
            ordered = []
    for d in sorted(p.parent.name for p in eval_root.glob("*/test_cases.json")):
        if d not in ordered:
            ordered.append(d)
    if selected_domains:
        continue_domains = [d for d in selected_domains if d in ordered]
        unknown = [d for d in selected_domains if d not in ordered]
        if unknown:
            raise SystemExit(f"Unknown domain(s): {', '.join(unknown)}. Available: {', '.join(ordered)}")
        ordered = continue_domains
    cases: list[dict[str, Any]] = []
    for domain in ordered:
        path = eval_root / domain / "test_cases.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        for item in data:
            if isinstance(item, dict) and item.get("question"):
                item = dict(item)
                item.setdefault("domain", domain)
                cases.append(item)
    return cases


async def main_async(args: argparse.Namespace) -> int:
    from backend.rag.llm_client import LlamaCppClient
    from backend.rag.service import RAGService

    # Start monitoring before auto-starting llama-server so the baseline reflects
    # only what the PC was already using, not the benchmark model process.
    monitor = None if args.no_resource_monitor else ResourceMonitor()
    if monitor is not None:
        monitor.start()

    if not await llm_available(args.llm_base_url):
        print("Local model server not reachable; attempting to start it...", flush=True)
        try:
            from backend.inference.manager import get_inference_manager

            await asyncio.to_thread(get_inference_manager().ensure_running)
        except Exception as exc:
            print(f"Could not auto-start local model server: {type(exc).__name__}: {exc}", file=sys.stderr)
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline and not await llm_available(args.llm_base_url):
            await asyncio.sleep(1.0)
        if not await llm_available(args.llm_base_url):
            print(
                f"Local model server not reachable at {args.llm_base_url}. "
                "Start the app/backend (which warms llama-server) or start llama-server first.",
                file=sys.stderr,
            )
            return 2

    effective_n_ctx, n_ctx_source = await _resolve_n_ctx(args)
    args.n_ctx = effective_n_ctx
    args.n_ctx_source = n_ctx_source
    print(f"Using llama-server context size n_ctx={effective_n_ctx} ({n_ctx_source}).", flush=True)

    eval_root = args.eval_root.resolve()
    if not eval_root.exists():
        print(f"Evaluation root does not exist: {eval_root}", file=sys.stderr)
        return 2
    all_cases = discover_cases(eval_root, args.domains)
    if args.case_ids:
        requested_ids = [item.strip() for item in args.case_ids.split(",") if item.strip()]
        available_ids = {str(case.get("id")) for case in all_cases}
        unknown_ids = [case_id for case_id in requested_ids if case_id not in available_ids]
        if unknown_ids:
            print(f"Unknown case id(s): {', '.join(unknown_ids)}", file=sys.stderr)
            return 2
        wanted = set(requested_ids)
        all_cases = [case for case in all_cases if str(case.get("id")) in wanted]
    if args.limit is not None:
        all_cases = all_cases[: max(0, args.limit)]
    if not all_cases:
        print("No test cases found.", file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cases_path = output_dir / f"{run_name}_cases.jsonl"
    summary_json = output_dir / f"{run_name}_summary.json"
    summary_md = output_dir / f"{run_name}_summary.md"

    temp_dir: Path | None = None
    sqlite_path: Path | None = None
    duckdb_path: Path | None = None
    lancedb_dir: Path | None = None
    if args.isolate_state:
        temp_dir = Path(tempfile.mkdtemp(prefix="mfc-eval-"))
        sqlite_path = temp_dir / "state.db"
        duckdb_path = temp_dir / "tabular.duckdb"
        lancedb_dir = temp_dir / "lancedb_data"
        if args.rebuild_stores:
            sqlite_path, duckdb_path, lancedb_dir = _build_fresh_eval_stores(all_cases, eval_root, temp_dir)
        else:
            copy_runtime_stores(
                temp_dir,
                sqlite_path=sqlite_path,
                duckdb_path=duckdb_path,
                lancedb_dir=lancedb_dir,
            )
        if args.keep_state_copy:
            print(f"Isolated stores: {temp_dir}")

    llm = LlamaCppClient(base_url=args.llm_base_url, timeout=args.llm_timeout, enabled=True)
    service = RAGService(llm=llm, sqlite_path=sqlite_path, duckdb_path=duckdb_path, lancedb_dir=lancedb_dir)
    if getattr(args, "verification_mode", None):
        service.verifier.mode = str(args.verification_mode)
    service._n_ctx = lambda: args.n_ctx

    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started_mono = time.perf_counter()
    records: list[dict[str, Any]] = []
    metadata = {
        "run_name": run_name,
        "started_at": started_at,
        "domains": sorted({str(c.get("domain")) for c in all_cases}),
        "case_count": len(all_cases),
        "output_files": {
            "cases_jsonl": str(cases_path),
            "summary_json": str(summary_json),
            "summary_md": str(summary_md),
        },
        "environment": collect_environment(args),
        "llm_judge": bool(args.llm_judge),
        "verification_mode": service.verifier.mode,
        "isolated_state": bool(args.isolate_state),
        "rebuilt_stores": bool(args.isolate_state and args.rebuild_stores),
        "deep_retry_failed": bool(args.deep_retry_failed),
    }
    print(f"Running {len(all_cases)} cases from {eval_root} -> {cases_path}", flush=True)
    try:
        with cases_path.open("a", encoding="utf-8") as cases_fh:
            for idx, case in enumerate(all_cases, start=1):
                rec = await run_case(service, case, args, llm, eval_root)
                records.append(rec)
                cases_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cases_fh.flush()
                if not args.quiet:
                    mark = "PASS" if rec["effective_correct"] else "FAIL"
                    print(
                        f"[{idx:03d}/{len(all_cases)}] {mark} {rec['id']} "
                        f"{rec['total_response_time_seconds']:.1f}s "
                        f"intent={rec['route'].get('intent')} "
                        f"expected_intent={rec['expected_intent']} "
                        f"ttft={rec['ttft_seconds']}",
                        flush=True,
                    )
        if args.deep_retry_failed:
            failed = [r for r in records if not r.get("effective_correct")]
            print(f"Deep-retrying {len(failed)} failed cases with effort=deep...", flush=True)
            cases_by_id = {str(case.get("id")): case for case in all_cases}
            for idx, rec in enumerate(failed, start=1):
                case = cases_by_id.get(str(rec.get("id")))
                if case is None:
                    continue
                deep_rec = await run_case(service, case, args, llm, eval_root, effort="deep")
                rec["deep_retry"] = {
                    "effort": "deep",
                    "effective_correct": deep_rec["effective_correct"],
                    "gold_correct": deep_rec["gold_correct"],
                    "hallucination": deep_rec["effective_hallucination"],
                    "refused": deep_rec["refused"],
                    "answer": deep_rec["answer"],
                    "reason": deep_rec["reason"],
                    "route": deep_rec["route"],
                    "retrieval": deep_rec.get("retrieval"),
                    "confidence": deep_rec.get("confidence"),
                    "verification": deep_rec.get("verification"),
                    "statuses": deep_rec["statuses"],
                    "citations": deep_rec["citations"],
                    "ttft_seconds": deep_rec["ttft_seconds"],
                    "total_response_time_seconds": deep_rec["total_response_time_seconds"],
                    "thinking_chars": deep_rec["thinking_chars"],
                }
                print(
                    f"[deep {idx:03d}/{len(failed)}] {'PASS' if deep_rec['effective_correct'] else 'FAIL'} "
                    f"{rec.get('id')} {deep_rec['total_response_time_seconds']:.1f}s "
                    f"intent={deep_rec['route'].get('intent')} thinking={deep_rec['route'].get('thinking_level')}",
                    flush=True,
                )
            cases_path.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                encoding="utf-8",
            )
    finally:
        duration = round(time.perf_counter() - started_mono, 2)
        metadata["duration_seconds"] = duration
        resources = monitor.stop() if monitor is not None else {}
        summary = aggregate(records, resources=resources)
        metadata["cases_completed"] = len(records)
        metadata["partial"] = len(records) < len(all_cases)
        summary_path = summary_json
        summary_path.write_text(
            json.dumps({"metadata": metadata, **summary}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_markdown_report(summary_md, metadata=metadata, summary=summary, records=records)
        if temp_dir is not None and not args.keep_state_copy:
            try:
                import shutil

                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass
    overall = summary.get("overall", {})
    print(
        f"Completed {len(records)}/{len(all_cases)} cases | "
        f"Gold-Answer Accuracy {overall.get('gold_answer_accuracy_pct')}% | "
        f"Accuracy (answerable) {overall.get('answer_accuracy_pct')}% | "
        f"Effective Accuracy {overall.get('effective_answer_accuracy_pct')}% | "
        f"Hallucination Rate {overall.get('hallucination_rate_pct')}% | "
        f"Intent Routing Accuracy {overall.get('intent_routing_accuracy_pct')}%",
        flush=True,
    )
    print(f"Reports: {summary_md} | {summary_json} | {cases_path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MyFileCabiNet dev/eval benchmark cases.")
    parser.add_argument("domains", nargs="*", help="Optional domain names (default: all benchmark domains)")
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT_DEFAULT, help="Directory containing <domain>/test_cases.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for report artifacts")
    parser.add_argument("--run-name", default=None, help="Report stem; default UTC timestamp")
    parser.add_argument("--limit", type=int, default=None, help="Max cases to run (after domain selection)")
    parser.add_argument("--case-ids", default=None, help="Comma-separated test case ids to run (after domain selection)")
    parser.add_argument("--llm-base-url", default=os.environ.get("BRIEFCASE_LLM_BASE_URL", "http://127.0.0.1:8081"))
    parser.add_argument("--llm-timeout", type=float, default=300.0)
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=None,
        help="Optional fallback context size; the running llama-server n_ctx is detected automatically.",
    )
    parser.add_argument("--isolate-state", action=argparse.BooleanOptionalAction, default=True,
                        help="Use temporary copies of state.db, DuckDB, and LanceDB (default: true)")
    parser.add_argument("--rebuild-stores", action="store_true",
                        help="In isolated mode, build fresh stores by ingesting only the selected domains")
    parser.add_argument("--keep-state-copy", action="store_true", help="Keep isolated stores for debugging")
    parser.add_argument("--verification-mode", choices=["off", "shadow", "enforce"], default=None,
                        help="Override configured answer verification mode (default: from app config)")
    parser.add_argument("--llm-judge", dest="llm_judge", action="store_true", default=True,
                        help="Use local LLM judge for failed long-form/summary answers (default enabled)")
    parser.add_argument("--no-llm-judge", dest="llm_judge", action="store_false",
                        help="Disable the local LLM judge for this benchmark run")
    parser.add_argument("--judge-min-expected-chars", type=int, default=180)
    parser.add_argument("--deep-retry-failed", action="store_true",
                        help="Re-run initially failed cases with effort=deep and track whether the deeper search fixes them")
    parser.add_argument("--no-resource-monitor", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = build_parser().parse_args()
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
