from __future__ import annotations

import importlib.util
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException

from backend.config import EVAL_DIR, ROOT_DIR, effective_config

router = APIRouter(prefix="/api/dev", tags=["dev"])


def _read_json(path: Path, fallback: Any) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return fallback


def _case_record(case: dict[str, Any], domain: str) -> dict[str, Any]:
    return {
        "id": case.get("id"),
        "domain": case.get("domain") or domain,
        "question": case.get("question") or "",
        "answerable": case.get("answerable"),
        "source_dataset": case.get("source_dataset"),
        "expected_answer": case.get("expected_answer"),
        "scoring": case.get("scoring"),
        "source_docs": case.get("source_docs") or [],
    }


def _domain_files(root: Path) -> list[tuple[str, Path, str]]:
    manifest = _read_json(root / "manifest.json", {})
    manifest_domains = manifest.get("domains") if isinstance(manifest, dict) and isinstance(manifest.get("domains"), dict) else {}

    ordered: list[tuple[str, Path, str]] = []
    seen: set[str] = set()

    for domain, meta in manifest_domains.items():
        meta = meta if isinstance(meta, dict) else {}
        rel = meta.get("test_cases_file") or f"{domain}/test_cases.json"
        path = root / str(rel)
        if path.is_file():
            ordered.append((str(domain), path, str(meta.get("description") or "")))
            seen.add(str(domain))

    if root.is_dir():
        for path in sorted(root.glob("*/test_cases.json")):
            domain = path.parent.name
            if domain in seen:
                continue
            ordered.append((domain, path, ""))
            seen.add(domain)

    return ordered


def load_test_case_domains(eval_dir: Path | None = None) -> list[dict[str, Any]]:
    root = eval_dir or EVAL_DIR
    ordered = _domain_files(root)

    domains: list[dict[str, Any]] = []
    for domain, path, description in ordered:
        raw = _read_json(path, [])
        if not isinstance(raw, list):
            continue
        cases = [_case_record(item, domain) for item in raw if isinstance(item, dict) and item.get("question")]
        domains.append(
            {
                "id": domain,
                "label": domain.replace("_", " ").title(),
                "description": description,
                "count": len(cases),
                "cases": cases,
            }
        )
    return domains


@lru_cache(maxsize=1)
def _grader() -> Callable[[dict[str, Any], str], tuple[bool, str]]:
    path = ROOT_DIR / "data" / "eval" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("myfilecabinet_eval_benchmark", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load eval grader from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade_case


def _find_raw_case(case_id: str, eval_dir: Path | None = None) -> dict[str, Any] | None:
    root = eval_dir or EVAL_DIR
    for _domain, path, _description in _domain_files(root):
        raw = _read_json(path, [])
        if not isinstance(raw, list):
            continue
        for item in raw:
            if isinstance(item, dict) and str(item.get("id") or "") == case_id:
                return item
    return None


@router.get("/test-cases")
def get_test_cases():
    if not effective_config().get("test_case_selection"):
        raise HTTPException(status_code=404, detail="Test case selection is disabled for this profile")
    return {"enabled": True, "domains": load_test_case_domains()}


@router.post("/grade")
def grade_test_case(payload: dict[str, Any]):
    if not effective_config().get("test_case_selection"):
        raise HTTPException(status_code=404, detail="Test case selection is disabled for this profile")
    case_id = str(payload.get("case_id") or "").strip()
    answer = str(payload.get("answer") or "")
    case = _find_raw_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Test case not found")
    correct, reason = _grader()(case, answer)
    return {
        "correct": bool(correct),
        "reason": reason,
        "expected_answer": case.get("expected_answer"),
        "scoring": case.get("scoring"),
    }
