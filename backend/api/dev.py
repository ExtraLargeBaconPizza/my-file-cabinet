from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.config import EVAL_DIR, effective_config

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


def load_test_case_domains(eval_dir: Path | None = None) -> list[dict[str, Any]]:
    root = eval_dir or EVAL_DIR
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


@router.get("/test-cases")
def get_test_cases():
    if not effective_config().get("test_case_selection"):
        raise HTTPException(status_code=404, detail="Test case selection is disabled for this profile")
    return {"enabled": True, "domains": load_test_case_domains()}
