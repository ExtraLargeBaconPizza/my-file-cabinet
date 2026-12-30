from __future__ import annotations

import json
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.storage.sqlite_store import get_connection

EXTRACTOR_VERSION = "phase-doc-tables-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cache_key(sha256: str, *, extractor_version: str, ocr_version: str, vlm_version: str, source_name: str = "") -> str:
    # Content-addressed: identical bytes under a new filename reuse the same extraction.
    return f"{sha256}:{extractor_version}:{ocr_version}:{vlm_version}"


def _block_to_dict(block: Any) -> dict[str, Any]:
    return {
        "text": getattr(block, "text", ""),
        "page_number": int(getattr(block, "page_number", 0) or 0),
        "section_header": getattr(block, "section_header", "") or "",
        "bbox_json": getattr(block, "bbox_json", "[]") or "[]",
        "metadata": getattr(block, "metadata", {}) or {},
    }


def _result_to_dict(result: Any) -> dict[str, Any] | None:
    metadata = dict(getattr(result, "metadata", {}) or {})
    if metadata.get("extracted_files"):
        return None
    try:
        return {
            "blocks": [_block_to_dict(b) for b in (getattr(result, "blocks", []) or [])],
            "tables": list(getattr(result, "tables", []) or []),
            "warning": getattr(result, "warning", None),
            "ocr_confidence": getattr(result, "ocr_confidence", None),
            "metadata": metadata,
        }
    except Exception:
        return None


def _dict_to_result(payload: dict[str, Any]):
    from backend.ingestion.parsers.base import ParseBlock, ParseResult

    blocks = [
        ParseBlock(
            text=str(item.get("text", "")),
            page_number=int(item.get("page_number", 0) or 0),
            section_header=str(item.get("section_header", "") or ""),
            bbox_json=str(item.get("bbox_json", "[]") or "[]"),
            metadata=dict(item.get("metadata", {}) or {}),
        )
        for item in (payload.get("blocks") or [])
    ]
    return ParseResult(
        blocks=blocks,
        tables=list(payload.get("tables") or []),
        warning=payload.get("warning"),
        ocr_confidence=payload.get("ocr_confidence"),
        metadata=dict(payload.get("metadata") or {}),
    )


def get_cached_extraction(
    sha256: str,
    *,
    extractor_version: str,
    ocr_version: str,
    vlm_version: str,
    source_name: str = "",
    sqlite_path: Path | None = None,
    conn=None,
):
    if not sha256:
        return None
    key = cache_key(sha256, extractor_version=extractor_version, ocr_version=ocr_version, vlm_version=vlm_version, source_name=source_name)
    owns_conn = conn is None
    if conn is None:
        conn = get_connection(sqlite_path) if sqlite_path else get_connection()
    try:
        row = conn.execute("SELECT payload FROM extraction_cache WHERE cache_key = ?", (key,)).fetchone()
        if not row:
            return None
        if owns_conn:
            try:
                conn.execute("UPDATE extraction_cache SET last_used_at = ? WHERE cache_key = ?", (_utc_now(), key))
                conn.commit()
            except Exception:
                pass
        raw = zlib.decompress(bytes(row["payload"]))
        payload = json.loads(raw.decode("utf-8"))
        return _dict_to_result(payload)
    except Exception:
        return None
    finally:
        if owns_conn:
            conn.close()


def store_cached_extraction(
    sha256: str,
    result: Any,
    *,
    extractor_version: str,
    ocr_version: str,
    vlm_version: str,
    source_name: str = "",
    sqlite_path: Path | None = None,
    conn=None,
) -> bool:
    if not sha256:
        return False
    payload = _result_to_dict(result)
    if payload is None:
        return False
    key = cache_key(sha256, extractor_version=extractor_version, ocr_version=ocr_version, vlm_version=vlm_version, source_name=source_name)
    try:
        blob = zlib.compress(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"), level=6)
    except Exception:
        return False
    now = _utc_now()
    owns_conn = conn is None
    if conn is None:
        conn = get_connection(sqlite_path) if sqlite_path else get_connection()
    try:
        conn.execute(
            """
            INSERT INTO extraction_cache(cache_key, sha256, extractor_version, ocr_version, vlm_version, payload, created_at, last_used_at)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload=excluded.payload, last_used_at=excluded.last_used_at
            """,
            (key, sha256, extractor_version, ocr_version, vlm_version, blob, now, now),
        )
        conn.commit()
        return True
    except Exception:
        return False
    finally:
        if owns_conn:
            conn.close()
