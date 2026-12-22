from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_RUN_LOCK = threading.Lock()
_RUNNING = False


def _enabled() -> bool:
    raw = os.environ.get("BRIEFCASE_SUMMARY_ENRICHMENT", "1").strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


def _fetch_chunks_by_ids(lancedb_dir: Path | None, chunk_ids: list[str]) -> list[Any]:
    if not chunk_ids:
        return []
    try:
        from backend.storage.lancedb_store import open_chunks_table

        table = open_chunks_table(lancedb_dir) if lancedb_dir else open_chunks_table()
        ids_sql = ", ".join("'" + str(cid).replace("'", "''") + "'" for cid in chunk_ids[:40])
        try:
            rows = table.search().where(f"chunk_id IN ({ids_sql})").limit(len(chunk_ids) + 5).to_pandas().to_dict(orient="records")
        except Exception:
            rows = []
        by_id = {str(r.get("chunk_id") or ""): r for r in rows}
        out: list[Any] = []
        for cid in chunk_ids:
            row = by_id.get(cid)
            if not row:
                continue
            out.append(SimpleNamespace(
                chunk_id=str(row.get("chunk_id") or ""),
                file_id=int(row.get("file_id", 0) or 0),
                file_path=str(row.get("file_path") or ""),
                page_number=int(row.get("page_number", 0) or 0),
                section_header=str(row.get("section_header") or ""),
                text=str(row.get("text") or ""),
            ))
        return out
    except Exception:
        return []


async def _enrich_once(*, sqlite_path: Path | None, lancedb_dir: Path | None, max_sections: int = 8) -> int:
    from backend.inference.chat_priority import chat_priority_active, wait_for_chat_idle
    from backend.rag.llm_client import LlamaCppClient
    from backend.rag.synthesis import section_map_prompt, summary_model_key
    from backend.storage.sqlite_store import (
        get_connection,
        list_pending_summary_sections,
        store_section_summary,
    )

    if chat_priority_active():
        return 0
    try:
        from backend.inference.manager import get_inference_manager

        await asyncio.to_thread(get_inference_manager().ensure_running)
    except Exception:
        return 0
    model_key = summary_model_key(sqlite_path)
    conn = get_connection(sqlite_path) if sqlite_path else get_connection()
    processed = 0
    try:
        pending = list_pending_summary_sections(conn, model_key=model_key, min_chars=1200, limit=max_sections)
        if not pending:
            return 0
        llm = LlamaCppClient()
        if not getattr(llm, "enabled", False):
            return 0
        for section in pending:
            if chat_priority_active() or not wait_for_chat_idle(0.2):
                break
            chunks = _fetch_chunks_by_ids(lancedb_dir, list(section.get("chunk_ids") or []))
            if not chunks:
                continue
            sys_prompt, user_prompt = section_map_prompt(
                "Prepare a concise section summary for later document-level synthesis.",
                str(section.get("section_header") or ""),
                chunks,
            )
            try:
                resp = await llm.chat_completion(
                    messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    temperature=0.1,
                    max_tokens=260,
                    enable_thinking=False,
                )
                text = str(getattr(resp, "content", "") or "").strip()
            except Exception:
                break
            if not text:
                continue
            store_section_summary(
                conn,
                file_id=int(section.get("file_id") or 0),
                content_hash=str(section.get("content_hash") or ""),
                model_key=model_key,
                section_index=int(section.get("section_index") or 0),
                section_header=str(section.get("section_header") or ""),
                chunk_ids=list(section.get("chunk_ids") or []),
                summary_text=text,
            )
            processed += 1
            if processed >= max_sections:
                break
    finally:
        conn.close()
    return processed


def start_background_enrichment(
    *,
    sqlite_path: Path | None = None,
    lancedb_dir: Path | None = None,
    max_sections: int = 8,
) -> bool:
    global _RUNNING
    if not _enabled():
        return False
    with _RUN_LOCK:
        if _RUNNING:
            return False
        _RUNNING = True

    def runner() -> None:
        global _RUNNING
        try:
            asyncio.run(_enrich_once(sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, max_sections=max_sections))
        except Exception:
            pass
        finally:
            with _RUN_LOCK:
                _RUNNING = False

    thread = threading.Thread(target=runner, name="mfc-summary-enrichment", daemon=True)
    thread.start()
    return True
