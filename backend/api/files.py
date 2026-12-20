from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.storage.sqlite_store import get_connection

router = APIRouter(prefix="/api/files", tags=["files"])


def _lookup_file(file_id: int | None, path: str | None) -> dict[str, Any]:
    conn = get_connection()
    try:
        row = None
        if file_id is not None:
            row = conn.execute("SELECT * FROM file_inventory WHERE file_id=?", (int(file_id),)).fetchone()
        elif path:
            row = conn.execute("SELECT * FROM file_inventory WHERE path=?", (path,)).fetchone()
        if not row and path:
            # allow preview of known absolute path even if not inventoried (local-only app)
            p = Path(path)
            if p.exists() and p.is_file():
                return {"file_id": file_id, "path": str(p), "file_type": p.suffix.lstrip('.').lower()}
            raise HTTPException(status_code=404, detail="File not found")
        if not row:
            raise HTTPException(status_code=404, detail="File not found")
        return dict(row)
    finally:
        conn.close()


@router.get("/inventory")
def inventory_files(
    query: str | None = Query(default=None),
    folder_id: int | None = None,
    status: str | None = Query(default=None),
    limit: int = 100,
    offset: int = 0,
):
    limit = max(1, min(int(limit or 100), 500))
    offset = max(0, int(offset or 0))
    term = str(query or "").strip().lower()
    status_filter = str(status or "").strip().lower() or None
    where = ["1=1"]
    params: list[Any] = []
    if term:
        like = f"%{term}%"
        where.append("(lower(COALESCE(i.file_name, i.path)) LIKE ? OR lower(i.path) LIKE ?)")
        params.extend([like, like])
    if folder_id is not None:
        where.append("i.folder_id = ?")
        params.append(int(folder_id))
    if status_filter:
        where.append("lower(COALESCE(i.ingestion_status, i.status, '')) = ?")
        params.append(status_filter)
    base = (
        "FROM file_inventory i LEFT JOIN watched_folders w ON w.id = i.folder_id "
        "WHERE " + " AND ".join(where)
    )
    conn = get_connection()
    try:
        total = int(conn.execute("SELECT COUNT(*) " + base, params).fetchone()[0] or 0)
        rows = conn.execute(
            "SELECT i.file_id, i.path, COALESCE(i.file_name, i.path) AS file_name, i.file_type, "
            "i.file_size_bytes, i.mtime_epoch, i.folder_id, w.path AS folder_path, i.chunk_count, "
            "i.ingestion_status, i.status, i.error_message, i.ocr_confidence "
            + base
            + " ORDER BY lower(COALESCE(i.file_name, i.path)), i.file_id LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        return {"files": [dict(r) for r in rows], "total": total, "limit": limit, "offset": offset}
    finally:
        conn.close()


@router.get("/content")
def get_file_content(file_id: int | None = None, path: str | None = Query(default=None)):
    rec = _lookup_file(file_id, path)
    p = Path(rec["path"])
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="File missing on disk")
    return FileResponse(str(p))


def _lookup_chunk(chunk_id: str | None) -> dict[str, Any] | None:
    if not chunk_id or not re.fullmatch(r"[A-Za-z0-9:_.-]+", str(chunk_id)):
        return None
    try:
        from backend.storage.lancedb_store import open_chunks_table

        rows = open_chunks_table().search().where(f"chunk_id = '{chunk_id}'").limit(1).to_list()
        if not rows:
            return None
        row = rows[0]
        text = str(row.get("text") or "")
        return {
            "chunk_id": str(row.get("chunk_id") or chunk_id),
            "chunk_text": text,
            "snippet": text[:220],
            "page_number": int(row.get("page_number") or 0),
            "section_header": str(row.get("section_header") or ""),
            "bbox_json": str(row.get("bbox_json") or "[]"),
        }
    except Exception:
        return None


@router.get("/preview")
def preview_file(
    file_id: int | None = None,
    path: str | None = Query(default=None),
    page: int = 1,
    limit: int = 50,
    chunk_id: str | None = Query(default=None),
):
    rec = _lookup_file(file_id, path)
    p = Path(rec["path"])
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="File missing on disk")
    suffix = p.suffix.lower().lstrip('.')
    limit = max(1, min(int(limit or 50), 500))
    preview: dict[str, Any] = {"file_id": rec.get("file_id"), "file_path": str(p), "file_type": suffix, "page": page}
    chunk_info = _lookup_chunk(chunk_id)
    if chunk_info:
        preview.update({k: v for k, v in chunk_info.items() if k not in {"page_number", "section_header"}})
        if not preview.get("section_header"):
            preview["section_header"] = chunk_info.get("section_header", "")
        if not preview.get("page_number") or int(preview.get("page_number") or 0) <= 0:
            preview["page"] = chunk_info.get("page_number") or page

    if suffix in {"txt", "md", "rtf", "html", "htm", "mht", "csv", "tsv", "json", "jsonl", "ndjson", "geojson", "log"}:
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)
        total_pages = max(1, (total_lines + limit - 1) // limit)
        page_num = max(1, min(int(page or 1), total_pages))
        start = (page_num - 1) * limit
        chunk = lines[start:start + limit]
        preview.update({"kind": "text", "page": page_num, "total_pages": total_pages, "total_lines": total_lines, "lines": chunk})
        if suffix in {"csv", "tsv"}:
            delim = "\t" if suffix == "tsv" else ","
            rows = list(csv.reader(chunk, delimiter=delim))
            preview.update({"kind": "table", "columns": rows[0] if rows else [], "rows": rows[1:20] if len(rows) > 1 else []})
        elif suffix == "json":
            try:
                obj = json.loads(text)
                preview.update({"kind": "json", "json": obj})
            except Exception:
                pass
        return preview

    if suffix in {"xlsx", "xls", "ods", "parquet"}:
        try:
            import duckdb
            from backend.config import DUCKDB_PATH
            con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
            try:
                tables = [str(t[0]) for t in con.execute("SHOW TABLES").fetchall()]
                fid = rec.get("file_id")
                candidates = [t for t in tables if fid is not None and t.startswith(f"tbl_{fid}_")]
                table_name = candidates[0] if candidates else None
                if not table_name:
                    return {**preview, "kind": "table", "columns": [], "rows": [], "note": "No extracted table found."}
                pragma_table = table_name.replace("'", "''")
                cols = [r[1] for r in con.execute(f"PRAGMA table_info('{pragma_table}')").fetchall()]
                quoted_table = table_name.replace('"', '""')
                rows = con.execute(f'SELECT * FROM "{quoted_table}" LIMIT {int(limit)}').fetchall()
                return {**preview, "kind": "table", "table_name": table_name, "columns": cols, "rows": rows}
            finally:
                con.close()
        except Exception as e:
            return {**preview, "kind": "unsupported", "note": f"Could not preview table: {e}"}

    if suffix in {"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"}:
        return {**preview, "kind": "image", "url": f"/api/files/content?path={quote(str(p), safe='')}"}

    if suffix == "pdf":
        # Return file URL for browser/pdf viewer; frontend can use embed. Also include extracted text snippet via pypdf if available.
        note = None
        text = ""
        page_num = page if page and page > 0 else 1
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            total_pages = len(reader.pages)
            idx = max(0, min(page_num - 1, max(total_pages - 1, 0)))
            page_num = idx + 1
            text = ((reader.pages[idx].extract_text() or "").strip())[:4000] if total_pages else ""
            preview["page"] = page_num
            preview["total_pages"] = total_pages
            if not text:
                note = "No extractable text found on this PDF page. The page may be scanned; use the PDF view above."
        except Exception:
            note = "PDF text preview unavailable; showing document file."
        return {**preview, "kind": "pdf", "url": f"/api/files/content?path={quote(str(p), safe='')}", "text": text, "note": note}

    # default: serve as downloadable/content
    return {**preview, "kind": "binary", "url": f"/api/files/content?path={quote(str(p), safe='')}"}
