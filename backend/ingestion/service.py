from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.storage.duckdb_store import get_duckdb_connection
from backend.storage.sqlite_store import (
    _utc_now,
    delete_entity_links_for_file,
    delete_file_inventory,
    get_connection,
    get_file_by_path,
    insert_entity_links,
    update_file_scan_state,
    upsert_file_inventory,
)
from backend.ingestion import ocr as ocr_module
from backend.ingestion.embeddings import embedding_version_for, resolve_embedder
from backend.ingestion.extraction_cache import EXTRACTOR_VERSION, get_cached_extraction, store_cached_extraction
from backend.ingestion.formats import classify_file
from backend.ingestion.indexer import ChunkWriteBatcher, chunk_parse_blocks, delete_chunks_for_file, upsert_chunks_to_lancedb
from backend.ingestion.parsers.audio_parser import AudioParser
from backend.ingestion.parsers.container_parser import ContainerParser
from backend.ingestion.parsers.docling_parser import DoclingParser
from backend.ingestion.parsers.image_parser import ImageParser
from backend.ingestion.parsers.json_parser import JsonParser
from backend.ingestion.parsers.tabular_parser import TabularParser
from backend.ingestion.utils import is_ignored_path, normalize_windows_path, sha256_file, wait_for_file_readable
from backend.ingestion.vlm import get_default_vlm_captioner, vlm_version_for_captioner


_DUCKDB_LOCK = threading.RLock()


class ParserRegistry:
    def __init__(self, vlm_captioner=None):
        self.parsers = [
            TabularParser(),
            JsonParser(),
            ImageParser(vlm_captioner=vlm_captioner),
            ContainerParser(),
            AudioParser(),
            DoclingParser(),  # docs/text fallback last among broad handlers
        ]

    def parse(self, path: str, virtual_path: str | None = None):
        for parser in self.parsers:
            if parser.can_parse(path):
                return parser.parse(path, virtual_path=virtual_path)
        # default text-ish fallback
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            text = f"[Binary/unreadable file: {p.name}]"
        from backend.ingestion.parsers.base import ParseBlock, ParseResult
        return ParseResult(blocks=[ParseBlock(text=text, section_header=p.name)])


_REGISTRY_LOCK = threading.Lock()
_REGISTRY_CACHE: dict[int | None, ParserRegistry] = {}


def get_parser_registry(vlm_captioner=None) -> ParserRegistry:
    key = id(vlm_captioner) if vlm_captioner is not None else None
    with _REGISTRY_LOCK:
        registry = _REGISTRY_CACHE.get(key)
        if registry is None:
            registry = ParserRegistry(vlm_captioner=vlm_captioner)
            _REGISTRY_CACHE[key] = registry
        return registry


def _file_type_from_path(path: str) -> str:
    return Path(path).suffix.lower().lstrip('.')


def _iso_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def _folder_tag_for(path: str, watched_roots: list[str]) -> str:
    p = Path(path)
    best = ""
    for root in watched_roots:
        try:
            rp = Path(root)
            if p.is_relative_to(rp):
                if len(str(rp)) > len(best):
                    best = str(rp)
        except Exception:
            continue
    return Path(best).name if best else ""


def _table_name(file_id: int, sheet_name: str) -> str:
    import re
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", sheet_name).strip("_").lower() or "sheet"
    return f"tbl_{file_id}_{safe[:40]}"


def _delete_duckdb_rows_for_file(duckdb_path: Path | None, file_id: int) -> None:
    conn = get_duckdb_connection(duckdb_path) if duckdb_path else get_duckdb_connection()
    try:
        # drop per-sheet tables
        rows = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE ?", (f"tbl_{file_id}_%",)).fetchall()
        for (tname,) in rows:
            conn.execute(f'DROP TABLE IF EXISTS "{tname}"')
        existing = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tabular_rows" in existing:
            conn.execute("DELETE FROM tabular_rows WHERE file_id = ?", (file_id,))
        if "tabular_files" in existing:
            conn.execute("DELETE FROM tabular_files WHERE file_id = ?", (file_id,))
    finally:
        conn.close()


def delete_duckdb_rows_for_file(duckdb_path: Path | None, file_id: int) -> None:
    _delete_duckdb_rows_for_file(duckdb_path, file_id)


def _duckdb_bind_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "to_pydatetime"):
        try:
            return value.to_pydatetime()
        except Exception:
            return str(value)
    if hasattr(value, "item") and type(value).__module__.startswith("numpy"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _duckdb_column_type(table: dict[str, Any], column: str) -> str:
    explicit = (table.get("duckdb_types") or {}).get(column)
    if explicit in {"BOOLEAN", "BIGINT", "DOUBLE", "TIMESTAMP", "DATE", "VARCHAR"}:
        return str(explicit)
    declared = str((table.get("column_types") or {}).get(column) or "").lower()
    if "bool" in declared:
        return "BOOLEAN"
    if "int" in declared or "uint" in declared:
        return "BIGINT"
    if "float" in declared:
        return "DOUBLE"
    if "datetime" in declared:
        return "TIMESTAMP"
    return "VARCHAR"


def _insert_typed_table(conn, table_name: str, frame: pd.DataFrame) -> None:
    view = "_mfc_ingest_df"
    conn.register(view, frame)
    try:
        conn.execute(f'INSERT INTO "{table_name}" SELECT * FROM {view}')
    finally:
        conn.unregister(view)


def _cleanup_file_tables(conn, file_id: int) -> None:
    try:
        rows = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE ?", (f"tbl_{file_id}_%",)).fetchall()
        for (tname,) in rows:
            conn.execute(f'DROP TABLE IF EXISTS "{tname}"')
        existing = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tabular_rows" in existing:
            conn.execute("DELETE FROM tabular_rows WHERE file_id = ?", (file_id,))
        if "tabular_files" in existing:
            conn.execute("DELETE FROM tabular_files WHERE file_id = ?", (file_id,))
    except Exception:
        pass


def _insert_dataframe(conn, table_name: str, frame: pd.DataFrame) -> None:
    view = "_mfc_ingest_df"
    conn.register(view, frame)
    try:
        conn.execute(f'INSERT INTO "{table_name}" SELECT * FROM {view}')
    finally:
        conn.unregister(view)


def _store_tabular_in_duckdb(*, duckdb_path: Path | None, file_id: int, file_path: str, tables: list[dict[str, Any]]) -> None:
    if not tables:
        return
    conn = get_duckdb_connection(duckdb_path) if duckdb_path else get_duckdb_connection()
    try:
        try:
            conn.execute("ALTER TABLE tabular_files ADD COLUMN IF NOT EXISTS column_headers_json TEXT")
        except Exception:
            pass
        for table in tables:
            tname = _table_name(file_id, table["sheet_name"])
            rows = table.get("rows", [])
            cols = table.get("columns", [])
            if cols:
                typed_defs = ", ".join(f'"{c}" {_duckdb_column_type(table, c)}' for c in cols)
                try:
                    conn.execute(f'CREATE OR REPLACE TABLE "{tname}" ({typed_defs})')
                    if rows:
                        frame = pd.DataFrame(
                            [{c: _duckdb_bind_value(row.get(c)) for c in cols} for row in rows],
                            columns=cols,
                        ).astype(object)
                        _insert_typed_table(conn, tname, frame)
                except Exception:
                    # Preserve ingestion even when a column contains mixed or
                    # malformed values: fall back to the legacy all-VARCHAR table.
                    conn.execute(f'DROP TABLE IF EXISTS "{tname}"')
                    col_defs = ", ".join(f'"{c}" VARCHAR' for c in cols)
                    conn.execute(f'CREATE OR REPLACE TABLE "{tname}" ({col_defs})')
                    if rows:
                        bind_rows = [
                            [None if (value := _duckdb_bind_value(row.get(c))) is None else str(value) for c in cols]
                            for row in rows
                        ]
                        frame = pd.DataFrame(bind_rows, columns=cols).astype(object)
                        _insert_dataframe(conn, tname, frame)
            else:
                conn.execute(f'CREATE OR REPLACE TABLE "{tname}" (value VARCHAR)')
            original_columns = table.get("original_columns") or {c: c for c in cols}
            conn.execute("DELETE FROM tabular_files WHERE file_id=? AND sheet_name=?", (file_id, table["sheet_name"]))
            conn.execute(
                "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
                (file_id, file_path, table["sheet_name"], int(table.get("row_count", len(rows))), json_dumps(original_columns)),
            )
            conn.execute("DELETE FROM tabular_rows WHERE file_id=? AND sheet_name=?", (file_id, table["sheet_name"]))
            if rows:
                row_frame = pd.DataFrame(
                    [(file_id, table["sheet_name"], i, json_dumps(row)) for i, row in enumerate(rows)],
                    columns=["file_id", "sheet_name", "row_index", "row_json"],
                )
                view = "_mfc_ingest_rows_df"
                conn.register(view, row_frame)
                try:
                    conn.execute(f"INSERT INTO tabular_rows SELECT * FROM {view}")
                finally:
                    conn.unregister(view)
    except Exception:
        _cleanup_file_tables(conn, file_id)
        raise
    finally:
        conn.close()


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _parse_embedded_archives(parse_result, *, parent_virtual_path: str, registry: ParserRegistry):
    # Recursively parse extracted archive files into additional blocks/tables.
    from backend.ingestion.parsers.base import ParseResult, ParseBlock
    out_blocks = list(parse_result.blocks)
    out_tables = list(parse_result.tables)
    warnings = []
    extracted = (parse_result.metadata or {}).get("extracted_files", []) or []
    for item in extracted:
        name = item.get("name", "file")
        data = item.get("data", b"")
        suffix = Path(name).suffix.lower() or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            virtual = f"{parent_virtual_path} -> {name}"
            inner = registry.parse(tmp_path, virtual_path=virtual)
            # flatten nested archives one level deep
            if (inner.metadata or {}).get("extracted_files"):
                nested = _parse_embedded_archives(inner, parent_virtual_path=virtual, registry=registry)
                inner_blocks, inner_tables, inner_warnings = nested
            else:
                inner_blocks, inner_tables, inner_warnings = inner.blocks, inner.tables, ([inner.warning] if inner.warning else [])
            for b in inner_blocks:
                b.section_header = b.section_header or virtual
                b.metadata = {**(b.metadata or {}), "virtual_path": virtual}
            out_blocks.extend(inner_blocks)
            out_tables.extend(inner_tables)
            warnings.extend(inner_warnings)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    return out_blocks, out_tables, [w for w in warnings if w]


def ingest_file(path: str | Path, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None,
                watched_roots: list[str] | None = None, embedder=None, vlm_captioner=None,
                chunk_batcher: ChunkWriteBatcher | None = None, reason: str = "") -> dict[str, Any]:
    return index_file(path, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, watched_roots=watched_roots, embedder=embedder, vlm_captioner=vlm_captioner, chunk_batcher=chunk_batcher, reason=reason)


def index_file(path: str | Path, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None,
               watched_roots: list[str] | None = None, embedder=None, vlm_captioner=None, folder_id: int | None = None,
               file_size_bytes: int | None = None, mtime_epoch: float | None = None, file_hash: str | None = None, reason: str = "",
               chunk_batcher: ChunkWriteBatcher | None = None) -> dict[str, Any]:
    path_str = normalize_windows_path(path)
    p = Path(path_str)
    if is_ignored_path(p):
        return {"status": "ignored", "path": path_str}
    if not p.exists() or not p.is_file():
        return {"status": "missing", "path": path_str}

    wait_for_file_readable(p)
    stat = p.stat()
    file_hash = file_hash or sha256_file(p)
    file_type = _file_type_from_path(p.name)
    watched_roots = watched_roots or []
    folder_tag = _folder_tag_for(path_str, watched_roots)
    mtime_epoch = float(stat.st_mtime) if mtime_epoch is None else float(mtime_epoch)
    file_size_bytes = int(stat.st_size) if file_size_bytes is None else int(file_size_bytes)
    modified_at = datetime.fromtimestamp(mtime_epoch, tz=timezone.utc).isoformat()

    effective_embedder = embedder or (getattr(chunk_batcher, "embedder", None) if chunk_batcher is not None else None) or resolve_embedder()
    if chunk_batcher is not None and getattr(chunk_batcher, "embedder", None) is None:
        chunk_batcher.embedder = effective_embedder
    current_embedding_version = embedding_version_for(effective_embedder)
    conn = get_connection(sqlite_path) if sqlite_path else get_connection()
    try:
        existing = get_file_by_path(conn, path_str)
        same_embedding = bool(existing) and str(existing.get("embedding_version") or "") == current_embedding_version
        if existing and existing.get("sha256") == file_hash and existing.get("ingestion_status") == "indexed" and same_embedding and reason not in ("modified", "rescan"):
            update_file_scan_state(conn, int(existing["file_id"]), mtime_epoch=mtime_epoch, file_size_bytes=file_size_bytes, last_scanned_at=_utc_now(), status="synced")
            return {"status": "unchanged", "file_id": existing["file_id"], "path": path_str}

        file_id = upsert_file_inventory(
            conn,
            path=path_str,
            sha256=file_hash,
            file_type=file_type,
            modified_at=modified_at,
            ingestion_status="indexing",
            error_message=None,
            ocr_confidence=None,
            folder_tag=folder_tag,
            file_name=p.name,
            file_size_bytes=file_size_bytes,
            mtime_epoch=mtime_epoch,
            chunk_count=int(existing.get("chunk_count") or 0) if existing else 0,
            status="indexing",
            last_scanned_at=_utc_now(),
            folder_id=folder_id,
            commit=True,
        )
        # Refresh previous derived data only when this file existed before.
        if existing is not None:
            if chunk_batcher is not None:
                chunk_batcher.stage_delete(file_id)
            else:
                delete_chunks_for_file(file_id, lancedb_dir)
            delete_entity_links_for_file(conn, file_id, commit=True)
            with _DUCKDB_LOCK:
                _delete_duckdb_rows_for_file(duckdb_path, file_id)

        resolved_captioner = vlm_captioner if vlm_captioner is not None else get_default_vlm_captioner()
        ocr_ver = ocr_module.ocr_version()
        vlm_ver = vlm_version_for_captioner(resolved_captioner)
        parse_result = get_cached_extraction(
            file_hash,
            extractor_version=EXTRACTOR_VERSION,
            ocr_version=ocr_ver,
            vlm_version=vlm_ver,
            source_name=p.name,
            sqlite_path=sqlite_path,
            conn=conn,
        )
        registry = None
        if parse_result is None:
            registry = get_parser_registry(resolved_captioner)
            parse_result = registry.parse(str(p), virtual_path=p.name)
            parse_result.metadata = {**(parse_result.metadata or {}), "file_kind": classify_file(path_str)}
            store_cached_extraction(
                file_hash,
                parse_result,
                extractor_version=EXTRACTOR_VERSION,
                ocr_version=ocr_ver,
                vlm_version=vlm_ver,
                source_name=p.name,
                sqlite_path=sqlite_path,
                conn=conn,
            )
        blocks = list(parse_result.blocks)
        tables = list(parse_result.tables)
        warnings = [parse_result.warning] if parse_result.warning else []
        if (parse_result.metadata or {}).get("extracted_files"):
            if registry is None:
                registry = get_parser_registry(resolved_captioner)
            b2, t2, w2 = _parse_embedded_archives(parse_result, parent_virtual_path=p.name, registry=registry)
            blocks, tables = b2, tables + t2
            warnings.extend(w2)

        if tables:
            try:
                with _DUCKDB_LOCK:
                    _store_tabular_in_duckdb(duckdb_path=duckdb_path, file_id=file_id, file_path=path_str, tables=tables)
            except Exception as e:
                warnings.append(f"Table data could not be stored and was skipped: {e}")

        # chunk/index into LanceDB and entities into SQLite
        drafts, entities = chunk_parse_blocks(
            file_id=file_id,
            file_path=path_str,
            folder_tag=folder_tag,
            file_type=file_type,
            blocks=blocks,
            embedder=effective_embedder,
            embed=chunk_batcher is None,
            effective_date=modified_at[:10],
        )
        if chunk_batcher is not None:
            chunk_batcher.stage_drafts(drafts)
        else:
            upsert_chunks_to_lancedb(drafts, lancedb_dir)
        if entities:
            insert_entity_links(conn, file_id, entities, commit=False)

        warning_text = "; ".join([w for w in warnings if w]) or None
        status = "warning" if warning_text else "indexed"
        upsert_file_inventory(
            conn,
            path=path_str,
            sha256=file_hash,
            file_type=file_type,
            modified_at=modified_at,
            ingestion_status=status,
            error_message=warning_text,
            ocr_confidence=parse_result.ocr_confidence,
            folder_tag=folder_tag,
            file_name=p.name,
            file_size_bytes=file_size_bytes,
            mtime_epoch=mtime_epoch,
            chunk_count=len(drafts),
            status="synced" if status in ("indexed", "warning") else status,
            last_scanned_at=_utc_now(),
            folder_id=folder_id,
            embedding_version=current_embedding_version,
            commit=False,
        )
        conn.commit()
        return {"status": status, "file_id": file_id, "path": path_str, "chunks": len(drafts), "tables": len(tables), "warning": warning_text, "action": reason or "indexed"}
    except Exception as e:
        # best-effort mark failure
        try:
            existing = get_file_by_path(conn, path_str)
            if existing:
                upsert_file_inventory(conn, path=path_str, sha256=existing.get("sha256"), file_type=existing.get("file_type") or _file_type_from_path(path_str), modified_at=existing.get("modified_at"), ingestion_status="error", error_message=str(e), ocr_confidence=existing.get("ocr_confidence"), folder_tag=existing.get("folder_tag") or "", file_name=p.name, file_size_bytes=file_size_bytes, mtime_epoch=mtime_epoch, chunk_count=existing.get("chunk_count"), status="error", last_scanned_at=_utc_now(), folder_id=folder_id)
            else:
                upsert_file_inventory(conn, path=path_str, sha256=file_hash if 'file_hash' in locals() else None, file_type=_file_type_from_path(path_str), modified_at=modified_at if 'modified_at' in locals() else None, ingestion_status="error", error_message=str(e), ocr_confidence=None, folder_tag=folder_tag if 'folder_tag' in locals() else "", file_name=p.name, file_size_bytes=file_size_bytes, mtime_epoch=mtime_epoch, chunk_count=0, status="error", last_scanned_at=_utc_now(), folder_id=folder_id)
        except Exception:
            pass
        return {"status": "error", "path": path_str, "error": str(e)}
    finally:
        conn.close()


def purge_file(path: str | Path, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None) -> dict[str, Any]:
    path_str = normalize_windows_path(path)
    conn = get_connection(sqlite_path) if sqlite_path else get_connection()
    try:
        row = get_file_by_path(conn, path_str)
        if not row:
            return {"status": "missing", "path": path_str}
        return delete_file_record(path_str, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, file_id=int(row["file_id"]))
    finally:
        conn.close()


def delete_file_record(path: str | Path, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None, file_id: int | None = None) -> dict[str, Any]:
    path_str = normalize_windows_path(path)
    conn = get_connection(sqlite_path) if sqlite_path else get_connection()
    try:
        row = get_file_by_path(conn, path_str)
        resolved_id = file_id or (int(row["file_id"]) if row else None)
        if resolved_id is None:
            return {"status": "missing", "path": path_str}
        delete_chunks_for_file(resolved_id, lancedb_dir)
        delete_entity_links_for_file(conn, resolved_id)
        _delete_duckdb_rows_for_file(duckdb_path, resolved_id)
        delete_file_inventory(conn, resolved_id)
        return {"status": "deleted", "path": path_str, "file_id": resolved_id}
    finally:
        conn.close()
