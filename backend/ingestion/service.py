from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.storage.duckdb_store import ensure_duckdb_schema, open_duckdb
from backend.storage.tabular_catalog import (
    dataset_id_for_root,
    dataset_root_for_document,
    dataset_root_for_file,
    decode_table_columns,
    infer_relationships,
    make_table_name,
)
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
from backend.ingestion.filters import is_ignored_file
from backend.ingestion.formats import classify_file
from backend.ingestion.indexer import ChunkWriteBatcher, chunk_parse_blocks, delete_chunks_for_file, replace_chunks_for_file
from backend.ingestion.parsers.audio_parser import AudioParser
from backend.ingestion.parsers.container_parser import ContainerParser
from backend.ingestion.parsers.document_parser import DocumentParser
from backend.ingestion.parsers.fhir_parser import FhirParser
from backend.ingestion.parsers.image_parser import ImageParser
from backend.ingestion.parsers.json_parser import JsonParser
from backend.ingestion.parsers.tabular_parser import TabularParser
from backend.ingestion.utils import normalize_windows_path, sha256_file, wait_for_file_readable
from backend.ingestion.vlm import get_default_vlm_captioner, vlm_version_for_captioner

logger = logging.getLogger(__name__)


class ParserRegistry:
    def __init__(self, vlm_captioner=None):
        self.parsers = [
            TabularParser(),
            FhirParser(),
            JsonParser(),
            ImageParser(vlm_captioner=vlm_captioner),
            ContainerParser(),
            AudioParser(),
            DocumentParser(),  # documents/PDF/DOCX/HTML/text fallback last among broad handlers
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


def _file_table_names(conn, file_id: int) -> list[str]:
    prefix = f"tbl_{int(file_id)}_"
    try:
        rows = conn.execute("SELECT table_name FROM information_schema.tables").fetchall()
    except Exception:
        rows = []
    names = [str(row[0]) for row in rows if row and row[0] is not None]
    return [name for name in names if name.startswith(prefix)]


def _purge_file_duckdb_rows(conn, file_id: int) -> None:
    old_rows = []
    try:
        old_rows = conn.execute(
            "SELECT table_name, sheet_name FROM tabular_files WHERE file_id = ?",
            (file_id,),
        ).fetchall()
    except Exception:
        old_rows = []
    old_names: set[str] = set()
    for stored_name, sheet_name in old_rows:
        if stored_name:
            old_names.add(str(stored_name))
        elif sheet_name is not None:
            old_names.add(make_table_name(file_id, str(sheet_name), 0))
    for tname in _file_table_names(conn, file_id):
        old_names.add(tname)
        safe = str(tname).replace('"', '""')
        conn.execute(f'DROP TABLE IF EXISTS "{safe}"')
    existing = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
    if "tabular_relationships" in existing and old_names:
        for tname in old_names:
            conn.execute(
                "DELETE FROM tabular_relationships WHERE lower(from_table) = lower(?) OR lower(to_table) = lower(?)",
                (tname, tname),
            )
    if "tabular_rows" in existing:
        conn.execute("DELETE FROM tabular_rows WHERE file_id = ?", (file_id,))
    if "tabular_files" in existing:
        conn.execute("DELETE FROM tabular_files WHERE file_id = ?", (file_id,))


def _delete_duckdb_rows_for_file(duckdb_path: Path | None, file_id: int) -> None:
    with open_duckdb(duckdb_path) as conn:
        _purge_file_duckdb_rows(conn, file_id)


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


def _insert_registered_frame(conn, table_name: str, frame: pd.DataFrame) -> None:
    view = "_mfc_ingest_df"
    safe_table = table_name.replace('"', '""')
    conn.register(view, frame)
    try:
        conn.execute(f'INSERT INTO "{safe_table}" SELECT * FROM {view}')
    finally:
        conn.unregister(view)


def _table_column_metadata(table: dict[str, Any], actual_types: dict[str, str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    cols = list(table.get("columns") or [])
    original_columns = table.get("original_columns") or {c: c for c in cols}
    profiles_in = table.get("profiles") or {}
    columns_meta: dict[str, Any] = {}
    profiles_out: dict[str, Any] = {}
    for c in cols:
        col_type = (actual_types or {}).get(c) or _duckdb_column_type(table, c)
        columns_meta[c] = {
            "name": c,
            "header": str(original_columns.get(c, c)),
            "type": col_type,
        }
        prof = dict(profiles_in.get(c) or {}) if isinstance(profiles_in.get(c), dict) else {}
        prof["type"] = col_type
        profiles_out[c] = prof
    return columns_meta, profiles_out


def _store_tabular_in_duckdb(
    *,
    duckdb_path: Path | None,
    file_id: int,
    file_path: str,
    tables: list[dict[str, Any]],
    dataset_id: str | None = None,
    dataset_root: str | None = None,
    folder_id: int | None = None,
    content_hash: str = "",
    extractor_version: str = "",
) -> None:
    if not tables:
        return
    from backend.storage.tabular_catalog import dataset_id_for_root, dataset_root_for_file

    effective_root = str(dataset_root or dataset_root_for_file(file_path))
    effective_dataset_id = str(dataset_id or dataset_id_for_root(effective_root))
    with open_duckdb(duckdb_path) as conn:
        ensure_duckdb_schema(conn)
        old_rows = conn.execute(
            "SELECT sheet_name, table_name FROM tabular_files WHERE file_id = ?",
            (file_id,),
        ).fetchall()
        old_names: set[str] = set()
        for sheet_name, stored_name in old_rows:
            if sheet_name is None and stored_name is None:
                continue
            old_names.add(str(stored_name or make_table_name(file_id, str(sheet_name or ""), 0)))
        for tname in _file_table_names(conn, file_id):
            old_names.add(tname)

        staged: list[dict[str, Any]] = []
        try:
            # Build replacement tables under staging names first. If typed insertion
            # fails, retry as VARCHAR without disturbing existing live tables.
            for idx, table in enumerate(tables):
                final_name = make_table_name(file_id, table["sheet_name"], idx)
                stage_name = f"__mfc_stage_{file_id}_{idx}"
                rows = list(table.get("rows", []) or [])
                cols = list(table.get("columns", []) or [])
                actual_types: dict[str, str] = {}
                conn.execute(f'DROP TABLE IF EXISTS "{stage_name}"')
                if cols:
                    typed_defs = ", ".join(f'"{c}" {_duckdb_column_type(table, c)}' for c in cols)
                    try:
                        conn.execute(f'CREATE TABLE "{stage_name}" ({typed_defs})')
                        if rows:
                            frame = pd.DataFrame(
                                [{c: _duckdb_bind_value(row.get(c)) for c in cols} for row in rows],
                                columns=cols,
                            ).astype(object)
                            _insert_registered_frame(conn, stage_name, frame)
                        actual_types = {c: _duckdb_column_type(table, c) for c in cols}
                    except Exception:
                        conn.execute(f'DROP TABLE IF EXISTS "{stage_name}"')
                        col_defs = ", ".join(f'"{c}" VARCHAR' for c in cols)
                        conn.execute(f'CREATE TABLE "{stage_name}" ({col_defs})')
                        if rows:
                            bind_rows = [
                                [None if (value := _duckdb_bind_value(row.get(c))) is None else str(value) for c in cols]
                                for row in rows
                            ]
                            frame = pd.DataFrame(bind_rows, columns=cols).astype(object)
                            _insert_registered_frame(conn, stage_name, frame)
                        actual_types = {c: "VARCHAR" for c in cols}
                else:
                    conn.execute(f'CREATE TABLE "{stage_name}" (value VARCHAR)')
                columns_meta, profiles_out = _table_column_metadata(table, actual_types)
                staged.append({
                    "stage_name": stage_name,
                    "final_name": final_name,
                    "table": table,
                    "rows": rows,
                    "cols": cols,
                    "columns_meta": columns_meta,
                    "profiles_out": profiles_out,
                })

            existing_descriptors: list[dict[str, Any]] = []
            existing_table_names: set[str] = set()
            try:
                existing_rows = conn.execute(
                    """
                    SELECT table_name, sheet_name, row_count, columns_json, profiles_json
                    FROM tabular_files
                    WHERE dataset_id = ? AND file_id <> ?
                    """,
                    (effective_dataset_id, file_id),
                ).fetchall()
            except Exception:
                existing_rows = []
            for tname, sheet, row_count, columns_json, profiles_json in existing_rows:
                if not tname:
                    continue
                existing_table_names.add(str(tname).lower())
                columns = decode_table_columns({
                    "columns_json": columns_json,
                    "profiles_json": profiles_json,
                })
                existing_descriptors.append({
                    "table_name": str(tname),
                    "sheet_name": str(sheet or ""),
                    "row_count": int(row_count or 0),
                    "columns": columns,
                })
            new_descriptors: list[dict[str, Any]] = []
            for item in staged:
                table = item["table"]
                columns_for_rel: dict[str, Any] = {}
                for c, meta in item["columns_meta"].items():
                    prof = item["profiles_out"].get(c) or {}
                    columns_for_rel[c] = {**meta, **prof}
                new_descriptors.append({
                    "table_name": item["final_name"],
                    "sheet_name": str(table["sheet_name"]),
                    "row_count": int(table.get("row_count", len(item["rows"]))),
                    "columns": columns_for_rel,
                })
            relationships = infer_relationships(
                dataset_id=effective_dataset_id,
                descriptors=existing_descriptors + new_descriptors,
                existing_table_names=existing_table_names,
            )
            new_names = {item["final_name"] for item in staged}

            conn.execute("BEGIN TRANSACTION")
            try:
                all_removed_names = old_names | new_names
                for tname in old_names:
                    safe = str(tname).replace('"', '""')
                    conn.execute(f'DROP TABLE IF EXISTS "{safe}"')
                for item in staged:
                    final_safe = item["final_name"].replace('"', '""')
                    conn.execute(f'DROP TABLE IF EXISTS "{final_safe}"')
                    stage_safe = item["stage_name"].replace('"', '""')
                    conn.execute(f'ALTER TABLE "{stage_safe}" RENAME TO "{final_safe}"')

                conn.execute("DELETE FROM tabular_files WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM tabular_rows WHERE file_id = ?", (file_id,))
                for tname in all_removed_names:
                    conn.execute(
                        "DELETE FROM tabular_relationships WHERE lower(from_table)=lower(?) OR lower(to_table)=lower(?)",
                        (tname, tname),
                    )
                for item in staged:
                    table = item["table"]
                    rows = item["rows"]
                    cols = item["cols"]
                    sheet_name = str(table["sheet_name"])
                    original_columns = table.get("original_columns") or {c: c for c in cols}
                    page_number = int(table.get("page_number") or 0)
                    page_end = int(table.get("page_end") or page_number)
                    table_index = int(table.get("table_index") or 0)
                    bbox_raw = table.get("bbox_json")
                    bbox_json = bbox_raw if isinstance(bbox_raw, str) else json_dumps(bbox_raw or [])
                    conn.execute(
                        """
                        INSERT INTO tabular_files(
                            file_id, file_path, sheet_name, row_count, column_headers_json,
                            table_name, dataset_id, dataset_root, folder_id, content_hash,
                            extractor_version, columns_json, profiles_json,
                            source_kind, extraction_method, page_number, page_end, table_index,
                            bbox_json, context_text, row_labels_json
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            int(file_id),
                            file_path,
                            sheet_name,
                            int(table.get("row_count", len(rows))),
                            json_dumps(original_columns),
                            item["final_name"],
                            effective_dataset_id,
                            effective_root,
                            int(folder_id) if folder_id is not None else None,
                            str(content_hash or ""),
                            str(extractor_version or ""),
                            json_dumps(item["columns_meta"]),
                            json_dumps(item["profiles_out"]),
                            str(table.get("source_kind") or "native"),
                            str(table.get("extraction_method") or "native"),
                            page_number,
                            page_end,
                            table_index,
                            bbox_json,
                            str(table.get("context_text") or ""),
                            json_dumps(table.get("row_labels") or []),
                        ),
                    )
                    if rows:
                        row_frame = pd.DataFrame(
                            [(int(file_id), sheet_name, i, json_dumps(row)) for i, row in enumerate(rows)],
                            columns=["file_id", "sheet_name", "row_index", "row_json"],
                        )
                        _insert_registered_frame(conn, "tabular_rows", row_frame)
                for edge in relationships:
                    conn.execute(
                        """
                        INSERT INTO tabular_relationships(
                            dataset_id, from_table, from_column, to_table, to_column, confidence, reason
                        ) VALUES (?,?,?,?,?,?,?)
                        """,
                        (
                            edge["dataset_id"],
                            edge["from_table"],
                            edge["from_column"],
                            edge["to_table"],
                            edge["to_column"],
                            float(edge.get("confidence") or 0.0),
                            str(edge.get("reason") or ""),
                        ),
                    )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        except Exception:
            for item in staged:
                try:
                    conn.execute(f'DROP TABLE IF EXISTS "{item["stage_name"]}"')
                except Exception:
                    pass
            raise


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _parse_embedded_archives(parse_result, *, parent_virtual_path: str, registry: ParserRegistry):
    # Recursively parse extracted archive files into additional blocks/tables.
    from backend.ingestion.parsers.base import ParseBlock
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
                watched_roots: list[str] | None = None, embedder=None, vlm_captioner=None, folder_id: int | None = None,
                chunk_batcher: ChunkWriteBatcher | None = None, reason: str = "", progress_cb=None) -> dict[str, Any]:
    return index_file(path, sqlite_path=sqlite_path, lancedb_dir=lancedb_dir, duckdb_path=duckdb_path, watched_roots=watched_roots, embedder=embedder, vlm_captioner=vlm_captioner, folder_id=folder_id, chunk_batcher=chunk_batcher, reason=reason, progress_cb=progress_cb)


def index_file(path: str | Path, *, sqlite_path: Path | None = None, lancedb_dir: Path | None = None, duckdb_path: Path | None = None,
               watched_roots: list[str] | None = None, embedder=None, vlm_captioner=None, folder_id: int | None = None,
               file_size_bytes: int | None = None, mtime_epoch: float | None = None, file_hash: str | None = None, reason: str = "",
               chunk_batcher: ChunkWriteBatcher | None = None, progress_cb=None) -> dict[str, Any]:
    def _report(progress: float, stage: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(max(0.0, min(1.0, float(progress))), stage)
        except Exception:
            pass

    path_str = normalize_windows_path(path)
    p = Path(path_str)
    if is_ignored_file(p):
        return {"status": "ignored", "path": path_str}
    if not p.exists() or not p.is_file():
        return {"status": "missing", "path": path_str}

    wait_for_file_readable(p)
    stat = p.stat()
    _report(0.01, "Preparing file")
    if file_hash:
        _report(0.10, "Checking file")
    else:
        def _hash_progress(done: int, total: int) -> None:
            fraction = (done / total) if total > 0 else 1.0
            _report(0.02 + 0.08 * fraction, "Reading file")

        file_hash = sha256_file(p, progress_cb=_hash_progress)
    file_type = _file_type_from_path(p.name)
    watched_roots = watched_roots or []
    folder_tag = _folder_tag_for(path_str, watched_roots)
    dataset_root = dataset_root_for_file(path_str)
    dataset_id = dataset_id_for_root(dataset_root)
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
        same_extractor = bool(existing) and str(existing.get("extractor_version") or "") == EXTRACTOR_VERSION
        if existing and existing.get("sha256") == file_hash and existing.get("ingestion_status") == "indexed" and same_embedding and same_extractor and reason not in ("modified", "rescan"):
            update_file_scan_state(conn, int(existing["file_id"]), mtime_epoch=mtime_epoch, file_size_bytes=file_size_bytes, last_scanned_at=_utc_now(), status="synced")
            _report(1.0, "Up to date")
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
            extractor_version=EXTRACTOR_VERSION,
            commit=True,
        )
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
            _report(0.12, "Reading document")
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
        else:
            _report(0.12, "Loading extracted text")
        _report(0.38, "Building chunks")
        blocks = list(parse_result.blocks)
        tables = list(parse_result.tables)
        if tables and all(str(t.get("source_kind") or "") == "document_extracted" for t in tables):
            dataset_root = dataset_root_for_document(path_str)
            dataset_id = dataset_id_for_root(dataset_root)
        warnings = [parse_result.warning] if parse_result.warning else []
        if (parse_result.metadata or {}).get("extracted_files"):
            if registry is None:
                registry = get_parser_registry(resolved_captioner)
            b2, t2, w2 = _parse_embedded_archives(parse_result, parent_virtual_path=p.name, registry=registry)
            blocks, tables = b2, tables + t2
            warnings.extend(w2)

        # Derive all chunks/entities (including embeddings) before touching existing
        # derived stores so parse or embedding failures leave old data intact.
        def _embedding_progress(done: int, total: int) -> None:
            fraction = (done / total) if total > 0 else 1.0
            stage = f"Embedding {done} of {total}" if total else "Embedding text"
            _report(0.42 + 0.48 * fraction, stage)

        drafts, entities = chunk_parse_blocks(
            file_id=file_id,
            file_path=path_str,
            folder_tag=folder_tag,
            file_type=file_type,
            blocks=blocks,
            embedder=effective_embedder,
            embed=True,
            effective_date=modified_at[:10],
            embedding_progress_cb=_embedding_progress,
        )
        _report(0.90, "Saving results")

        # DuckDB replacement is staged and transactional inside _store_tabular_in_duckdb.
        if tables:
            _report(0.92, "Saving table data")
            try:
                _store_tabular_in_duckdb(
                    duckdb_path=duckdb_path,
                    file_id=file_id,
                    file_path=path_str,
                    tables=tables,
                    dataset_id=dataset_id,
                    dataset_root=dataset_root,
                    folder_id=folder_id,
                    content_hash=file_hash,
                    extractor_version=EXTRACTOR_VERSION,
                )
            except Exception as e:
                logger.warning("Table data could not be stored for %s and was skipped: %s", path_str, e)
                warnings.append(f"Table data could not be stored and was skipped: {e}")
        elif existing is not None:
            _delete_duckdb_rows_for_file(duckdb_path, file_id)

        # LanceDB: upsert new chunk rows first, then delete stale rows for this file.
        _report(0.95, "Saving search index")
        if chunk_batcher is not None:
            if existing is not None and not drafts:
                chunk_batcher.stage_delete(file_id)
            chunk_batcher.stage_drafts(drafts)
        else:
            replace_chunks_for_file(file_id, drafts, lancedb_dir)
        _report(0.98, "Finishing up")

        warning_text = "; ".join([w for w in warnings if w]) or None
        status = "warning" if warning_text else "indexed"
        # SQLite commit last: entity links and the final inventory status share one transaction.
        delete_entity_links_for_file(conn, file_id, commit=False)
        if entities:
            insert_entity_links(conn, file_id, entities, commit=False)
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
            extractor_version=EXTRACTOR_VERSION,
            commit=False,
        )
        conn.commit()
        _report(1.0, "Done")
        return {"status": status, "file_id": file_id, "path": path_str, "chunks": len(drafts), "tables": len(tables), "warning": warning_text, "action": reason or "indexed"}
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.exception("Ingestion failed for %s: %s", path_str, e)
        # best-effort mark failure
        try:
            existing = get_file_by_path(conn, path_str)
            if existing:
                upsert_file_inventory(conn, path=path_str, sha256=existing.get("sha256"), file_type=existing.get("file_type") or _file_type_from_path(path_str), modified_at=existing.get("modified_at"), ingestion_status="error", error_message=str(e), ocr_confidence=existing.get("ocr_confidence"), folder_tag=existing.get("folder_tag") or "", file_name=p.name, file_size_bytes=file_size_bytes, mtime_epoch=mtime_epoch, chunk_count=existing.get("chunk_count"), status="error", last_scanned_at=_utc_now(), folder_id=folder_id)
            else:
                upsert_file_inventory(conn, path=path_str, sha256=file_hash if 'file_hash' in locals() else None, file_type=_file_type_from_path(path_str), modified_at=modified_at if 'modified_at' in locals() else None, ingestion_status="error", error_message=str(e), ocr_confidence=None, folder_tag=folder_tag if 'folder_tag' in locals() else "", file_name=p.name, file_size_bytes=file_size_bytes, mtime_epoch=mtime_epoch, chunk_count=0, status="error", last_scanned_at=_utc_now(), folder_id=folder_id)
        except Exception:
            logger.warning("Failed to record ingestion error state for %s", path_str, exc_info=True)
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
