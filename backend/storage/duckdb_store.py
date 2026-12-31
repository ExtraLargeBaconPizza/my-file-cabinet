from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import duckdb

from backend.config import DUCKDB_PATH

DUCKDB_LOCK = threading.RLock()


def get_duckdb_connection(db_path: Path = DUCKDB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    return conn


@contextmanager
def open_duckdb(db_path: Path | None = None, *, read_only: bool = False) -> Iterator[Any]:
    target = Path(db_path) if db_path else DUCKDB_PATH
    with DUCKDB_LOCK:
        conn = duckdb.connect(str(target), read_only=True) if read_only else get_duckdb_connection(target)
        try:
            yield conn
        finally:
            conn.close()


def ensure_duckdb_schema(conn) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tabular_files (
            file_id BIGINT,
            file_path TEXT,
            sheet_name TEXT,
            row_count BIGINT,
            column_headers_json TEXT,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    for col, ddl in [
        ("column_headers_json", "column_headers_json TEXT"),
        ("table_name", "table_name TEXT"),
        ("dataset_id", "dataset_id TEXT"),
        ("dataset_root", "dataset_root TEXT"),
        ("folder_id", "folder_id BIGINT"),
        ("content_hash", "content_hash TEXT"),
        ("extractor_version", "extractor_version TEXT"),
        ("columns_json", "columns_json TEXT"),
        ("profiles_json", "profiles_json TEXT"),
        ("catalog_version", "catalog_version INTEGER DEFAULT 0"),
        ("source_kind", "source_kind TEXT"),
        ("extraction_method", "extraction_method TEXT"),
        ("page_number", "page_number BIGINT"),
        ("page_end", "page_end BIGINT"),
        ("table_index", "table_index INTEGER"),
        ("bbox_json", "bbox_json TEXT"),
        ("context_text", "context_text TEXT"),
        ("row_labels_json", "row_labels_json TEXT"),
    ]:
        try:
            conn.execute(f"ALTER TABLE tabular_files ADD COLUMN IF NOT EXISTS {ddl}")
        except Exception:
            pass
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tabular_rows (
            file_id BIGINT,
            sheet_name TEXT,
            row_index BIGINT,
            row_json JSON
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tabular_relationships (
            dataset_id TEXT,
            from_table TEXT,
            from_column TEXT,
            to_table TEXT,
            to_column TEXT,
            confidence DOUBLE,
            reason TEXT
        )
        """
    )
    try:
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tabular_relationships_dataset ON tabular_relationships(dataset_id)"
        )
    except Exception:
        pass


def init_duckdb(db_path: Path = DUCKDB_PATH) -> None:
    with open_duckdb(db_path) as conn:
        ensure_duckdb_schema(conn)
