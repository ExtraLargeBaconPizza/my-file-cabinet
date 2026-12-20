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


def init_duckdb(db_path: Path = DUCKDB_PATH) -> None:
    with open_duckdb(db_path) as conn:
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
        try:
            conn.execute("ALTER TABLE tabular_files ADD COLUMN IF NOT EXISTS column_headers_json TEXT")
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
