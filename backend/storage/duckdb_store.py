from __future__ import annotations

from pathlib import Path

import duckdb

from backend.config import DUCKDB_PATH


def get_duckdb_connection(db_path: Path = DUCKDB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    return conn


def init_duckdb(db_path: Path = DUCKDB_PATH) -> None:
    conn = get_duckdb_connection(db_path)
    try:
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
    finally:
        conn.close()
