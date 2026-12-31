from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import duckdb

from backend.config import DUCKDB_PATH

# Process-wide lock: DuckDB permits a single writer per database file, so all
# app connections (ingestion swaps and chat SQL queries) serialize through it.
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
    from backend.storage.migrations import ensure_duckdb_baseline_schema

    ensure_duckdb_baseline_schema(conn)


def init_duckdb(db_path: Path = DUCKDB_PATH) -> None:
    from backend.storage.migrations import run_duckdb_migrations

    run_duckdb_migrations(db_path)
