from __future__ import annotations

from pathlib import Path

from backend.storage.sqlite_store import init_sqlite, get_connection
from backend.storage.duckdb_store import init_duckdb, get_duckdb_connection
from backend.storage.lancedb_store import init_lancedb


def test_storage_initialization(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb_data"

    init_sqlite(sqlite_path)
    conn = get_connection(sqlite_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"watched_folders", "file_inventory", "entity_links", "app_settings", "chat_sessions", "chat_messages"}.issubset(tables)
    finally:
        conn.close()

    init_duckdb(duck_path)
    dconn = get_duckdb_connection(duck_path)
    try:
        rows = dconn.execute("SHOW TABLES").fetchall()
        names = {r[0] for r in rows}
        assert {"tabular_files", "tabular_rows"}.issubset(names)
    finally:
        dconn.close()

    db = init_lancedb(lance_dir)
    assert "chunks" in db.table_names()
