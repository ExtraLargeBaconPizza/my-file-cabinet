from __future__ import annotations

from pathlib import Path

from backend.storage.sqlite_store import init_sqlite, get_connection, upsert_file_inventory
from backend.storage.duckdb_store import init_duckdb, get_duckdb_connection
from backend.storage.lancedb_store import ensure_chunks_indexes, init_lancedb, table_to_pandas, table_to_rows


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


def test_lancedb_exports_full_table_beyond_default_query_limit(tmp_path: Path):
    db = init_lancedb(tmp_path / "lancedb_data")
    table = db.open_table("chunks")
    rows = [
        {
            "chunk_id": f"{i}:0:abc",
            "file_id": i,
            "file_path": f"C:/docs/file{i}.txt",
            "folder_tag": "docs",
            "file_type": "txt",
            "page_number": 0,
            "bbox_json": "[]",
            "section_header": "",
            "effective_date": "",
            "entities_json": "[]",
            "text": f"chunk text {i}",
            "vector": [0.0] * 1024,
        }
        for i in range(1, 16)
    ]
    table.add(rows)

    assert len(table_to_rows(table)) == 15
    assert len(table_to_rows(table, columns=["chunk_id"])) == 15
    assert len(table_to_pandas(table)) == 15


def test_ensure_chunks_indexes_rebuilds_unhealthy_fts_index():
    class FakeFTSIndexTable:
        def __init__(self) -> None:
            self.rebuilt = 0

        def list_indices(self):
            return ["Index(FTS, columns=['text'], name='text_idx')"]

        def count_rows(self):
            return 5

        def search(self, *args, **kwargs):
            raise RuntimeError("stale fts index")

        def create_fts_index(self, *args, **kwargs):
            self.rebuilt += 1

    class FakeTable(FakeFTSIndexTable):
        pass

    table = FakeTable()
    ensure_chunks_indexes(table, build_vector=False)
    assert table.rebuilt == 1


def test_init_sqlite_cleans_orphan_files_rows(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    conn = get_connection(sqlite_path)
    try:
        conn.execute("INSERT INTO files(file_id, file_path) VALUES (?, ?)", (999, str(tmp_path / "orphan.txt")))
        conn.commit()
    finally:
        conn.close()

    init_sqlite(sqlite_path)

    conn = get_connection(sqlite_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0
    finally:
        conn.close()


def test_upsert_file_inventory_replaces_stale_files_path_row(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    note = tmp_path / "note.txt"
    note.write_text("hello", encoding="utf-8")
    path = str(note.resolve())

    conn = get_connection(sqlite_path)
    try:
        conn.execute("INSERT INTO files(file_id, file_path) VALUES (?, ?)", (999, path))
        conn.commit()

        file_id = upsert_file_inventory(
            conn,
            path=path,
            sha256="abc",
            file_type="txt",
            modified_at=None,
            ingestion_status="indexed",
            folder_tag="",
            commit=True,
        )
        rows = conn.execute("SELECT file_id, file_path FROM files").fetchall()
        assert [(int(r["file_id"]), r["file_path"]) for r in rows] == [(int(file_id), path)]
    finally:
        conn.close()
