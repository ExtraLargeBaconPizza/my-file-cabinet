from __future__ import annotations

import sqlite3
from pathlib import Path

import duckdb
import pytest

from backend.ingestion.indexer import ChunkDraft, upsert_chunks_to_lancedb
from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
from backend.storage.lancedb_store import init_lancedb, open_chunks_table
from backend.storage.migrations import (
    LancedbMigration,
    Migration,
    MigrationError,
    apply_duckdb_migrations,
    apply_sqlite_migrations,
    run_duckdb_migrations,
    run_lancedb_migrations,
    run_sqlite_migrations,
)
from backend.storage.sqlite_store import get_connection, get_setting, init_sqlite


def _draft(chunk_id: str, file_id: int = 1, text: str = "text") -> ChunkDraft:
    return ChunkDraft(chunk_id, file_id, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", text, [0.0] * 1024)


def test_sqlite_fresh_database_migrates_and_rerun_is_idempotent(tmp_path: Path):
    db = tmp_path / "state.db"
    report = run_sqlite_migrations(db)
    assert report.applied == [1]
    assert report.current_version == 1

    conn = get_connection(db)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {
            "schema_migrations",
            "watched_folders",
            "file_inventory",
            "files",
            "entity_links",
            "app_settings",
            "chat_sessions",
            "chat_messages",
            "ingestion_jobs",
            "extraction_cache",
        }.issubset(tables)
        columns = {r[1] for r in conn.execute("PRAGMA table_info(file_inventory)").fetchall()}
        assert {"file_name", "mtime_epoch", "chunk_count", "folder_id", "embedding_version", "extractor_version"}.issubset(columns)
        chat_columns = {r[1] for r in conn.execute("PRAGMA table_info(chat_messages)").fetchall()}
        assert "metadata_json" in chat_columns
        versions = [(r["store"], int(r["version"])) for r in conn.execute("SELECT store, version FROM schema_migrations").fetchall()]
        assert versions == [("sqlite", 1)]
    finally:
        conn.close()

    again = run_sqlite_migrations(db)
    assert again.applied == []
    assert again.current_version == 1


def test_sqlite_legacy_database_upgrades_without_data_loss(tmp_path: Path):
    db = tmp_path / "state.db"
    raw = sqlite3.connect(str(db))
    raw.execute(
        """
        CREATE TABLE file_inventory (
            file_id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            sha256 TEXT,
            file_type TEXT,
            modified_at TEXT,
            ingestion_status TEXT NOT NULL DEFAULT 'pending',
            error_message TEXT,
            ocr_confidence REAL,
            folder_tag TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    raw.execute(
        "INSERT INTO file_inventory(path, ingestion_status, created_at, updated_at) VALUES ('C:/docs/a.txt', 'indexed', 't', 't')"
    )
    raw.commit()
    raw.close()

    init_sqlite(db)

    conn = get_connection(db)
    try:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(file_inventory)").fetchall()}
        assert {"file_name", "folder_id", "embedding_version", "extractor_version"}.issubset(columns)
        row = conn.execute("SELECT path, ingestion_status FROM file_inventory").fetchone()
        assert (row["path"], row["ingestion_status"]) == ("C:/docs/a.txt", "indexed")
        assert conn.execute("SELECT version FROM schema_migrations WHERE store='sqlite'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM app_settings WHERE key='onboarding_complete'").fetchone()[0] == 1
    finally:
        conn.close()


def test_sqlite_migration_failure_rolls_back_and_retries(tmp_path: Path):
    db = tmp_path / "state.db"
    conn = get_connection(db)
    try:
        def v1(c):
            c.execute("CREATE TABLE t1(id INTEGER)")

        def v2_broken(c):
            c.execute("CREATE TABLE t2(id INTEGER)")
            raise RuntimeError("sqlite boom")

        def v3(c):
            c.execute("CREATE TABLE t3(id INTEGER)")

        with pytest.raises(MigrationError) as exc_info:
            apply_sqlite_migrations(conn, [Migration(1, "one", v1), Migration(2, "two", v2_broken), Migration(3, "three", v3)])
        assert exc_info.value.version == 2
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "t1" in tables
        assert "t2" not in tables
        assert "t3" not in tables
        versions = [int(r[0]) for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert versions == [1]

        def v2(c):
            c.execute("CREATE TABLE t2(id INTEGER)")

        applied = apply_sqlite_migrations(conn, [Migration(1, "one", v1), Migration(2, "two", v2), Migration(3, "three", v3)])
        assert applied == [2, 3]
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"t1", "t2", "t3"}.issubset(tables)
    finally:
        conn.close()


def test_duckdb_fresh_database_migrates_and_rerun_is_idempotent(tmp_path: Path):
    db = tmp_path / "tabular.duckdb"
    report = run_duckdb_migrations(db)
    assert report.applied == [1]
    assert report.current_version == 1

    conn = get_duckdb_connection(db)
    try:
        names = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        assert {"tabular_files", "tabular_rows", "tabular_relationships", "schema_migrations"}.issubset(names)
        columns = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'tabular_files'"
            ).fetchall()
        }
        assert {"table_name", "dataset_id", "page_number", "row_labels_json"}.issubset(columns)
        versions = [int(r[0]) for r in conn.execute("SELECT version FROM schema_migrations WHERE store='duckdb'").fetchall()]
        assert versions == [1]
    finally:
        conn.close()

    again = run_duckdb_migrations(db)
    assert again.applied == []
    assert again.current_version == 1


def test_duckdb_legacy_database_upgrades_without_data_loss(tmp_path: Path):
    db = tmp_path / "tabular.duckdb"
    raw = duckdb.connect(str(db))
    raw.execute(
        """
        CREATE TABLE tabular_files (
            file_id BIGINT,
            file_path TEXT,
            sheet_name TEXT,
            row_count BIGINT,
            column_headers_json TEXT,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    raw.execute(
        "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count) VALUES (1, 'C:/a.csv', 'sheet', 3)"
    )
    raw.close()

    init_duckdb(db)

    conn = get_duckdb_connection(db)
    try:
        row = conn.execute("SELECT file_id, file_path, row_count FROM tabular_files").fetchone()
        assert tuple(row) == (1, "C:/a.csv", 3)
        columns = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'tabular_files'"
            ).fetchall()
        }
        assert {"table_name", "dataset_id", "extractor_version", "context_text"}.issubset(columns)
        versions = [int(r[0]) for r in conn.execute("SELECT version FROM schema_migrations WHERE store='duckdb'").fetchall()]
        assert versions == [1]
    finally:
        conn.close()


def test_duckdb_migration_failure_rolls_back_and_retries(tmp_path: Path):
    db = tmp_path / "tabular.duckdb"
    conn = get_duckdb_connection(db)
    try:
        def one(c):
            c.execute("CREATE TABLE d1(id INTEGER)")

        def two_broken(c):
            c.execute("CREATE TABLE d2(id INTEGER)")
            raise RuntimeError("duck boom")

        def three(c):
            c.execute("CREATE TABLE d3(id INTEGER)")

        with pytest.raises(MigrationError) as exc_info:
            apply_duckdb_migrations(conn, [Migration(1, "one", one), Migration(2, "two", two_broken), Migration(3, "three", three)])
        assert exc_info.value.version == 2
        names = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        assert "d1" in names
        assert "d2" not in names
        assert "d3" not in names
        versions = [int(r[0]) for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert versions == [1]

        def two(c):
            c.execute("CREATE TABLE d2(id INTEGER)")

        applied = apply_duckdb_migrations(conn, [Migration(1, "one", one), Migration(2, "two", two), Migration(3, "three", three)])
        assert applied == [2, 3]
        names = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        assert {"d1", "d2", "d3"}.issubset(names)
    finally:
        conn.close()


def test_lancedb_migration_stamps_once_and_preserves_current_chunks(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)

    first = run_lancedb_migrations(lance_dir, sqlite_path)
    assert first.applied == [1]
    assert first.current_version == 1

    conn = get_connection(sqlite_path)
    try:
        assert get_setting(conn, "chunk_format_version") == 2
        assert conn.execute("SELECT COUNT(*) FROM schema_migrations WHERE store='lancedb'").fetchone()[0] == 1
    finally:
        conn.close()

    upsert_chunks_to_lancedb([_draft("1:0:keep", text="keep")], lance_dir)
    second = run_lancedb_migrations(lance_dir, sqlite_path)
    assert second.applied == []
    assert second.current_version == 1
    rows = open_chunks_table(lance_dir).to_arrow().to_pylist()
    assert [r["chunk_id"] for r in rows] == ["1:0:keep"]


def test_lancedb_legacy_chunk_format_recreates_table_and_resets_inventory(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    conn = get_connection(sqlite_path)
    try:
        conn.execute(
            "INSERT INTO file_inventory(path, ingestion_status, created_at, updated_at) VALUES ('C:/docs/a.md', 'indexed', 't', 't')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO app_settings(key, value_json, updated_at) VALUES ('chunk_format_version', '1', 't')"
        )
        conn.commit()
    finally:
        conn.close()
    init_lancedb(lance_dir)
    upsert_chunks_to_lancedb([_draft("1:0:old", text="old")], lance_dir)

    report = run_lancedb_migrations(lance_dir, sqlite_path)
    assert report.applied == [1]
    assert open_chunks_table(lance_dir).count_rows() == 0
    conn = get_connection(sqlite_path)
    try:
        assert get_setting(conn, "chunk_format_version") == 2
        status = conn.execute("SELECT ingestion_status FROM file_inventory WHERE path='C:/docs/a.md'").fetchone()[0]
        assert status == "pending"
    finally:
        conn.close()


def test_lancedb_migration_failure_is_not_stamped(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)

    def boom(db_dir: Path, state_path: Path) -> None:
        raise RuntimeError("lance boom")

    with pytest.raises(MigrationError) as exc_info:
        run_lancedb_migrations(tmp_path / "lancedb", sqlite_path, migrations=[LancedbMigration(1, "boom", boom)])
    assert exc_info.value.store == "lancedb"
    conn = get_connection(sqlite_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM schema_migrations WHERE store='lancedb'").fetchone()[0] == 0
    finally:
        conn.close()
