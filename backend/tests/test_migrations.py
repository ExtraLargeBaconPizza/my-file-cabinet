from __future__ import annotations

from pathlib import Path

import pytest

from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
from backend.storage.migrations import (
    Migration,
    MigrationError,
    apply_duckdb_migrations,
    apply_sqlite_migrations,
    run_duckdb_migrations,
    run_sqlite_migrations,
)
from backend.storage.sqlite_store import get_connection, init_sqlite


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
            "entity_links",
            "app_settings",
            "chat_sessions",
            "chat_messages",
            "ingestion_jobs",
            "extraction_cache",
        }.issubset(tables)
        assert "files" not in tables
        columns = {r[1] for r in conn.execute("PRAGMA table_info(file_inventory)").fetchall()}
        assert {"file_name", "mtime_epoch", "chunk_count", "folder_id", "embedding_version", "extractor_version"}.issubset(columns)
        chat_columns = {r[1] for r in conn.execute("PRAGMA table_info(chat_messages)").fetchall()}
        assert "metadata_json" in chat_columns
        session_columns = {r[1] for r in conn.execute("PRAGMA table_info(chat_sessions)").fetchall()}
        assert "domain_profile" not in session_columns
        versions = [(r["store"], int(r["version"])) for r in conn.execute("SELECT store, version FROM schema_migrations").fetchall()]
        assert versions == [("sqlite", 1)]
    finally:
        conn.close()

    again = run_sqlite_migrations(db)
    assert again.applied == []
    assert again.current_version == 1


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
        assert "catalog_version" not in columns
        versions = [int(r[0]) for r in conn.execute("SELECT version FROM schema_migrations WHERE store='duckdb'").fetchall()]
        assert versions == [1]
    finally:
        conn.close()

    again = run_duckdb_migrations(db)
    assert again.applied == []
    assert again.current_version == 1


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


def test_init_helpers_create_current_schema(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    conn = get_connection(sqlite_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM app_settings WHERE key='onboarding_complete'").fetchone()[0] == 1
    finally:
        conn.close()
    dconn = get_duckdb_connection(duck_path)
    try:
        assert "tabular_files" in {r[0] for r in dconn.execute("SHOW TABLES").fetchall()}
    finally:
        dconn.close()
