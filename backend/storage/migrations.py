from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.config import DUCKDB_PATH, LANCEDB_DIR, SQLITE_DB_PATH

logger = logging.getLogger(__name__)

SQLITE_STORE = "sqlite"
DUCKDB_STORE = "duckdb"
LANCEDB_STORE = "lancedb"

MIGRATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    store TEXT NOT NULL,
    version INTEGER NOT NULL,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    PRIMARY KEY (store, version)
)
"""


class MigrationError(RuntimeError):
    def __init__(self, store: str, version: int, name: str, cause: Exception) -> None:
        self.store = store
        self.version = int(version)
        self.name = name
        self.cause = cause
        super().__init__(f"{store} migration {version} ({name}) failed: {cause}")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    apply: Callable[[Any], None]


@dataclass(frozen=True)
class LancedbMigration:
    version: int
    name: str
    apply: Callable[[Path, Path], None]


@dataclass
class MigrationReport:
    store: str
    applied: list[int] = field(default_factory=list)
    current_version: int = 0

    def __bool__(self) -> bool:
        return bool(self.applied)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_column(conn, table: str, column: str, ddl: str) -> None:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    columns = {str(row[1]) for row in rows}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def _sqlite_baseline_schema(conn) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS watched_folders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS file_inventory (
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
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS entity_links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file_id INTEGER,
            target_file_id INTEGER,
            source_chunk_id TEXT,
            entity_type TEXT NOT NULL,
            entity_value TEXT NOT NULL,
            confidence REAL,
            metadata_json TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(source_file_id) REFERENCES file_inventory(file_id) ON DELETE CASCADE,
            FOREIGN KEY(target_file_id) REFERENCES file_inventory(file_id) ON DELETE SET NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            domain_profile TEXT NOT NULL DEFAULT 'general_business',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_session_summaries (
            session_id INTEGER PRIMARY KEY,
            summary_text TEXT NOT NULL,
            summarized_message_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingestion_jobs (
            job_id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            action TEXT NOT NULL DEFAULT 'upsert',
            folder TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'queued',
            stage TEXT NOT NULL DEFAULT 'queued',
            priority INTEGER NOT NULL DEFAULT 0,
            attempts INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS extraction_cache (
            cache_key TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            extractor_version TEXT NOT NULL,
            ocr_version TEXT NOT NULL,
            vlm_version TEXT NOT NULL,
            payload BLOB NOT NULL,
            created_at TEXT NOT NULL,
            last_used_at TEXT NOT NULL
        )
        """
    )
    for statement in (
        "CREATE INDEX IF NOT EXISTS idx_file_inventory_status ON file_inventory(ingestion_status)",
        "CREATE INDEX IF NOT EXISTS idx_file_inventory_folder ON file_inventory(folder_tag)",
        "CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_state ON ingestion_jobs(state, priority, job_id)",
        "CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_folder ON ingestion_jobs(folder)",
        "CREATE INDEX IF NOT EXISTS idx_extraction_cache_last_used ON extraction_cache(last_used_at)",
        "CREATE INDEX IF NOT EXISTS idx_entity_links_value ON entity_links(entity_value)",
        "CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id)",
    ):
        conn.execute(statement)
    for column, ddl in (
        ("file_name", "file_name TEXT"),
        ("file_size_bytes", "file_size_bytes INTEGER"),
        ("mtime_epoch", "mtime_epoch REAL"),
        ("chunk_count", "chunk_count INTEGER DEFAULT 0"),
        ("status", "status TEXT"),
        ("last_scanned_at", "last_scanned_at TEXT"),
        ("folder_id", "folder_id INTEGER"),
        ("embedding_version", "embedding_version TEXT"),
        ("extractor_version", "extractor_version TEXT"),
    ):
        _ensure_column(conn, "file_inventory", column, ddl)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_file_inventory_folder_id ON file_inventory(folder_id)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
            file_id INTEGER PRIMARY KEY,
            folder_id INTEGER,
            file_path TEXT NOT NULL UNIQUE,
            file_name TEXT,
            file_type TEXT,
            file_size_bytes INTEGER,
            mtime_epoch REAL,
            sha256 TEXT,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'synced',
            last_scanned_at TEXT
        )
        """
    )
    _ensure_column(conn, "chat_messages", "metadata_json", "metadata_json TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_files_folder_id ON files(folder_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_files_status ON files(status)")


SQLITE_MIGRATIONS: list[Migration] = [
    Migration(1, "baseline_schema", _sqlite_baseline_schema),
]


def _sqlite_applied_versions(conn, store: str) -> set[int]:
    rows = conn.execute(
        "SELECT version FROM schema_migrations WHERE store = ?",
        (store,),
    ).fetchall()
    return {int(row[0]) for row in rows}


def _sqlite_current_version(conn, store: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) FROM schema_migrations WHERE store = ?",
        (store,),
    ).fetchone()
    return int(row[0] or 0) if row else 0


def apply_sqlite_migrations(conn, migrations: list[Migration], *, store: str = SQLITE_STORE) -> list[int]:
    conn.execute(MIGRATIONS_TABLE_SQL)
    conn.commit()
    applied = _sqlite_applied_versions(conn, store)
    newly_applied: list[int] = []
    seen_versions: set[int] = set()
    for migration in sorted(migrations, key=lambda item: item.version):
        if migration.version in seen_versions:
            raise ValueError(f"Duplicate migration version {migration.version} for {store}")
        seen_versions.add(migration.version)
        if migration.version in applied:
            continue
        try:
            conn.execute("BEGIN")
            migration.apply(conn)
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations(store, version, name, applied_at) VALUES(?,?,?,?)",
                (store, int(migration.version), migration.name, _utc_now()),
            )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            logger.exception("SQLite migration %s (%s) failed", migration.version, migration.name)
            raise MigrationError(store, migration.version, migration.name, exc) from exc
        newly_applied.append(int(migration.version))
    return newly_applied


def run_sqlite_migrations(db_path: Path | None = None, *, migrations: list[Migration] | None = None) -> MigrationReport:
    from backend.storage.sqlite_store import get_connection

    target = Path(db_path) if db_path else SQLITE_DB_PATH
    conn = get_connection(target)
    try:
        applied = apply_sqlite_migrations(conn, list(migrations or SQLITE_MIGRATIONS), store=SQLITE_STORE)
        current = _sqlite_current_version(conn, SQLITE_STORE)
    finally:
        conn.close()
    return MigrationReport(SQLITE_STORE, applied=applied, current_version=current)


# ---------------------------------------------------------------------------
# DuckDB
# ---------------------------------------------------------------------------

_DUCKDB_TABULAR_FILE_COLUMNS = [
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
]


def ensure_duckdb_baseline_schema(conn) -> None:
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
    for _column, ddl in _DUCKDB_TABULAR_FILE_COLUMNS:
        conn.execute(f"ALTER TABLE tabular_files ADD COLUMN IF NOT EXISTS {ddl}")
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
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tabular_relationships_dataset ON tabular_relationships(dataset_id)"
    )


def _duckdb_applied_versions(conn, store: str) -> set[int]:
    rows = conn.execute(
        "SELECT version FROM schema_migrations WHERE store = ?",
        [store],
    ).fetchall()
    return {int(row[0]) for row in rows}


def _duckdb_current_version(conn, store: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) FROM schema_migrations WHERE store = ?",
        [store],
    ).fetchone()
    return int(row[0] or 0) if row else 0


def apply_duckdb_migrations(conn, migrations: list[Migration], *, store: str = DUCKDB_STORE) -> list[int]:
    conn.execute(MIGRATIONS_TABLE_SQL)
    applied = _duckdb_applied_versions(conn, store)
    newly_applied: list[int] = []
    seen_versions: set[int] = set()
    for migration in sorted(migrations, key=lambda item: item.version):
        if migration.version in seen_versions:
            raise ValueError(f"Duplicate migration version {migration.version} for {store}")
        seen_versions.add(migration.version)
        if migration.version in applied:
            continue
        try:
            conn.execute("BEGIN TRANSACTION")
            migration.apply(conn)
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations(store, version, name, applied_at) VALUES(?,?,?,?)",
                [store, int(migration.version), migration.name, _utc_now()],
            )
            conn.execute("COMMIT")
        except Exception as exc:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            logger.exception("DuckDB migration %s (%s) failed", migration.version, migration.name)
            raise MigrationError(store, migration.version, migration.name, exc) from exc
        newly_applied.append(int(migration.version))
    return newly_applied


DUCKDB_MIGRATIONS: list[Migration] = [
    Migration(1, "baseline_schema", ensure_duckdb_baseline_schema),
]


def run_duckdb_migrations(db_path: Path | None = None, *, migrations: list[Migration] | None = None) -> MigrationReport:
    from backend.storage.duckdb_store import open_duckdb

    target = Path(db_path) if db_path else DUCKDB_PATH
    with open_duckdb(target) as conn:
        applied = apply_duckdb_migrations(conn, list(migrations or DUCKDB_MIGRATIONS), store=DUCKDB_STORE)
        current = _duckdb_current_version(conn, DUCKDB_STORE)
    return MigrationReport(DUCKDB_STORE, applied=applied, current_version=current)


# ---------------------------------------------------------------------------
# LanceDB (migration history stored in the SQLite state database)
# ---------------------------------------------------------------------------


def _lancedb_chunks_format_v2(db_dir: Path, sqlite_path: Path) -> None:
    from backend.storage.lancedb_store import init_lancedb, recreate_chunks_table
    from backend.storage.sqlite_store import get_connection, get_setting, reset_inventory_for_reindex, set_setting

    conn = get_connection(sqlite_path)
    try:
        chunk_version = int(get_setting(conn, "chunk_format_version", 1) or 1)
    finally:
        conn.close()
    if chunk_version < 2:
        logger.info("Upgrading LanceDB chunk format version %s -> 2; scheduling reindex", chunk_version)
        recreate_chunks_table(db_dir)
        reset_inventory_for_reindex(sqlite_path)
        conn = get_connection(sqlite_path)
        try:
            set_setting(conn, "chunk_format_version", 2)
        finally:
            conn.close()
    else:
        init_lancedb(db_dir)


LANCEDB_MIGRATIONS: list[LancedbMigration] = [
    LancedbMigration(1, "chunks_format_v2", _lancedb_chunks_format_v2),
]


def _ensure_sqlite_migration_table(sqlite_path: Path) -> set[int]:
    from backend.storage.sqlite_store import get_connection

    conn = get_connection(sqlite_path)
    try:
        conn.execute(MIGRATIONS_TABLE_SQL)
        conn.commit()
        return _sqlite_applied_versions(conn, LANCEDB_STORE)
    finally:
        conn.close()


def _record_lancedb_migration(sqlite_path: Path, migration: LancedbMigration) -> None:
    from backend.storage.sqlite_store import get_connection

    conn = get_connection(sqlite_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO schema_migrations(store, version, name, applied_at) VALUES(?,?,?,?)",
            (LANCEDB_STORE, int(migration.version), migration.name, _utc_now()),
        )
        conn.commit()
    finally:
        conn.close()


def run_lancedb_migrations(
    db_dir: Path | None = None,
    sqlite_path: Path | None = None,
    *,
    migrations: list[LancedbMigration] | None = None,
) -> MigrationReport:
    target_dir = Path(db_dir) if db_dir else LANCEDB_DIR
    target_sqlite = Path(sqlite_path) if sqlite_path else SQLITE_DB_PATH
    applied = _ensure_sqlite_migration_table(target_sqlite)
    newly_applied: list[int] = []
    seen_versions: set[int] = set()
    for migration in sorted(migrations or LANCEDB_MIGRATIONS, key=lambda item: item.version):
        if migration.version in seen_versions:
            raise ValueError(f"Duplicate migration version {migration.version} for {LANCEDB_STORE}")
        seen_versions.add(migration.version)
        if migration.version in applied:
            continue
        try:
            migration.apply(target_dir, target_sqlite)
            _record_lancedb_migration(target_sqlite, migration)
        except Exception as exc:
            logger.exception("LanceDB migration %s (%s) failed", migration.version, migration.name)
            raise MigrationError(LANCEDB_STORE, migration.version, migration.name, exc) from exc
        newly_applied.append(int(migration.version))
    current = max(applied | set(newly_applied), default=0)
    return MigrationReport(LANCEDB_STORE, applied=newly_applied, current_version=current)
