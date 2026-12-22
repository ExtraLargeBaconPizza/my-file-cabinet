from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import SQLITE_DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path = SQLITE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000;")
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def init_sqlite(db_path: Path = SQLITE_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS watched_folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL UNIQUE,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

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
            );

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
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                domain_profile TEXT NOT NULL DEFAULT 'general_business',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chat_session_summaries (
                session_id INTEGER PRIMARY KEY,
                summary_text TEXT NOT NULL,
                summarized_message_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            );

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
            );

            CREATE TABLE IF NOT EXISTS extraction_cache (
                cache_key TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                extractor_version TEXT NOT NULL,
                ocr_version TEXT NOT NULL,
                vlm_version TEXT NOT NULL,
                payload BLOB NOT NULL,
                created_at TEXT NOT NULL,
                last_used_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_sections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                content_hash TEXT NOT NULL DEFAULT '',
                section_index INTEGER NOT NULL,
                section_header TEXT NOT NULL DEFAULT '',
                page_start INTEGER NOT NULL DEFAULT 0,
                page_end INTEGER NOT NULL DEFAULT 0,
                chunk_start_ordinal INTEGER NOT NULL DEFAULT 0,
                chunk_end_ordinal INTEGER NOT NULL DEFAULT 0,
                chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                char_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(file_id, section_index)
            );

            CREATE TABLE IF NOT EXISTS document_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                content_hash TEXT NOT NULL DEFAULT '',
                section_index INTEGER NOT NULL,
                model_key TEXT NOT NULL DEFAULT '',
                section_header TEXT NOT NULL DEFAULT '',
                chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                summary_text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(file_id, section_index, model_key, content_hash)
            );

            CREATE INDEX IF NOT EXISTS idx_document_sections_file ON document_sections(file_id, section_index);
            CREATE INDEX IF NOT EXISTS idx_document_summaries_file ON document_summaries(file_id, model_key, content_hash);
            CREATE INDEX IF NOT EXISTS idx_file_inventory_status ON file_inventory(ingestion_status);
            CREATE INDEX IF NOT EXISTS idx_file_inventory_folder ON file_inventory(folder_tag);
            CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_state ON ingestion_jobs(state, priority, job_id);
            CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_folder ON ingestion_jobs(folder);
            CREATE INDEX IF NOT EXISTS idx_extraction_cache_last_used ON extraction_cache(last_used_at);
            CREATE INDEX IF NOT EXISTS idx_entity_links_value ON entity_links(entity_value);
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);
            """
        )
        # Reconciliation metadata (backward-compatible migration).
        for col, ddl in [
            ("file_name", "file_name TEXT"),
            ("file_size_bytes", "file_size_bytes INTEGER"),
            ("mtime_epoch", "mtime_epoch REAL"),
            ("chunk_count", "chunk_count INTEGER DEFAULT 0"),
            ("status", "status TEXT"),
            ("last_scanned_at", "last_scanned_at TEXT"),
            ("folder_id", "folder_id INTEGER"),
            ("embedding_version", "embedding_version TEXT"),
        ]:
            _ensure_column(conn, "file_inventory", col, ddl)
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
        conn.execute(
            "DELETE FROM files WHERE NOT EXISTS "
            "(SELECT 1 FROM file_inventory i WHERE i.file_id = files.file_id)"
        )
        conn.commit()

        now = _utc_now()
        defaults: dict[str, Any] = {
            "model_source_dir": None,
            "user_profile": "",
            "onboarding_complete": False,
        }
        for key, value in defaults.items():
            cur.execute(
                """
                INSERT INTO app_settings(key, value_json, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(key) DO NOTHING
                """,
                (key, json.dumps(value), now),
            )
        conn.commit()
    finally:
        conn.close()


def _sync_files_row(conn: sqlite3.Connection, file_id: int) -> None:
    row = conn.execute("SELECT * FROM file_inventory WHERE file_id=?", (int(file_id),)).fetchone()
    if not row:
        conn.execute("DELETE FROM files WHERE file_id=?", (int(file_id),))
        return
    d = dict(row)
    status = d.get("status") or ("synced" if d.get("ingestion_status") in ("indexed", "warning") else d.get("ingestion_status") or "synced")
    conn.execute(
        "DELETE FROM files WHERE file_path=? AND file_id<>?",
        (d.get("path"), int(d["file_id"])),
    )
    conn.execute(
        """
        INSERT INTO files(file_id, folder_id, file_path, file_name, file_type, file_size_bytes, mtime_epoch, sha256, chunk_count, status, last_scanned_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(file_id) DO UPDATE SET
            folder_id=excluded.folder_id,
            file_path=excluded.file_path,
            file_name=excluded.file_name,
            file_type=excluded.file_type,
            file_size_bytes=excluded.file_size_bytes,
            mtime_epoch=excluded.mtime_epoch,
            sha256=excluded.sha256,
            chunk_count=excluded.chunk_count,
            status=excluded.status,
            last_scanned_at=excluded.last_scanned_at
        """,
        (
            int(d["file_id"]),
            d.get("folder_id"),
            d.get("path"),
            d.get("file_name") or Path(str(d.get("path") or "")).name,
            d.get("file_type"),
            d.get("file_size_bytes"),
            d.get("mtime_epoch"),
            d.get("sha256"),
            int(d.get("chunk_count") or 0),
            status,
            d.get("last_scanned_at"),
        ),
    )


def upsert_file_inventory(conn: sqlite3.Connection, *, path: str, sha256: str | None, file_type: str, modified_at: str | None,
                          ingestion_status: str, error_message: str | None = None, ocr_confidence: float | None = None, folder_tag: str = "",
                          file_name: str | None = None, file_size_bytes: int | None = None, mtime_epoch: float | None = None,
                          chunk_count: int | None = None, status: str | None = None, last_scanned_at: str | None = None,
                          folder_id: int | None = None, embedding_version: str | None = None, commit: bool = True) -> int:
    now = _utc_now()
    cur = conn.cursor()
    cur.execute("SELECT * FROM file_inventory WHERE path = ?", (path,))
    row = cur.fetchone()
    if row:
        existing = dict(row)
        file_id = int(existing["file_id"])
        cur.execute(
            """
            UPDATE file_inventory
            SET sha256=?, file_type=?, modified_at=?, ingestion_status=?, error_message=?, ocr_confidence=?, folder_tag=?,
                file_name=COALESCE(?, file_name), file_size_bytes=COALESCE(?, file_size_bytes), mtime_epoch=COALESCE(?, mtime_epoch),
                chunk_count=COALESCE(?, chunk_count), status=COALESCE(?, status), last_scanned_at=COALESCE(?, last_scanned_at),
                folder_id=COALESCE(?, folder_id), embedding_version=COALESCE(?, embedding_version), updated_at=?
            WHERE file_id=?
            """,
            (sha256, file_type, modified_at, ingestion_status, error_message, ocr_confidence, folder_tag,
             file_name or Path(path).name, file_size_bytes, mtime_epoch, chunk_count, status, last_scanned_at, folder_id, embedding_version, now, file_id),
        )
    else:
        cur.execute(
            """
            INSERT INTO file_inventory(
                path, sha256, file_type, modified_at, ingestion_status, error_message, ocr_confidence, folder_tag,
                file_name, file_size_bytes, mtime_epoch, chunk_count, status, last_scanned_at, folder_id, embedding_version, created_at, updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                path, sha256, file_type, modified_at, ingestion_status, error_message, ocr_confidence, folder_tag,
                file_name or Path(path).name, file_size_bytes, mtime_epoch, int(chunk_count or 0),
                status or ("synced" if ingestion_status in ("indexed", "warning") else ingestion_status),
                last_scanned_at, folder_id, embedding_version, now, now,
            ),
        )
        file_id = int(cur.lastrowid)
    _sync_files_row(conn, file_id)
    if commit:
        conn.commit()
    return file_id


def get_file_by_path(conn: sqlite3.Connection, path: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM file_inventory WHERE path = ?", (path,)).fetchone()
    return dict(row) if row else None


def update_file_scan_state(conn: sqlite3.Connection, file_id: int, *, mtime_epoch: float | None = None, file_size_bytes: int | None = None,
                            last_scanned_at: str | None = None, status: str | None = None, chunk_count: int | None = None,
                            commit: bool = True) -> None:
    conn.execute(
        """
        UPDATE file_inventory
        SET mtime_epoch=COALESCE(?, mtime_epoch),
            file_size_bytes=COALESCE(?, file_size_bytes),
            last_scanned_at=COALESCE(?, last_scanned_at),
            status=COALESCE(?, status),
            chunk_count=COALESCE(?, chunk_count),
            updated_at=?
        WHERE file_id=?
        """,
        (mtime_epoch, file_size_bytes, last_scanned_at, status, chunk_count, _utc_now(), int(file_id)),
    )
    _sync_files_row(conn, int(file_id))
    if commit:
        conn.commit()


def list_inventory_for_folder(conn: sqlite3.Connection, folder_path: str) -> list[dict[str, Any]]:
    from backend.storage.purger import canonical_path, path_is_within

    folder_norm = canonical_path(folder_path)
    rows = conn.execute("SELECT * FROM file_inventory").fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        if str(d.get("folder_tag") or "").strip() == Path(folder_path).name or path_is_within(str(d.get("path") or ""), folder_norm):
            out.append(d)
    return out


def delete_file_inventory(conn: sqlite3.Connection, file_id: int) -> None:
    conn.execute("DELETE FROM file_inventory WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM files WHERE file_id = ?", (file_id,))
    try:
        delete_document_hierarchy(conn, int(file_id), commit=False)
    except Exception:
        pass
    conn.commit()


def delete_entity_links_for_file(conn: sqlite3.Connection, file_id: int, *, commit: bool = True) -> None:
    conn.execute("DELETE FROM entity_links WHERE source_file_id = ?", (file_id,))
    if commit:
        conn.commit()


def replace_document_sections(
    conn: sqlite3.Connection,
    file_id: int,
    *,
    content_hash: str,
    sections: list[dict[str, Any]],
    commit: bool = False,
) -> None:
    conn.execute("DELETE FROM document_sections WHERE file_id = ?", (int(file_id),))
    conn.execute("DELETE FROM document_summaries WHERE file_id = ?", (int(file_id),))
    now = _utc_now()
    for sec in sections:
        conn.execute(
            """
            INSERT INTO document_sections(
                file_id, content_hash, section_index, section_header, page_start, page_end,
                chunk_start_ordinal, chunk_end_ordinal, chunk_ids_json, char_count, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                int(file_id),
                str(content_hash or ""),
                int(sec.get("section_index", 0)),
                str(sec.get("section_header") or ""),
                int(sec.get("page_start") or 0),
                int(sec.get("page_end") or 0),
                int(sec.get("chunk_start_ordinal") or 0),
                int(sec.get("chunk_end_ordinal") or 0),
                json.dumps(list(sec.get("chunk_ids") or []), ensure_ascii=False),
                int(sec.get("char_count") or 0),
                now,
            ),
        )
    if commit:
        conn.commit()


def delete_document_hierarchy(conn: sqlite3.Connection, file_id: int, *, commit: bool = True) -> None:
    conn.execute("DELETE FROM document_sections WHERE file_id = ?", (int(file_id),))
    conn.execute("DELETE FROM document_summaries WHERE file_id = ?", (int(file_id),))
    if commit:
        conn.commit()


def list_document_sections(conn: sqlite3.Connection, file_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM document_sections WHERE file_id = ? ORDER BY section_index",
        (int(file_id),),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["chunk_ids"] = json.loads(item.get("chunk_ids_json") or "[]")
        except Exception:
            item["chunk_ids"] = []
        out.append(item)
    return out


def get_cached_section_summary(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    content_hash: str,
    model_key: str,
    section_index: int,
) -> str | None:
    row = conn.execute(
        """
        SELECT summary_text FROM document_summaries
        WHERE file_id = ? AND content_hash = ? AND model_key = ? AND section_index = ?
        """,
        (int(file_id), str(content_hash or ""), str(model_key or ""), int(section_index)),
    ).fetchone()
    return str(row["summary_text"]) if row and row["summary_text"] else None


def store_section_summary(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    content_hash: str,
    model_key: str,
    section_index: int,
    section_header: str,
    chunk_ids: list[str],
    summary_text: str,
    commit: bool = True,
) -> None:
    if not str(summary_text or "").strip():
        return
    now = _utc_now()
    conn.execute(
        """
        INSERT INTO document_summaries(
            file_id, content_hash, section_index, model_key, section_header,
            chunk_ids_json, summary_text, created_at, updated_at
        ) VALUES (?,?,?,?,?,?,?,?,?)
        ON CONFLICT(file_id, section_index, model_key, content_hash) DO UPDATE SET
            section_header=excluded.section_header,
            chunk_ids_json=excluded.chunk_ids_json,
            summary_text=excluded.summary_text,
            updated_at=excluded.updated_at
        """,
        (
            int(file_id), str(content_hash or ""), int(section_index), str(model_key or ""),
            str(section_header or ""), json.dumps(list(chunk_ids or []), ensure_ascii=False),
            str(summary_text).strip(), now, now,
        ),
    )
    if commit:
        conn.commit()


def list_pending_summary_sections(
    conn: sqlite3.Connection,
    *,
    model_key: str,
    min_chars: int = 1200,
    limit: int = 12,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT s.* FROM document_sections s
        LEFT JOIN document_summaries d
          ON d.file_id = s.file_id
         AND d.section_index = s.section_index
         AND d.content_hash = s.content_hash
         AND d.model_key = ?
        WHERE d.id IS NULL AND s.char_count >= ?
        ORDER BY s.file_id, s.section_index
        LIMIT ?
        """,
        (str(model_key or ""), int(min_chars), int(limit)),
    ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        try:
            item["chunk_ids"] = json.loads(item.get("chunk_ids_json") or "[]")
        except Exception:
            item["chunk_ids"] = []
        out.append(item)
    return out


def insert_entity_links(conn: sqlite3.Connection, file_id: int, entities: list[dict[str, Any]], *, commit: bool = True) -> None:
    if not entities:
        return
    now = _utc_now()
    for e in entities:
        conn.execute(
            """
            INSERT INTO entity_links(source_file_id, target_file_id, source_chunk_id, entity_type, entity_value, confidence, metadata_json, created_at)
            VALUES(?,?,?,?,?,?,?,?)
            """,
            (file_id, e.get("target_file_id"), e.get("source_chunk_id"), e["entity_type"], e["entity_value"], e.get("confidence"), json.dumps(e.get("metadata", {})), now),
        )
    if commit:
        conn.commit()


def reset_inventory_for_reindex(db_path: Path = SQLITE_DB_PATH) -> int:
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM entity_links")
        cur = conn.execute("UPDATE file_inventory SET ingestion_status='pending', error_message=NULL, ocr_confidence=NULL")
        conn.commit()
        return int(cur.rowcount or 0)
    finally:
        conn.close()


def list_watched_folders(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM watched_folders ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def add_watched_folder(conn: sqlite3.Connection, path: str) -> dict[str, Any]:
    now = _utc_now()
    conn.execute(
        "INSERT OR IGNORE INTO watched_folders(path, enabled, created_at, updated_at) VALUES(?,1,?,?)",
        (path, now, now),
    )
    conn.execute("UPDATE watched_folders SET enabled=1, updated_at=? WHERE path=?", (now, path))
    conn.commit()
    row = conn.execute("SELECT * FROM watched_folders WHERE path=?", (path,)).fetchone()
    return dict(row)


def remove_watched_folder(conn: sqlite3.Connection, folder_id: int) -> None:
    conn.execute("DELETE FROM watched_folders WHERE id=?", (folder_id,))
    conn.commit()


def get_setting(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value_json FROM app_settings WHERE key=?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value_json"])
    except Exception:
        return default


def set_setting(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT INTO app_settings(key, value_json, updated_at) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
        (key, json.dumps(value), _utc_now()),
    )
    conn.commit()


def create_chat_session(conn: sqlite3.Connection, *, title: str = "New chat", domain_profile: str = "general_business") -> dict[str, Any]:
    now = _utc_now()
    cur = conn.execute(
        "INSERT INTO chat_sessions(title, domain_profile, created_at, updated_at) VALUES(?,?,?,?)",
        (title, domain_profile, now, now),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM chat_sessions WHERE id=?", (int(cur.lastrowid),)).fetchone()
    return dict(row)


def get_or_create_chat_session(conn: sqlite3.Connection, session_id: int | None, *, domain_profile: str) -> dict[str, Any]:
    if session_id is not None:
        row = conn.execute("SELECT * FROM chat_sessions WHERE id=?", (int(session_id),)).fetchone()
        if row:
            return dict(row)
    return create_chat_session(conn, title="New chat", domain_profile=domain_profile)


def get_chat_session(conn: sqlite3.Connection, session_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM chat_sessions WHERE id=?", (int(session_id),)).fetchone()
    return dict(row) if row else None


def list_chat_sessions(conn: sqlite3.Connection, limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM chat_sessions ORDER BY updated_at DESC, id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [dict(r) for r in rows]


def update_chat_session_title(conn: sqlite3.Connection, session_id: int, title: str) -> None:
    conn.execute(
        "UPDATE chat_sessions SET title=?, updated_at=? WHERE id=?",
        (title, _utc_now(), int(session_id)),
    )
    conn.commit()


def delete_chat_session(conn: sqlite3.Connection, session_id: int) -> bool:
    cur = conn.execute("DELETE FROM chat_sessions WHERE id=?", (int(session_id),))
    conn.commit()
    return cur.rowcount > 0


def list_chat_messages(conn: sqlite3.Connection, session_id: int, limit: int | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM chat_messages WHERE session_id=? ORDER BY id ASC"
    params: list[Any] = [int(session_id)]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def add_chat_message(
    conn: sqlite3.Connection,
    *,
    session_id: int,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = _utc_now()
    # Persist citation IDs/metadata only (no bulky raw chunk text)
    slim_citations = []
    for c in (citations or []):
        slim_citations.append({k: c.get(k) for k in ("file_id", "file_path", "page_number", "chunk_id", "section_header", "score") if k in c})
    metadata_json = json.dumps(metadata, ensure_ascii=False, default=str) if metadata else "{}"
    cur = conn.execute(
        "INSERT INTO chat_messages(session_id, role, content, citations_json, metadata_json, created_at) VALUES(?,?,?,?,?,?)",
        (int(session_id), role, content, json.dumps(slim_citations), metadata_json, now),
    )
    conn.execute("UPDATE chat_sessions SET updated_at=? WHERE id=?", (now, int(session_id)))
    conn.commit()
    row = conn.execute("SELECT * FROM chat_messages WHERE id=?", (int(cur.lastrowid),)).fetchone()
    return dict(row)


def update_last_assistant_message_metadata(
    conn: sqlite3.Connection,
    session_id: int,
    metadata: dict[str, Any],
) -> bool:
    row = conn.execute(
        "SELECT id FROM chat_messages WHERE session_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",
        (int(session_id),),
    ).fetchone()
    if not row:
        return False
    conn.execute(
        "UPDATE chat_messages SET metadata_json=? WHERE id=?",
        (json.dumps(metadata, ensure_ascii=False, default=str), int(row["id"])),
    )
    conn.commit()
    return True


def get_chat_session_summary(conn: sqlite3.Connection, session_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM chat_session_summaries WHERE session_id=?", (int(session_id),)).fetchone()
    return dict(row) if row else None


def upsert_chat_session_summary(conn: sqlite3.Connection, *, session_id: int, summary_text: str, summarized_message_count: int) -> None:
    conn.execute(
        "INSERT INTO chat_session_summaries(session_id, summary_text, summarized_message_count, updated_at) VALUES(?,?,?,?) "
        "ON CONFLICT(session_id) DO UPDATE SET summary_text=excluded.summary_text, summarized_message_count=excluded.summarized_message_count, updated_at=excluded.updated_at",
        (int(session_id), summary_text, int(summarized_message_count), _utc_now()),
    )
    conn.commit()
