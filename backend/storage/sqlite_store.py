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


def init_sqlite(db_path: Path = SQLITE_DB_PATH) -> None:
    from backend.storage.migrations import run_sqlite_migrations

    run_sqlite_migrations(db_path)
    conn = get_connection(db_path)
    try:
        now = _utc_now()
        defaults: dict[str, Any] = {
            "model_source_dir": None,
            "user_profile": "",
            "onboarding_complete": False,
        }
        for key, value in defaults.items():
            conn.execute(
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


def upsert_file_inventory(conn: sqlite3.Connection, *, path: str, sha256: str | None, file_type: str, modified_at: str | None,
                          ingestion_status: str, error_message: str | None = None, ocr_confidence: float | None = None, folder_tag: str = "",
                          file_name: str | None = None, file_size_bytes: int | None = None, mtime_epoch: float | None = None,
                          chunk_count: int | None = None, status: str | None = None, last_scanned_at: str | None = None,
                          folder_id: int | None = None, embedding_version: str | None = None,
                          extractor_version: str | None = None, commit: bool = True) -> int:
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
                folder_id=COALESCE(?, folder_id), embedding_version=COALESCE(?, embedding_version),
                extractor_version=COALESCE(?, extractor_version), updated_at=?
            WHERE file_id=?
            """,
            (sha256, file_type, modified_at, ingestion_status, error_message, ocr_confidence, folder_tag,
             file_name or Path(path).name, file_size_bytes, mtime_epoch, chunk_count, status, last_scanned_at,
             folder_id, embedding_version, extractor_version, now, file_id),
        )
    else:
        cur.execute(
            """
            INSERT INTO file_inventory(
                path, sha256, file_type, modified_at, ingestion_status, error_message, ocr_confidence, folder_tag,
                file_name, file_size_bytes, mtime_epoch, chunk_count, status, last_scanned_at, folder_id, embedding_version,
                extractor_version, created_at, updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                path, sha256, file_type, modified_at, ingestion_status, error_message, ocr_confidence, folder_tag,
                file_name or Path(path).name, file_size_bytes, mtime_epoch, int(chunk_count or 0),
                status or ("synced" if ingestion_status in ("indexed", "warning") else ingestion_status),
                last_scanned_at, folder_id, embedding_version, extractor_version, now, now,
            ),
        )
        file_id = int(cur.lastrowid)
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
    if commit:
        conn.commit()


def delete_file_inventory(conn: sqlite3.Connection, file_id: int) -> None:
    conn.execute("DELETE FROM file_inventory WHERE file_id = ?", (file_id,))
    conn.commit()


def delete_entity_links_for_file(conn: sqlite3.Connection, file_id: int, *, commit: bool = True) -> None:
    conn.execute("DELETE FROM entity_links WHERE source_file_id = ?", (file_id,))
    if commit:
        conn.commit()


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


def create_chat_session(conn: sqlite3.Connection, *, title: str = "New chat") -> dict[str, Any]:
    now = _utc_now()
    cur = conn.execute(
        "INSERT INTO chat_sessions(title, created_at, updated_at) VALUES(?,?,?)",
        (title, now, now),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM chat_sessions WHERE id=?", (int(cur.lastrowid),)).fetchone()
    return dict(row)


def get_or_create_chat_session(conn: sqlite3.Connection, session_id: int | None) -> dict[str, Any]:
    if session_id is not None:
        row = conn.execute("SELECT * FROM chat_sessions WHERE id=?", (int(session_id),)).fetchone()
        if row:
            return dict(row)
    return create_chat_session(conn, title="New chat")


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


def list_recent_chat_messages(conn: sqlite3.Connection, session_id: int, limit: int = 8) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM chat_messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (int(session_id), max(1, int(limit))),
    ).fetchall()
    return [dict(r) for r in reversed(rows)]


def _slim_citations(citations: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    # Persist citation IDs/metadata only (no bulky raw chunk text)
    slim_citations = []
    for c in (citations or []):
        slim_citations.append({k: c.get(k) for k in ("file_id", "file_path", "page_number", "chunk_id", "section_header", "score") if k in c})
    return slim_citations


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
    slim_citations = _slim_citations(citations)
    metadata_json = json.dumps(metadata, ensure_ascii=False, default=str) if metadata else "{}"
    cur = conn.execute(
        "INSERT INTO chat_messages(session_id, role, content, citations_json, metadata_json, created_at) VALUES(?,?,?,?,?,?)",
        (int(session_id), role, content, json.dumps(slim_citations), metadata_json, now),
    )
    conn.execute("UPDATE chat_sessions SET updated_at=? WHERE id=?", (now, int(session_id)))
    conn.commit()
    row = conn.execute("SELECT * FROM chat_messages WHERE id=?", (int(cur.lastrowid),)).fetchone()
    return dict(row)


def get_chat_message(conn: sqlite3.Connection, message_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM chat_messages WHERE id=?", (int(message_id),)).fetchone()
    return dict(row) if row else None


def get_chat_turn_pair_ids(
    conn: sqlite3.Connection,
    session_id: int,
    assistant_message_id: int,
) -> set[int]:
    row = conn.execute(
        "SELECT id, role FROM chat_messages WHERE id=? AND session_id=?",
        (int(assistant_message_id), int(session_id)),
    ).fetchone()
    if not row or str(row["role"]) != "assistant":
        return set()
    ids = {int(row["id"])}
    user_row = conn.execute(
        "SELECT id FROM chat_messages WHERE session_id=? AND role='user' AND id<? ORDER BY id DESC LIMIT 1",
        (int(session_id), int(assistant_message_id)),
    ).fetchone()
    if user_row:
        ids.add(int(user_row["id"]))
    return ids


def replace_chat_turn(
    conn: sqlite3.Connection,
    *,
    session_id: int,
    assistant_message_id: int,
    user_message: str,
    assistant_message: str,
    citations: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    row = conn.execute(
        "SELECT id, role FROM chat_messages WHERE id=? AND session_id=?",
        (int(assistant_message_id), int(session_id)),
    ).fetchone()
    if not row or str(row["role"]) != "assistant":
        return False
    user_row = conn.execute(
        "SELECT id FROM chat_messages WHERE session_id=? AND role='user' AND id<? ORDER BY id DESC LIMIT 1",
        (int(session_id), int(assistant_message_id)),
    ).fetchone()
    if user_row:
        conn.execute(
            "UPDATE chat_messages SET content=? WHERE id=?",
            (user_message, int(user_row["id"])),
        )
    conn.execute(
        "UPDATE chat_messages SET content=?, citations_json=?, metadata_json=? WHERE id=?",
        (
            assistant_message,
            json.dumps(_slim_citations(citations)),
            json.dumps(metadata, ensure_ascii=False, default=str) if metadata else "{}",
            int(assistant_message_id),
        ),
    )
    conn.execute("UPDATE chat_sessions SET updated_at=? WHERE id=?", (_utc_now(), int(session_id)))
    conn.commit()
    return True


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


def update_assistant_message_metadata(
    conn: sqlite3.Connection,
    message_id: int,
    metadata: dict[str, Any],
) -> bool:
    row = conn.execute(
        "SELECT id FROM chat_messages WHERE id=? AND role='assistant'",
        (int(message_id),),
    ).fetchone()
    if not row:
        return False
    conn.execute(
        "UPDATE chat_messages SET metadata_json=? WHERE id=?",
        (json.dumps(metadata, ensure_ascii=False, default=str), int(message_id)),
    )
    conn.commit()
    return True


def last_assistant_message_id(conn: sqlite3.Connection, session_id: int) -> int | None:
    row = conn.execute(
        "SELECT id FROM chat_messages WHERE session_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",
        (int(session_id),),
    ).fetchone()
    return int(row["id"]) if row else None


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
