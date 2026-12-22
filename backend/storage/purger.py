from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from backend.config import DUCKDB_PATH, LANCEDB_DIR, SQLITE_DB_PATH
from backend.ingestion.indexer import delete_chunks_for_files
from backend.storage.duckdb_store import DUCKDB_LOCK, get_duckdb_connection
from backend.storage.sqlite_store import get_connection


def canonical_path(path: str | Path) -> str:
    raw = str(path)
    if raw.startswith("\\\\?\\"):
        raw = raw[4:]
    try:
        p = Path(raw)
        try:
            p = p.resolve()
        except Exception:
            p = p.absolute()
        return os.path.normcase(str(p))
    except Exception:
        return os.path.normcase(raw)


def path_is_within(file_path: str | Path, folder_path: str | Path) -> bool:
    fp = canonical_path(file_path)
    fr = canonical_path(folder_path).rstrip("\\/")
    if not fr:
        return False
    if fp == fr:
        return True
    return fp.startswith(fr + os.sep)


def _purge_duckdb_tables(duckdb_path: Path | None, file_ids: list[int]) -> list[str]:
    path = duckdb_path or DUCKDB_PATH
    dropped: list[str] = []
    ids = {int(fid) for fid in file_ids}
    with DUCKDB_LOCK:
        conn = get_duckdb_connection(path)
        try:
            try:
                existing = [str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()]
            except Exception:
                existing = []
            existing_set = set(existing)
            if ids:
                for tname in existing:
                    if not tname.startswith("tbl_"):
                        continue
                    rest = tname[4:]
                    fid_part = rest.split("_", 1)[0]
                    if fid_part.isdigit() and int(fid_part) in ids:
                        safe = tname.replace('"', '""')
                        conn.execute(f'DROP TABLE IF EXISTS "{safe}"')
                        dropped.append(tname)
                        if "tabular_relationships" in existing_set:
                            conn.execute(
                                "DELETE FROM tabular_relationships WHERE lower(from_table)=lower(?) OR lower(to_table)=lower(?)",
                                (tname, tname),
                            )
                if "tabular_rows" in existing_set:
                    for fid in ids:
                        conn.execute("DELETE FROM tabular_rows WHERE file_id = ?", (fid,))
                if "tabular_files" in existing_set:
                    for fid in ids:
                        conn.execute("DELETE FROM tabular_files WHERE file_id = ?", (fid,))
        finally:
            conn.close()
    return dropped


def _delete_sqlite_rows(conn, file_ids: list[int], folder_id: int) -> None:
    bulk = [int(fid) for fid in file_ids]
    batch_size = 400
    for start in range(0, len(bulk), batch_size):
        batch = bulk[start : start + batch_size]
        placeholders = ",".join("?" for _ in batch)
        conn.execute(f"DELETE FROM entity_links WHERE source_file_id IN ({placeholders})", batch)
        conn.execute(f"UPDATE entity_links SET target_file_id = NULL WHERE target_file_id IN ({placeholders})", batch)
        conn.execute(f"DELETE FROM files WHERE file_id IN ({placeholders})", batch)
        conn.execute(f"DELETE FROM file_inventory WHERE file_id IN ({placeholders})", batch)
        try:
            conn.execute(f"DELETE FROM document_sections WHERE file_id IN ({placeholders})", batch)
            conn.execute(f"DELETE FROM document_summaries WHERE file_id IN ({placeholders})", batch)
        except Exception:
            pass
    conn.execute("DELETE FROM watched_folders WHERE id = ?", (int(folder_id),))


def purge_folder(
    folder_id: int,
    *,
    sqlite_path: Path | None = None,
    lancedb_dir: Path | None = None,
    duckdb_path: Path | None = None,
    watcher: Any | None = None,
) -> dict[str, Any]:
    """Stop watching a folder and cascade-delete all of its indexed records.

    Derived data in LanceDB and DuckDB is removed first while SQLite is still
    untouched. The SQLite rows and watched folder entry are then deleted in a
    single transaction. If a derived-store operation fails, the SQLite
    transaction is rolled back and the method raises without leaving a broken
    folder entry behind.
    """
    db_path = sqlite_path or SQLITE_DB_PATH
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM watched_folders WHERE id = ?", (int(folder_id),)).fetchone()
        if not row:
            return {
                "ok": True,
                "status": "not_found",
                "folder_id": int(folder_id),
                "removed_files": 0,
                "removed_chunks": 0,
                "dropped_tables": [],
            }
        folder = dict(row)
        folder_path = str(folder.get("path") or "")

        if watcher is not None:
            stop_watch = getattr(watcher, "unwatch_path", None) or getattr(watcher, "stop_watching", None)
            if callable(stop_watch):
                try:
                    stop_watch(folder_path)
                except Exception:
                    pass

        file_rows = conn.execute("SELECT file_id, path FROM file_inventory").fetchall()
        file_ids = [
            int(r["file_id"])
            for r in file_rows
            if path_is_within(str(r["path"]), folder_path)
        ]

        # Remove derived rows/tables while SQLite still holds the source rows.
        removed_chunks = delete_chunks_for_files(
            file_ids,
            lancedb_dir if lancedb_dir is not None else LANCEDB_DIR,
            file_path_prefix=folder_path,
        )
        dropped_tables = _purge_duckdb_tables(
            duckdb_path if duckdb_path is not None else DUCKDB_PATH,
            file_ids,
        )

        try:
            _delete_sqlite_rows(conn, file_ids, int(folder_id))
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        return {
            "ok": True,
            "status": "deleted",
            "folder_id": int(folder_id),
            "path": folder_path,
            "removed_files": len(file_ids),
            "removed_chunks": int(removed_chunks),
            "dropped_tables": dropped_tables,
        }
    finally:
        conn.close()
