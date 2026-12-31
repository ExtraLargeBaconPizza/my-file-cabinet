from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Any

import lancedb
from lancedb.pydantic import LanceModel, Vector


from backend.config import LANCEDB_DIR

logger = logging.getLogger(__name__)

# Shared by every LanceDB writer (indexing, purge, startup repair, index rebuilds).
# Readers rely on LanceDB's snapshot semantics instead of taking this lock.
LANCEDB_WRITE_LOCK = threading.RLock()


EMBED_DIM = 1024  # supports up to 4B-class embedding models; smaller models pad/fit at runtime adapter layer


def table_to_arrow(table, columns: list[str] | None = None):
    """Export a full LanceDB table without the library's small default query limit."""
    try:
        lance_table = table.to_lance()
        return lance_table.to_table(columns=columns) if columns else lance_table.to_table()
    except Exception:
        return table.to_arrow()


def table_to_rows(table, columns: list[str] | None = None) -> list[dict[str, Any]]:
    return table_to_arrow(table, columns=columns).to_pylist()


def table_to_pandas(table, columns: list[str] | None = None):
    return table_to_arrow(table, columns=columns).to_pandas()


class ChunkRecord(LanceModel):
    chunk_id: str
    file_id: int
    file_path: str
    folder_tag: str = ""
    file_type: str = ""
    page_number: int = 0
    bbox_json: str = "[]"
    section_header: str = ""
    effective_date: str = ""
    entities_json: str = "[]"
    text: str
    vector: Vector(EMBED_DIM)  # type: ignore[valid-type]


def connect_lancedb(db_dir: Path = LANCEDB_DIR):
    db_dir.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(db_dir))


def _ensure_fts_index(table) -> None:
    # LanceDB 0.20 can use its native inverted index without the optional tantivy package.
    last_error: Exception | None = None
    for kwargs in ({"use_tantivy": False, "replace": True}, {"use_tantivy": True, "replace": True}, {"replace": True}):
        try:
            table.create_fts_index("text", **kwargs)
            return
        except Exception as exc:
            last_error = exc
            logger.debug("FTS index attempt failed (%s): %s", kwargs, exc)
    if last_error is not None:
        logger.warning("FTS index creation failed for all strategies: %s", last_error)


def _ensure_vector_index(table) -> None:
    try:
        if int(table.count_rows()) >= 5000:
            table.create_index(metric="cosine", vector_column_name="vector", replace=True)
    except Exception as exc:
        logger.warning("Vector index creation failed: %s", exc)


def _create_indexes(table) -> None:
    _ensure_fts_index(table)
    _ensure_vector_index(table)


def _fts_index_healthy(table) -> bool:
    try:
        if int(table.count_rows()) == 0:
            return True
        table.search("the", query_type="fts").limit(1).to_list()
        return True
    except Exception as exc:
        logger.debug("FTS index health probe failed: %s", exc)
        return False


def ensure_chunks_indexes(table=None, db_dir: Path | None = None, *, build_vector: bool = True, rebuild_fts: bool = False):
    with LANCEDB_WRITE_LOCK:
        if table is None:
            table = open_chunks_table(db_dir) if db_dir else open_chunks_table()
        try:
            indices = list(table.list_indices())
        except Exception as exc:
            logger.debug("Could not list chunk table indices: %s", exc)
            indices = []
        text_indexed = False
        vector_indexed = False
        for idx in indices:
            text = str(idx)
            if "FTS" in text or "text_idx" in text:
                text_indexed = True
            if "vector_idx" in text or "Ivf" in text or "vector" in text.lower():
                vector_indexed = True
        if rebuild_fts or not text_indexed or not _fts_index_healthy(table):
            logger.info("Rebuilding chunk text index (rebuild_fts=%s, text_indexed=%s)", rebuild_fts, text_indexed)
            _ensure_fts_index(table)
        if build_vector and not vector_indexed:
            _ensure_vector_index(table)
        return table


def init_lancedb(db_dir: Path = LANCEDB_DIR):
    with LANCEDB_WRITE_LOCK:
        db = connect_lancedb(db_dir)
        table_name = "chunks"
        if table_name in db.table_names():
            table = db.open_table(table_name)
            ensure_chunks_indexes(table, build_vector=False)
        else:
            table = db.create_table(table_name, schema=ChunkRecord, mode="overwrite")
            ensure_chunks_indexes(table, build_vector=False)
        return db


def recreate_chunks_table(db_dir: Path = LANCEDB_DIR):
    """Drop and rebuild the chunk table (used for one-time index format migrations)."""
    with LANCEDB_WRITE_LOCK:
        db = connect_lancedb(db_dir)
        try:
            db.drop_table("chunks")
        except Exception as exc:
            logger.debug("Chunk table drop during recreate failed (may not exist): %s", exc)
        try:
            shutil.rmtree(Path(db_dir) / "chunks.lance", ignore_errors=True)
        except Exception as exc:
            logger.debug("Chunk table directory removal failed: %s", exc)
        db = connect_lancedb(db_dir)
        table = db.create_table("chunks", schema=ChunkRecord, mode="overwrite")
        _create_indexes(table)
        return table


def _valid_inventory_ids(db_path: Path | None = None) -> set[int] | None:
    try:
        from backend.storage.sqlite_store import get_connection

        conn = get_connection(db_path) if db_path else get_connection()
        try:
            rows = conn.execute(
                "SELECT file_id FROM file_inventory WHERE ingestion_status IN ('indexed','warning')"
            ).fetchall()
            return {int(r["file_id"]) for r in rows}
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("Could not load inventory ids for chunk cleanup: %s", exc)
        return None


def _ensure_chunks_table_healthy_locked(db_dir: Path, sqlite_path: Path | None = None) -> bool:
    """Verify the chunks table is readable and drop stale derived chunks.

    Returns ``False`` when the table had to be recreated, which means callers
    should force a re-index of watched files.
    """
    db = connect_lancedb(db_dir)
    try:
        if "chunks" not in db.table_names():
            return True
        table = db.open_table("chunks")
        # Probe readability without relying on version-specific filter syntax.
        try:
            table.count_rows()
        except Exception:
            table.count_rows(filter="file_id >= 0")
    except Exception as exc:
        logger.warning("Chunks table unreadable; recreating: %s", exc)
        try:
            db.drop_table("chunks")
        except Exception as drop_exc:
            logger.debug("Chunk table drop during recovery failed: %s", drop_exc)
        shutil.rmtree(Path(db_dir) / "chunks.lance", ignore_errors=True)
        db = connect_lancedb(db_dir)
        table = db.create_table("chunks", schema=ChunkRecord, mode="overwrite")
        _create_indexes(table)
        return False

    try:
        valid_ids = _valid_inventory_ids() if sqlite_path is None else _valid_inventory_ids(sqlite_path)
        if valid_ids is not None:
            existing_rows = table.count_rows()
            if not existing_rows:
                return True
            id_column = table_to_arrow(table, columns=["file_id"])
            table_ids = {int(fid) for fid in id_column.column("file_id").to_pylist()}
            stale_ids = sorted(table_ids - valid_ids)
            if stale_ids:
                removed = 0
                for start in range(0, len(stale_ids), 200):
                    chunk = stale_ids[start:start + 200]
                    predicate = "file_id IN (" + ",".join(str(int(fid)) for fid in chunk) + ")"
                    try:
                        removed += int(table.count_rows(filter=predicate))
                    except Exception:
                        pass
                    table.delete(predicate)
                logger.info(
                    "Pruned %d stale chunk file ids (%d rows) from the chunk table",
                    len(stale_ids),
                    removed,
                )
    except Exception as exc:
        logger.warning("Chunk table stale-id cleanup failed: %s", exc)
    return True


def ensure_chunks_table_healthy(db_dir: Path = LANCEDB_DIR, *, sqlite_path: Path | None = None) -> bool:
    with LANCEDB_WRITE_LOCK:
        return _ensure_chunks_table_healthy_locked(db_dir, sqlite_path)


def open_chunks_table(db_dir: Path = LANCEDB_DIR):
    db = connect_lancedb(db_dir)
    if "chunks" not in db.table_names():
        with LANCEDB_WRITE_LOCK:
            db = connect_lancedb(db_dir)
            if "chunks" not in db.table_names():
                table = db.create_table("chunks", schema=ChunkRecord, mode="overwrite")
                _create_indexes(table)
                return table
    return db.open_table("chunks")
