from __future__ import annotations

import os
from pathlib import Path

from backend.ingestion import service
from backend.ingestion.reconciler import Reconciler
from backend.ingestion.sync import sync_folder
from backend.storage import sqlite_store


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[0.0] * 1024 for _ in texts]


def _setup_db(tmp_path: Path):
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        sqlite_store.add_watched_folder(conn, str(tmp_path / "docs"))
    finally:
        conn.close()
    return db


def _write(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_reconcile_skips_unchanged_without_chunking(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    _write(root / "a.txt", "hello world")
    db = _setup_db(tmp_path)
    ldb = tmp_path / "lancedb"
    ddb = tmp_path / "tab.duckdb"

    called = {"chunk": 0}
    real_chunk = service.chunk_parse_blocks

    def spy_chunk(*args, **kwargs):
        called["chunk"] += 1
        return real_chunk(*args, **kwargs)

    monkeypatch.setattr(service, "chunk_parse_blocks", spy_chunk)
    monkeypatch.setattr("backend.ingestion.indexer.LocalEmbedder", FakeEmbedder)

    s1 = sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)
    assert s1["added"] == 1
    assert called["chunk"] == 1

    called["chunk"] = 0
    s2 = sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)
    assert s2["unchanged"] == 1
    assert s2["changed"] == 0
    assert called["chunk"] == 0


def test_reconcile_modification_replaces_chunks(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    f = root / "a.txt"
    _write(f, "one one one")
    db = _setup_db(tmp_path)
    ldb = tmp_path / "lancedb"
    ddb = tmp_path / "tab.duckdb"
    monkeypatch.setattr("backend.ingestion.indexer.LocalEmbedder", FakeEmbedder)

    sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)
    conn = sqlite_store.get_connection(db)
    try:
        row = sqlite_store.get_file_by_path(conn, str(f.resolve()))
        fid = int(row["file_id"])
        old_chunk_count = int(row["chunk_count"])
    finally:
        conn.close()

    _write(f, "two " * 400)  # force different hash and likely different chunks
    s2 = sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)
    assert s2["updated"] == 1

    conn = sqlite_store.get_connection(db)
    try:
        row2 = sqlite_store.get_file_by_path(conn, str(f.resolve()))
        assert int(row2["file_id"]) == fid
        assert row2["status"] == "synced"
        assert int(row2["chunk_count"]) >= 1
    finally:
        conn.close()


def test_touch_only_updates_metadata_without_reembed(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    f = root / "a.txt"
    _write(f, "same content")
    db = _setup_db(tmp_path)
    ldb = tmp_path / "lancedb"
    ddb = tmp_path / "tab.duckdb"
    monkeypatch.setattr("backend.ingestion.indexer.LocalEmbedder", FakeEmbedder)
    sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)

    called = {"chunk": 0}
    real_chunk = service.chunk_parse_blocks
    def spy_chunk(*args, **kwargs):
        called["chunk"] += 1
        return real_chunk(*args, **kwargs)
    monkeypatch.setattr(service, "chunk_parse_blocks", spy_chunk)

    # touch timestamp only
    st = f.stat()
    os.utime(f, (st.st_atime + 10, st.st_mtime + 10))
    s2 = sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)
    assert s2["unchanged"] == 1
    assert s2["changed"] == 0
    assert called["chunk"] == 0

    conn = sqlite_store.get_connection(db)
    try:
        row = sqlite_store.get_file_by_path(conn, str(f.resolve()))
        assert float(row["mtime_epoch"]) == f.stat().st_mtime
        assert row["status"] == "synced"
    finally:
        conn.close()

    conn = sqlite_store.get_connection(db)
    try:
        row = sqlite_store.get_file_by_path(conn, str(f.resolve()))
        assert float(row["mtime_epoch"]) == f.stat().st_mtime
        assert row["status"] == "synced"
    finally:
        conn.close()


def test_deletion_purges_rows(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    f = root / "a.txt"
    _write(f, "bye")
    db = _setup_db(tmp_path)
    ldb = tmp_path / "lancedb"
    ddb = tmp_path / "tab.duckdb"
    monkeypatch.setattr("backend.ingestion.indexer.LocalEmbedder", FakeEmbedder)
    sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)

    f.unlink()
    s2 = sync_folder(str(root), sqlite_path=db, lancedb_dir=ldb, duckdb_path=ddb)
    assert s2["deleted"] == 1
    conn = sqlite_store.get_connection(db)
    try:
        row = sqlite_store.get_file_by_path(conn, str(f.resolve()))
        assert row is None
        files_rows = conn.execute("SELECT * FROM files").fetchall()
        assert len(files_rows) == 0
    finally:
        conn.close()


def test_reconciler_parallel_hashing_uses_multiple_workers(tmp_path, monkeypatch):
    from backend.ingestion.reconciler import Reconciler

    root = tmp_path / "docs"
    root.mkdir()
    for i in range(6):
        (root / f"doc_{i}.md").write_text(f"# Doc {i}\ncontent", encoding="utf-8")
    db = _setup_db(tmp_path)
    monkeypatch.setenv("BRIEFCASE_HASH_WORKERS", "4")
    import backend.ingestion.reconciler as rec_module

    real_sha = rec_module.sha256_file
    lock = __import__("threading").Lock()
    active = {"n": 0, "max": 0}

    def slow_sha(path, *args, **kwargs):
        with lock:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        __import__("time").sleep(0.05)
        try:
            return real_sha(path, *args, **kwargs)
        finally:
            with lock:
                active["n"] -= 1

    monkeypatch.setattr(rec_module, "sha256_file", slow_sha)
    result = Reconciler(sqlite_path=db).reconcile_folder(str(root))
    assert result.new == 6
    assert active["max"] >= 2


def test_reconciler_reindexes_when_embedding_version_changes(tmp_path):
    from backend.ingestion.reconciler import Reconciler
    from backend.ingestion.utils import sha256_file

    root = tmp_path / "docs"
    root.mkdir()
    f = root / "a.txt"
    f.write_text("same content", encoding="utf-8")
    db = _setup_db(tmp_path)
    folder_id = 1
    stat = f.stat()
    conn = sqlite_store.get_connection(db)
    try:
        sqlite_store.upsert_file_inventory(
            conn,
            path=str(f.resolve()),
            sha256=sha256_file(f),
            file_type="txt",
            modified_at="2026-01-01T00:00:00+00:00",
            ingestion_status="indexed",
            folder_tag="docs",
            file_name=f.name,
            file_size_bytes=int(stat.st_size),
            mtime_epoch=float(stat.st_mtime),
            status="synced",
            folder_id=folder_id,
            embedding_version="hash:v0",
        )
    finally:
        conn.close()
    result = Reconciler(sqlite_path=db).reconcile_folder(str(root))
    assert result.modified == 1
    action = [a for a in result.actions if a.action == "MODIFIED"][0]
    assert action.reason == "embedding_changed"


def test_reconciler_reindexes_when_extractor_version_changes(tmp_path):
    from backend.ingestion.embeddings import current_embedding_version
    from backend.ingestion.extraction_cache import EXTRACTOR_VERSION
    from backend.ingestion.reconciler import Reconciler
    from backend.ingestion.utils import sha256_file

    root = tmp_path / "docs"
    root.mkdir()
    f = root / "a.txt"
    f.write_text("same content", encoding="utf-8")
    db = _setup_db(tmp_path)
    stat = f.stat()
    conn = sqlite_store.get_connection(db)
    try:
        sqlite_store.upsert_file_inventory(
            conn,
            path=str(f.resolve()),
            sha256=sha256_file(f),
            file_type="txt",
            modified_at="2026-01-01T00:00:00+00:00",
            ingestion_status="indexed",
            folder_tag="docs",
            file_name=f.name,
            file_size_bytes=int(stat.st_size),
            mtime_epoch=float(stat.st_mtime),
            status="synced",
            folder_id=1,
            embedding_version=current_embedding_version(),
            extractor_version=EXTRACTOR_VERSION + "-old",
        )
    finally:
        conn.close()
    result = Reconciler(sqlite_path=db).reconcile_folder(str(root))
    assert result.modified == 1
    action = [a for a in result.actions if a.action == "MODIFIED"][0]
    assert action.reason == "extractor_changed"
