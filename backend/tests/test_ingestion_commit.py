from __future__ import annotations

from pathlib import Path

from backend.ingestion import indexer as indexer_module
from backend.ingestion import service as ingestion_service
from backend.ingestion.service import ingest_file
from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
from backend.storage.lancedb_store import init_lancedb, open_chunks_table
from backend.storage.sqlite_store import get_connection, init_sqlite


def _setup(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    root = tmp_path / "docs"
    root.mkdir()
    return sqlite_path, duck_path, lance_dir, root


def _chunk_rows(lance_dir: Path) -> list[dict]:
    return open_chunks_table(lance_dir).to_arrow().to_pylist()


def _entity_values(sqlite_path: Path, file_id: int) -> list[str]:
    conn = get_connection(sqlite_path)
    try:
        rows = conn.execute(
            "SELECT entity_value FROM entity_links WHERE source_file_id = ? ORDER BY entity_value",
            (int(file_id),),
        ).fetchall()
        return [str(row["entity_value"]) for row in rows]
    finally:
        conn.close()


def _inventory_status(sqlite_path: Path, file_id: int) -> str:
    conn = get_connection(sqlite_path)
    try:
        row = conn.execute("SELECT ingestion_status FROM file_inventory WHERE file_id = ?", (int(file_id),)).fetchone()
        return str(row["ingestion_status"])
    finally:
        conn.close()


def _table_rows(duck_path: Path, file_id: int) -> list[tuple]:
    conn = get_duckdb_connection(duck_path)
    try:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall() if str(r[0]).startswith(f"tbl_{file_id}_")]
        assert tables
        return conn.execute(f'SELECT vendor, amount FROM "{tables[0]}" ORDER BY vendor').fetchall()
    finally:
        conn.close()


def test_reindex_replaces_chunks_and_entities_without_duplicates(tmp_path: Path):
    sqlite_path, duck_path, lance_dir, root = _setup(tmp_path)
    md = root / "contact.md"
    md.write_text(
        "# Contact\nBilling email old@acme-example.com and phone 555-111-2222 for invoice INV-1001.",
        encoding="utf-8",
    )
    first = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    assert first["status"] == "indexed"
    file_id = int(first["file_id"])
    old_ids = {row["chunk_id"] for row in _chunk_rows(lance_dir)}
    assert old_ids
    old_entities = _entity_values(sqlite_path, file_id)
    assert "old@acme-example.com" in old_entities

    md.write_text(
        "# Contact Updated\nBilling email new@beta-example.com and phone 555-333-4444 for invoice INV-2002.",
        encoding="utf-8",
    )
    second = ingest_file(
        md,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        reason="modified",
    )
    assert second["status"] == "indexed"
    assert int(second["file_id"]) == file_id

    rows = _chunk_rows(lance_dir)
    assert len(rows) == len({row["chunk_id"] for row in rows})
    texts = " ".join(str(row["text"]) for row in rows)
    assert "INV-2002" in texts
    assert "INV-1001" not in texts
    assert all(int(row["file_id"]) == file_id for row in rows)
    new_entities = _entity_values(sqlite_path, file_id)
    assert "new@beta-example.com" in new_entities
    assert "old@acme-example.com" not in new_entities


def test_embedding_failure_preserves_old_chunks_entities_and_tables(tmp_path: Path, monkeypatch):
    sqlite_path, duck_path, lance_dir, root = _setup(tmp_path)
    md = root / "contact.md"
    md.write_text(
        "# Contact\nBilling email old@acme-example.com and phone 555-111-2222 for invoice INV-1001.",
        encoding="utf-8",
    )
    csv = root / "ledger.csv"
    csv.write_text("Vendor,Amount\nAcme,100\n", encoding="utf-8")
    first_md = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    first_csv = ingest_file(csv, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    md_id = int(first_md["file_id"])
    csv_id = int(first_csv["file_id"])
    old_rows = _chunk_rows(lance_dir)
    old_entities = _entity_values(sqlite_path, md_id)
    old_tables = _table_rows(duck_path, csv_id)

    md.write_text(
        "# Contact Updated\nBilling email new@beta-example.com and phone 555-333-4444 for invoice INV-2002.",
        encoding="utf-8",
    )
    csv.write_text("Vendor,Amount\nBeta,250\n", encoding="utf-8")
    with monkeypatch.context() as scoped:
        scoped.setattr(ingestion_service, "chunk_parse_blocks", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("embed boom")))
        failed_md = ingest_file(
            md,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(root)],
            reason="modified",
        )
        failed_csv = ingest_file(
            csv,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(root)],
            reason="modified",
        )
    for failed in (failed_md, failed_csv):
        assert failed["status"] == "error"
        assert "embed boom" in failed["error"]

    assert _inventory_status(sqlite_path, md_id) == "error"
    assert _inventory_status(sqlite_path, csv_id) == "error"
    assert _chunk_rows(lance_dir) == old_rows
    assert _entity_values(sqlite_path, md_id) == old_entities
    assert _table_rows(duck_path, csv_id) == old_tables

    retried_md = ingest_file(
        md,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        reason="modified",
    )
    retried_csv = ingest_file(
        csv,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        reason="modified",
    )
    assert retried_md["status"] == "indexed" and retried_csv["status"] == "indexed"
    rows = _chunk_rows(lance_dir)
    assert len(rows) == len({row["chunk_id"] for row in rows})
    assert "INV-2002" in " ".join(str(row["text"]) for row in rows)
    assert "old@acme-example.com" not in _entity_values(sqlite_path, md_id)
    assert _table_rows(duck_path, csv_id) == [("Beta", 250.0)]


def test_lancedb_write_failure_preserves_old_chunks(tmp_path: Path, monkeypatch):
    sqlite_path, duck_path, lance_dir, root = _setup(tmp_path)
    md = root / "note.md"
    md.write_text("# Note\nOld content invoice INV-1001 for old@acme-example.com.", encoding="utf-8")
    first = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    file_id = int(first["file_id"])
    old_rows = _chunk_rows(lance_dir)
    old_entities = _entity_values(sqlite_path, file_id)

    md.write_text("# Note\nNew content invoice INV-2002 for new@beta-example.com.", encoding="utf-8")
    with monkeypatch.context() as scoped:
        scoped.setattr(
            ingestion_service,
            "replace_chunks_for_file",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("lance write boom")),
        )
        failed = ingest_file(
            md,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(root)],
            reason="modified",
        )
    assert failed["status"] == "error"
    assert "lance write boom" in failed["error"]
    assert _inventory_status(sqlite_path, file_id) == "error"
    assert _chunk_rows(lance_dir) == old_rows
    assert _entity_values(sqlite_path, file_id) == old_entities

    retried = ingest_file(
        md,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        reason="modified",
    )
    assert retried["status"] == "indexed"
    rows = _chunk_rows(lance_dir)
    assert len(rows) == len({row["chunk_id"] for row in rows})
    texts = " ".join(str(row["text"]) for row in rows)
    assert "INV-2002" in texts and "INV-1001" not in texts


def test_sqlite_finalize_failure_rolls_back_and_retry_is_clean(tmp_path: Path, monkeypatch):
    sqlite_path, duck_path, lance_dir, root = _setup(tmp_path)
    md = root / "contact.md"
    md.write_text("# Contact\nOld inbox old@acme-example.com for INV-1001.", encoding="utf-8")
    first = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    file_id = int(first["file_id"])
    old_entities = _entity_values(sqlite_path, file_id)
    assert "old@acme-example.com" in old_entities

    md.write_text("# Contact\nNew inbox new@beta-example.com for INV-2002.", encoding="utf-8")
    real_upsert = ingestion_service.upsert_file_inventory

    def flaky_upsert(*args, **kwargs):
        if kwargs.get("ingestion_status") in {"indexed", "warning"}:
            raise RuntimeError("sqlite finalize boom")
        return real_upsert(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(ingestion_service, "upsert_file_inventory", flaky_upsert)
        failed = ingest_file(
            md,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(root)],
            reason="modified",
        )
    assert failed["status"] == "error"
    assert "sqlite finalize boom" in failed["error"]
    assert _inventory_status(sqlite_path, file_id) == "error"
    assert _entity_values(sqlite_path, file_id) == old_entities
    rows = _chunk_rows(lance_dir)
    assert "INV-2002" in " ".join(str(row["text"]) for row in rows)

    retried = ingest_file(
        md,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        reason="modified",
    )
    assert retried["status"] == "indexed"
    rows = _chunk_rows(lance_dir)
    assert len(rows) == len({row["chunk_id"] for row in rows})
    assert "new@beta-example.com" in _entity_values(sqlite_path, file_id)
    assert "old@acme-example.com" not in _entity_values(sqlite_path, file_id)


def test_chunk_batcher_failure_retains_replacements_for_retry(tmp_path: Path, monkeypatch):
    from backend.ingestion.indexer import ChunkDraft, ChunkWriteBatcher, upsert_chunks_to_lancedb
    from backend.storage.lancedb_store import init_lancedb

    lance_dir = tmp_path / "lancedb"
    init_lancedb(lance_dir)
    old = ChunkDraft("old-1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "old text", [0.0] * 1024)
    upsert_chunks_to_lancedb([old], lance_dir)

    batcher = ChunkWriteBatcher(lance_dir)
    batcher.stage_drafts([ChunkDraft("new-1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "new text", [0.0] * 1024)])
    real_replace = indexer_module.replace_chunks_for_files
    calls = {"count": 0}

    def flaky_replace(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("batch write boom")
        return real_replace(*args, **kwargs)

    monkeypatch.setattr(indexer_module, "replace_chunks_for_files", flaky_replace)
    try:
        batcher.flush()
        raise AssertionError("flush should fail")
    except RuntimeError as exc:
        assert "batch write boom" in str(exc)
    assert batcher.pending_file_ids() == [1]
    assert [row["chunk_id"] for row in _chunk_rows(lance_dir)] == ["old-1"]

    result = batcher.flush()
    assert result == {"added": 1, "deleted": 1}
    assert batcher.pending_file_ids() == []
    assert [row["chunk_id"] for row in _chunk_rows(lance_dir)] == ["new-1"]


def test_health_check_prunes_chunks_for_non_indexed_inventory_rows(tmp_path: Path):
    from backend.storage.lancedb_store import ensure_chunks_table_healthy

    sqlite_path, duck_path, lance_dir, root = _setup(tmp_path)
    md = root / "note.md"
    md.write_text("# Note\nSome content for invoice INV-1001.", encoding="utf-8")
    result = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    file_id = int(result["file_id"])
    assert _chunk_rows(lance_dir)

    conn = get_connection(sqlite_path)
    try:
        conn.execute("UPDATE file_inventory SET ingestion_status='error' WHERE file_id = ?", (file_id,))
        conn.commit()
    finally:
        conn.close()

    assert ensure_chunks_table_healthy(lance_dir, sqlite_path=sqlite_path) is True
    assert _chunk_rows(lance_dir) == []


def test_watcher_marks_failed_batcher_files_pending(tmp_path: Path):
    from types import SimpleNamespace

    from backend.ingestion.watcher import FolderWatcherService

    sqlite_path, duck_path, lance_dir, root = _setup(tmp_path)
    md = root / "note.md"
    md.write_text("# Note\nContent for batch failure.", encoding="utf-8")
    result = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    file_id = int(result["file_id"])
    assert _inventory_status(sqlite_path, file_id) == "indexed"

    stub = SimpleNamespace(sqlite_path=sqlite_path)
    FolderWatcherService._mark_batcher_files_pending(stub, [file_id])
    assert _inventory_status(sqlite_path, file_id) == "pending"
    conn = get_connection(sqlite_path)
    try:
        row = conn.execute("SELECT status FROM files WHERE file_id = ?", (file_id,)).fetchone()
        assert row["status"] == "pending"
    finally:
        conn.close()
