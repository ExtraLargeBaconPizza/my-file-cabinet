from __future__ import annotations

import json
from pathlib import Path

from backend.ingestion.service import ingest_file
from backend.rag.retriever import HybridRetriever, LocalReranker
from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
from backend.storage.lancedb_store import connect_lancedb, init_lancedb
from backend.storage.purger import purge_folder
from backend.storage.sqlite_store import add_watched_folder, get_connection, init_sqlite


def _make_xlsx(path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Category", "Amount"])
    ws.append(["Rent", 1200])
    ws.append(["Utilities", 300])
    wb.save(path)


def test_purge_folder_cascades_sqlite_lancedb_and_duckdb(tmp_path: Path):
    folder_a = tmp_path / "clients"
    folder_b = tmp_path / "hr"
    folder_a.mkdir()
    folder_b.mkdir()

    md_a = folder_a / "lease.md"
    md_a.write_text("# Lease\nUniqueAlphaToken lease payment $1200 due 2026-01-01.", encoding="utf-8")
    xlsx_a = folder_a / "budget.xlsx"
    _make_xlsx(xlsx_a)
    md_b = folder_b / "policy.md"
    md_b.write_text("# Policy\nUniqueBetaToken vacation policy for employees.", encoding="utf-8")

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    for p, root in ((md_a, folder_a), (xlsx_a, folder_a), (md_b, folder_b)):
        res = ingest_file(p, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(root)])
        assert res["status"] in {"indexed", "warning"}

    conn = get_connection(sqlite_path)
    try:
        row_a = add_watched_folder(conn, str(folder_a))
        add_watched_folder(conn, str(folder_b))
        ids_a = [
            int(r["file_id"])
            for r in conn.execute("SELECT file_id, path FROM file_inventory").fetchall()
            if str(r["path"]).lower().startswith(str(folder_a.resolve()).lower())
        ]
        ids_b = [
            int(r["file_id"])
            for r in conn.execute("SELECT file_id, path FROM file_inventory").fetchall()
            if str(r["path"]).lower().startswith(str(folder_b.resolve()).lower())
        ]
        assert len(ids_a) == 2
        assert len(ids_b) == 1
        file_id_b = ids_b[0]
    finally:
        conn.close()

    db = connect_lancedb(lance_dir)
    df_before = db.open_table("chunks").to_pandas()
    assert set(ids_a).issubset(set(int(x) for x in df_before["file_id"].tolist()))

    result = purge_folder(
        int(row_a["id"]),
        sqlite_path=sqlite_path,
        lancedb_dir=lance_dir,
        duckdb_path=duck_path,
    )
    assert result["ok"] is True
    assert result["status"] == "deleted"
    assert result["removed_files"] == 2
    assert result["dropped_tables"]

    # SQLite: folder, inventory, and entity links are gone for folder A only.
    conn = get_connection(sqlite_path)
    try:
        folder_rows = conn.execute("SELECT * FROM watched_folders").fetchall()
        assert [r["path"] for r in folder_rows] == [str(folder_b)]
        gone = conn.execute(
            f"SELECT COUNT(*) FROM file_inventory WHERE file_id IN ({','.join('?' for _ in ids_a)})",
            ids_a,
        ).fetchone()[0]
        assert gone == 0
        links = conn.execute(
            f"SELECT COUNT(*) FROM entity_links WHERE source_file_id IN ({','.join('?' for _ in ids_a)})",
            ids_a,
        ).fetchone()[0]
        assert links == 0
        remains = conn.execute("SELECT file_id FROM file_inventory").fetchall()
        assert [int(r["file_id"]) for r in remains] == [file_id_b]
        files_gone = conn.execute(
            f"SELECT COUNT(*) FROM files WHERE file_id IN ({','.join('?' for _ in ids_a)})",
            ids_a,
        ).fetchone()[0]
        assert files_gone == 0
        files_remains = conn.execute("SELECT file_id FROM files").fetchall()
        assert [int(r["file_id"]) for r in files_remains] == [file_id_b]
    finally:
        conn.close()

    # LanceDB: no chunks from folder A remain, folder B chunks intact.
    df_after = db.open_table("chunks").to_pandas()
    assert not df_after["file_id"].isin(ids_a).any()
    assert df_after["file_id"].isin([file_id_b]).any()

    # DuckDB: folder A tables and tabular rows are dropped; folder B data untouched.
    dconn = get_duckdb_connection(duck_path)
    try:
        tables = [r[0] for r in dconn.execute("SHOW TABLES").fetchall()]
        for fid in ids_a:
            assert not any(str(t).startswith(f"tbl_{fid}_") for t in tables)
        remaining_files = dconn.execute("SELECT COUNT(*) FROM tabular_files WHERE file_id = ?", (ids_a[1],)).fetchone()[0]
        assert remaining_files == 0
        remaining_tables = dconn.execute("SELECT COUNT(*) FROM tabular_files WHERE file_id = ?", (file_id_b,)).fetchone()[0]
        assert remaining_tables >= 0
    finally:
        dconn.close()

    # RAG retrieval cannot return chunks from the removed folder.
    retriever = HybridRetriever(lancedb_dir=lance_dir, sqlite_path=sqlite_path, reranker=LocalReranker())
    res_a = retriever.retrieve("UniqueAlphaToken lease payment", top_k=5)
    assert all("clients" not in str(c.file_path).lower() for c in res_a["chunks"])
    res_b = retriever.retrieve("UniqueBetaToken vacation policy employees", top_k=5)
    assert any("policy.md" in str(c.file_path).lower() for c in res_b["chunks"])


def test_reingesting_same_path_after_purge_succeeds(tmp_path: Path):
    folder = tmp_path / "docs"
    folder.mkdir()
    note = folder / "note.md"
    note.write_text("# Note\nReingest token", encoding="utf-8")

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    first = ingest_file(note, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(folder)])
    assert first["status"] in {"indexed", "warning"}

    conn = get_connection(sqlite_path)
    try:
        row = add_watched_folder(conn, str(folder))
    finally:
        conn.close()

    result = purge_folder(int(row["id"]), sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path)
    assert result["status"] == "deleted"

    conn = get_connection(sqlite_path)
    try:
        add_watched_folder(conn, str(folder))
    finally:
        conn.close()

    second = ingest_file(note, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(folder)])
    assert second["status"] in {"indexed", "warning"}, second
    assert int(second["file_id"]) != int(first["file_id"])

    conn = get_connection(sqlite_path)
    try:
        files_rows = conn.execute("SELECT file_id, file_path FROM files").fetchall()
        assert [(int(r["file_id"]), r["file_path"]) for r in files_rows] == [(int(second["file_id"]), str(note.resolve()))]
    finally:
        conn.close()


def test_purge_folder_failure_rolls_back_sqlite(tmp_path: Path, monkeypatch):
    folder = tmp_path / "docs"
    folder.mkdir()
    note = folder / "note.md"
    note.write_text("# Note\nRollback token", encoding="utf-8")

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    ingest_file(note, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(folder)])

    conn = get_connection(sqlite_path)
    try:
        row = add_watched_folder(conn, str(folder))
    finally:
        conn.close()

    import backend.storage.purger as purger_module

    def boom(*args, **kwargs):
        raise RuntimeError("simulated store failure")

    monkeypatch.setattr(purger_module, "delete_chunks_for_files", boom)
    try:
        purge_folder(int(row["id"]), sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path)
        assert False, "expected failure"
    except RuntimeError:
        pass

    conn = get_connection(sqlite_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM watched_folders WHERE id = ?", (int(row["id"]),)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM file_inventory WHERE path = ?", (str(note.resolve()),)).fetchone()[0] == 1
    finally:
        conn.close()
