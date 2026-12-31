from __future__ import annotations

from pathlib import Path

from backend.ingestion.service import ingest_file
from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
from backend.storage.lancedb_store import connect_lancedb, init_lancedb
from backend.storage.sqlite_store import get_connection, init_sqlite

CHANGED_KEYS = {"status", "file_id", "path", "chunks", "tables", "warning", "action"}
UNCHANGED_KEYS = {"status", "file_id", "path"}


def _stores(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    return sqlite_path, duck_path, lance_dir


def _counts(sqlite_path: Path, duck_path: Path, lance_dir: Path) -> dict:
    conn = get_connection(sqlite_path)
    try:
        inventory = int(conn.execute("SELECT COUNT(*) FROM file_inventory").fetchone()[0])
        indexed = int(conn.execute("SELECT COUNT(*) FROM file_inventory WHERE ingestion_status='indexed'").fetchone()[0])
    finally:
        conn.close()
    dconn = get_duckdb_connection(duck_path)
    try:
        tabular_files = int(dconn.execute("SELECT COUNT(*) FROM tabular_files").fetchone()[0])
        tables = sorted(r[0] for r in dconn.execute("SHOW TABLES").fetchall())
    finally:
        dconn.close()
    db = connect_lancedb(lance_dir)
    chunk_rows = int(db.open_table("chunks").count_rows())
    return {
        "inventory": inventory,
        "indexed": indexed,
        "tabular_files": tabular_files,
        "tables": tables,
        "chunk_rows": chunk_rows,
    }


def test_ingestion_result_and_store_contract(tmp_path: Path):
    sqlite_path, duck_path, lance_dir = _stores(tmp_path)
    root = tmp_path / "docs"
    root.mkdir()
    md = root / "note.md"
    md.write_text("# Contract\nThis agreement is between Acme Corp and Bob.\nInvoice INV-1001 due 2026-02-01.", encoding="utf-8")
    csv = root / "ledger.csv"
    csv.write_text("Vendor,Amount\nAcme,100\nBeta,25\n", encoding="utf-8")

    md_result = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    csv_result = ingest_file(csv, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])

    assert set(md_result.keys()) == CHANGED_KEYS
    assert set(csv_result.keys()) == CHANGED_KEYS
    assert md_result["status"] in {"indexed", "warning"}
    assert csv_result["status"] in {"indexed", "warning"}
    assert md_result["chunks"] > 0
    assert csv_result["tables"] >= 1

    counts_after_first = _counts(sqlite_path, duck_path, lance_dir)
    assert counts_after_first["inventory"] == 2
    assert counts_after_first["indexed"] == 2
    assert counts_after_first["tabular_files"] >= 1
    assert any(name.startswith("tbl_") for name in counts_after_first["tables"])
    assert counts_after_first["chunk_rows"] > 0

    db = connect_lancedb(lance_dir)
    rows = db.open_table("chunks").to_arrow().to_pylist()
    note_rows = [r for r in rows if str(r["file_path"]).lower().endswith("note.md")]
    assert note_rows and any("INV-1001" in str(r["text"]) for r in note_rows)

    again = ingest_file(md, sqlite_path=sqlite_path, duckdb_path=duck_path, lancedb_dir=lance_dir, watched_roots=[str(root)])
    assert set(again.keys()) == UNCHANGED_KEYS
    assert again["status"] == "unchanged"
    assert again["file_id"] == md_result["file_id"]
    assert _counts(sqlite_path, duck_path, lance_dir) == counts_after_first
