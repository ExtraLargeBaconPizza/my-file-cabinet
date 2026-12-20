from __future__ import annotations

import json
from pathlib import Path

from backend.ingestion.parsers.tabular_parser import TabularParser
from backend.ingestion.service import ingest_file
from backend.rag.sql_tool import DuckDBSQLTool
from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite


def test_csv_parser_sniffs_delimiter_preserves_headers_and_infers_types(tmp_path: Path):
    csv_path = tmp_path / "vendors.csv"
    csv_path.write_bytes(
        "Vendor Name;Amount;Approved;Order Date\nAcme;100;true;2024-01-02\nBeta;50.5;false;2024-02-03\n".encode("cp1252")
    )
    result = TabularParser().parse(str(csv_path))
    table = result.tables[0]
    assert table["columns"] == ["vendor_name", "amount", "approved", "order_date"]
    assert table["original_columns"] == {
        "vendor_name": "Vendor Name",
        "amount": "Amount",
        "approved": "Approved",
        "order_date": "Order Date",
    }
    assert table["duckdb_types"]["amount"] == "DOUBLE"
    assert table["duckdb_types"]["approved"] == "BOOLEAN"
    assert table["duckdb_types"]["vendor_name"] == "VARCHAR"
    schema_text = result.blocks[0].text
    assert "source header: Vendor Name" in schema_text
    assert "Acme" in schema_text


def test_ingest_csv_stores_typed_duckdb_columns_and_original_headers(tmp_path: Path):
    root = tmp_path / "watched"
    root.mkdir()
    csv_path = root / "vendors.csv"
    csv_path.write_text(
        "Vendor Name,Amount,Approved,Order Date\nAcme,100,true,2024-01-02\nBeta,50.5,false,2024-02-03\n",
        encoding="utf-8",
    )
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    result = ingest_file(
        csv_path,
        sqlite_path=sqlite_path,
        lancedb_dir=lance_dir,
        duckdb_path=duck_path,
        watched_roots=[str(root)],
    )
    assert result["status"] in {"indexed", "warning"}, result
    assert "Table data could not be stored" not in str(result.get("warning") or "")

    conn = get_duckdb_connection(duck_path)
    try:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        table_name = next(t for t in tables if t.startswith("tbl_"))
        info = {str(r[1]): str(r[2]).upper() for r in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()}
        assert info["vendor_name"] == "VARCHAR"
        assert info["amount"] == "DOUBLE"
        assert info["approved"] == "BOOLEAN"
        total = conn.execute(f'SELECT SUM(amount) FROM "{table_name}"').fetchone()[0]
        assert abs(float(total) - 150.5) < 1e-6
        approved = conn.execute(f'SELECT COUNT(*) FROM "{table_name}" WHERE approved').fetchone()[0]
        assert approved == 1
        headers_json = conn.execute(
            "SELECT column_headers_json FROM tabular_files WHERE sheet_name = ?", ("vendors",)
        ).fetchone()[0]
        headers = json.loads(headers_json)
        assert headers["vendor_name"] == "Vendor Name"
        assert headers["amount"] == "Amount"
    finally:
        conn.close()

    out = DuckDBSQLTool(duck_path).execute_read_only(
        f'SELECT vendor_name, SUM(amount) AS total FROM "{table_name}" GROUP BY vendor_name ORDER BY total DESC'
    )
    assert out["rows"][0]["vendor_name"] == "Acme"
    assert abs(float(out["rows"][0]["total"]) - 100.0) < 1e-6
