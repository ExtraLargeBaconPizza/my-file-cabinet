from __future__ import annotations

import json
from pathlib import Path

from backend.ingestion.service import ingest_file
from backend.rag.tabular_planner import list_indexed_table_cards
from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb, open_duckdb
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite
from backend.storage.tabular_catalog import reconcile_tabular_catalog


def _init_stores(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    return sqlite_path, duck_path, lance_dir


def test_catalog_tracks_dataset_profiles_and_same_dataset_relationships(tmp_path: Path):
    sqlite_path, duck_path, lance_dir = _init_stores(tmp_path)
    root_a = tmp_path / "dataset_a"
    root_b = tmp_path / "dataset_b"
    root_a.mkdir()
    root_b.mkdir()
    for root, marker in ((root_a, "Alice"), (root_b, "Bob")):
        (root / "patients.csv").write_text(f"Id,Name\np1,{marker}\np2,Other\n", encoding="utf-8")
        (root / "encounters.csv").write_text(
            f"Id,Patient,Class\n e1,p1,ambulatory\ne2,p1,emergency\ne3,p2,ambulatory\n".replace(" e1", "e1"),
            encoding="utf-8",
        )

    for root in (root_a, root_b):
        for name in ("patients.csv", "encounters.csv"):
            res = ingest_file(
                root / name,
                sqlite_path=sqlite_path,
                duckdb_path=duck_path,
                lancedb_dir=lance_dir,
                watched_roots=[str(root)],
            )
            assert res["status"] in {"indexed", "warning"}, res

    cards = list_indexed_table_cards(duckdb_path=duck_path, include_samples=False)
    assert len(cards) == 4
    by_key = {(Path(c["dataset_root"]).name, c["sheet_name"]): c for c in cards}
    a_patients = by_key[("dataset_a", "patients")]
    b_patients = by_key[("dataset_b", "patients")]
    assert a_patients["dataset_id"] != b_patients["dataset_id"]
    assert a_patients["table_name"] != b_patients["table_name"]
    assert a_patients["profiles"]["name"]["distinct_count"] == 2
    assert a_patients["column_types"]["id"] == "VARCHAR"

    encounters_card = by_key[("dataset_a", "encounters")]
    rels = encounters_card["relationships"]
    assert any(
        r["from_table"] == encounters_card["table_name"]
        and r["from_column"] == "patient"
        and r["to_table"] == a_patients["table_name"]
        and r["to_column"] == "id"
        for r in rels
    ), rels

    with open_duckdb(duck_path) as conn:
        rows = conn.execute(
            "SELECT table_name, dataset_id, profiles_json FROM tabular_files ORDER BY file_id"
        ).fetchall()
    assert all(r[0] for r in rows)
    assert len({r[1] for r in rows}) == 2
    assert json.loads(rows[0][2])["id"]["distinct_count"] == 2


def test_sheet_name_collisions_and_reingest_leave_no_orphan_tables(tmp_path: Path):
    from openpyxl import Workbook

    sqlite_path, duck_path, lance_dir = _init_stores(tmp_path)
    root = tmp_path / "collisions"
    root.mkdir()
    workbook_path = root / "book.xlsx"
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Sales Data"
    ws1.append(["Item", "Amount"])
    ws1.append(["A", 1])
    ws2 = wb.create_sheet("Sales-Data")
    ws2.append(["Item", "Amount"])
    ws2.append(["B", 2])
    wb.save(workbook_path)

    res = ingest_file(
        workbook_path,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
    )
    assert res["status"] in {"indexed", "warning"}, res
    assert "Table data could not be stored" not in str(res.get("warning") or "")

    cards = list_indexed_table_cards(duckdb_path=duck_path)
    names = {c["table_name"] for c in cards}
    assert len(cards) == 2 and len(names) == 2
    with open_duckdb(duck_path) as conn:
        values = sorted(
            conn.execute(f'SELECT item FROM "{name}"').fetchone()[0] for name in sorted(names)
        )
    assert values == ["A", "B"]

    # Re-ingest after changing the workbook; old tables must be replaced, not duplicated.
    ws1["B2"] = 10
    ws1.append(["C", 3])
    wb.save(workbook_path)
    res2 = ingest_file(
        workbook_path,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(root)],
        reason="modified",
    )
    assert res2["status"] in {"indexed", "warning"}, res2
    with open_duckdb(duck_path) as conn:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall() if str(r[0]).startswith("tbl_")]
    assert len(tables) == 2

    with open_duckdb(duck_path) as conn:
        conn.execute('CREATE TABLE "tbl_999_orphan" (x INT)')
    result = reconcile_tabular_catalog(duckdb_path=duck_path, sqlite_path=sqlite_path)
    assert "tbl_999_orphan" in result["dropped_tables"]
    with open_duckdb(duck_path) as conn:
        remaining = [r[0] for r in conn.execute("SHOW TABLES").fetchall() if str(r[0]).startswith("tbl_")]
    assert "tbl_999_orphan" not in remaining
    assert len(remaining) == 2
