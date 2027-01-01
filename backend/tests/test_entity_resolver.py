from __future__ import annotations

from pathlib import Path

from backend.ingestion.service import ingest_file
from backend.rag.entity_resolver import build_entity_hints
from backend.rag.tabular_planner import list_indexed_table_cards
from backend.storage.duckdb_store import init_duckdb
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite


def _seed_dataset(tmp_path: Path) -> tuple[Path, list[dict]]:
    root = tmp_path / "clinic"
    root.mkdir()
    (root / "patients.csv").write_text(
        "Id,First,Last,Gender\np1,Adelaide981,Blick895,female\np2,Domingo513,Hayes766,male\n",
        encoding="utf-8",
    )
    (root / "conditions.csv").write_text(
        "Start,Stop,Patient,Description\n"
        "2024-01-01,2024-02-01,p1,Essential hypertension (disorder)\n"
        "2024-02-01,,p1,Diabetes mellitus type 2 (disorder)\n"
        "2024-03-01,,p2,Prediabetes (finding)\n",
        encoding="utf-8",
    )
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    for name in ("patients.csv", "conditions.csv"):
        res = ingest_file(
            root / name,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(root)],
        )
        assert res["status"] in {"indexed", "warning"}, res
    cards = list_indexed_table_cards(duckdb_path=duck_path, include_samples=False)
    return duck_path, cards


def test_entity_hints_split_patient_full_name_and_return_row_id(tmp_path: Path):
    duck_path, cards = _seed_dataset(tmp_path)
    hints = build_entity_hints(
        duckdb_path=duck_path,
        schema_cards=cards,
        query="For patient Adelaide981 Blick895, how many encounters are recorded?",
        entity_names=["Adelaide981 Blick895"],
    )
    assert "patients.first = 'Adelaide981'" in hints
    assert "patients.last = 'Blick895'" in hints
    assert "matching row id(s): 'p1'" in hints


def test_entity_hints_handle_separate_name_tokens_and_entity_alternatives(tmp_path: Path):
    duck_path, cards = _seed_dataset(tmp_path)
    hints = build_entity_hints(
        duckdb_path=duck_path,
        schema_cards=cards,
        query="How many records for Adelaide981 Blick895?",
        entity_names=["Adelaide981", "Blick895"],
    )
    assert "patients.first = 'Adelaide981'" in hints
    assert "patients.last = 'Blick895'" in hints
    assert "'p1'" in hints

    condition_hints = build_entity_hints(
        duckdb_path=duck_path,
        schema_cards=cards,
        query="For patients diagnosed with Diabetes or Prediabetes, what is the average BMI?",
        entity_names=["Diabetes", "Prediabetes"],
    )
    assert "'Diabetes mellitus type 2 (disorder)'" in condition_hints
    assert "'Prediabetes (finding)'" in condition_hints
    assert "conditions.description" in condition_hints


def test_entity_hints_avoid_false_no_match_when_tables_are_missing(tmp_path: Path):
    from backend.storage.duckdb_store import open_duckdb
    from backend.storage.tabular_catalog import reconcile_tabular_catalog

    duck_path, cards = _seed_dataset(tmp_path)
    sqlite_path = tmp_path / "state.db"
    with open_duckdb(duck_path) as conn:
        for card in cards:
            table_name = str(card.get("table_name") or "").replace('"', '""')
            conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    hints = build_entity_hints(
        duckdb_path=duck_path,
        schema_cards=cards,
        query="How many active medications are documented for Adelaide981 Blick895?",
        entity_names=["Adelaide981 Blick895"],
    )
    assert "No stored value or column match" not in hints

    result = reconcile_tabular_catalog(duckdb_path=duck_path, sqlite_path=sqlite_path)
    assert len(result["rebuilt_tables"]) == 2
    rebuilt_cards = list_indexed_table_cards(duckdb_path=duck_path, include_samples=False)
    rebuilt_hints = build_entity_hints(
        duckdb_path=duck_path,
        schema_cards=rebuilt_cards,
        query="How many active medications are documented for Adelaide981 Blick895?",
        entity_names=["Adelaide981 Blick895"],
    )
    assert "patients.first = 'Adelaide981'" in rebuilt_hints
