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


def _permit_card(tmp_path: Path) -> tuple[Path, list[dict]]:
    from backend.storage.duckdb_store import init_duckdb, open_duckdb

    db = tmp_path / "permits.duckdb"
    init_duckdb(db)
    with open_duckdb(db) as conn:
        conn.execute(
            'CREATE TABLE "tbl_1_permits" '
            '("permit_id" VARCHAR, "permit_status" VARCHAR, "work_type" VARCHAR, '
            '"builder_name" VARCHAR, "address" VARCHAR)'
        )
        conn.execute(
            'INSERT INTO "tbl_1_permits" VALUES '
            "('P1001', 'ISSUED', 'New Building', 'MEN AT WORK', '424 ELLERSLIE'), "
            "('P1001', 'REVIEW', 'Plumbing', 'OTHER CO', '999 OTHER ST')"
        )
    card = {
        "table_name": "tbl_1_permits",
        "sheet_name": "permits",
        "file_path": "C:/docs/permits.csv",
        "column_names": ["permit_id", "permit_status", "work_type", "builder_name", "address"],
        "column_headers": ["Permit ID", "Permit Status", "Work Type", "Builder Name", "Address"],
        "column_types": {name: "VARCHAR" for name in ["permit_id", "permit_status", "work_type", "builder_name", "address"]},
    }
    return db, [card]


def test_entity_hints_ignore_generic_words_and_label_related_fields_as_filters(tmp_path: Path):
    db, cards = _permit_card(tmp_path)
    hints = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query="What is the work type and permit status for permit P1001 at 424 ELLERSLIE?",
        entity_names=["work type", "permit status"],
    )
    assert "MEN AT WORK" not in hints
    assert "related fields:" not in hints
    assert "use only to narrow WHERE filters, not as the answer" in hints


def test_entity_hints_flag_non_unique_identifiers_and_clear_row_ids(tmp_path: Path):
    db, cards = _permit_card(tmp_path)
    ambiguous = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query="What is the status for permit P1001?",
        entity_names=["P1001"],
    )
    assert "matches multiple rows" in ambiguous
    assert "matching row id(s)" not in ambiguous

    disambiguated = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query="What is the status for permit P1001 at 424 ELLERSLIE?",
        entity_names=["P1001"],
    )
    assert "matches multiple rows" not in disambiguated
    assert "matching row id(s): 'P1001'" in disambiguated


def test_entity_hints_no_match_guidance_does_not_suggest_zero(tmp_path: Path):
    db, cards = _permit_card(tmp_path)
    hints = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query="What is the zonk value?",
        entity_names=["zonk"],
    )
    assert "NO_MATCH" in hints
    assert "return 0" not in hints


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
