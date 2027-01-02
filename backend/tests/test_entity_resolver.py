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


def _resolver_clinic_schema(tmp_path: Path) -> tuple[Path, list[dict]]:
    from backend.storage.duckdb_store import init_duckdb, open_duckdb

    db = tmp_path / "clinic_resolver.duckdb"
    init_duckdb(db)
    with open_duckdb(db) as conn:
        conn.execute(
            'CREATE TABLE "tbl_1_careplans" ("patient" VARCHAR, "reasondescription" VARCHAR)'
        )
        conn.execute(
            'CREATE TABLE "tbl_2_medications" ("patient" VARCHAR, "reasondescription" VARCHAR)'
        )
        conn.execute(
            'CREATE TABLE "tbl_3_procedures" ("patient" VARCHAR, "reasondescription" VARCHAR)'
        )
        conn.execute(
            'CREATE TABLE "tbl_4_supplies" ("patient" VARCHAR, "description" VARCHAR)'
        )
        conn.execute(
            'CREATE TABLE "tbl_5_organizations" ("name" VARCHAR)'
        )
        conn.execute(
            'CREATE TABLE "tbl_9_conditions" '
            '("start" VARCHAR, "stop" VARCHAR, "patient" VARCHAR, "description" VARCHAR, "system" VARCHAR, "code" VARCHAR)'
        )
        conn.execute(
            'CREATE TABLE "tbl_10_observations" '
            '("date" VARCHAR, "patient" VARCHAR, "encounter" VARCHAR, "category" VARCHAR, '
            '"code" VARCHAR, "description" VARCHAR, "value" VARCHAR, "units" VARCHAR, "type" VARCHAR)'
        )
        for table in (
            "tbl_1_careplans",
            "tbl_2_medications",
            "tbl_3_procedures",
        ):
            conn.execute(
                f'INSERT INTO "{table}" VALUES '
                "('p1', 'Prediabetes (finding)'), "
                "('p2', 'Diabetes mellitus type 2 (disorder)'), "
                "('p1', 'Essential hypertension (disorder)')"
            )
        conn.execute(
            "INSERT INTO tbl_4_supplies VALUES ('p1', 'Kidney part (body structure)')"
        )
        conn.execute(
            "INSERT INTO tbl_5_organizations VALUES ('MASS GENERAL BRIGHAM URGENT CARE LLC')"
        )
        conn.execute(
            "INSERT INTO tbl_9_conditions VALUES "
            "('2024-01-01', '2024-02-01', 'p1', 'Essential hypertension (disorder)', 'SNOMED-CT', '59621000'), "
            "('2024-02-01', '', 'p1', 'Diabetes mellitus type 2 (disorder)', 'SNOMED-CT', '44054006'), "
            "('2024-03-01', '', 'p2', 'Prediabetes (finding)', 'SNOMED-CT', '714628002')"
        )
        conn.execute(
            "INSERT INTO tbl_10_observations VALUES "
            "('2024-02-01', 'p1', 'e1', 'vital-signs', '39156-5', 'Body mass index (BMI) [Ratio]', '28.2', 'kg/m2', 'numeric'), "
            "('2024-03-01', 'p2', 'e2', 'vital-signs', '59576-9', 'Body mass index (BMI) [Percentile] Per age and sex', '60', '%', 'numeric'), "
            "('2024-02-01', 'p1', 'e1', 'vital-signs', '8302-2', 'Body Height', '168.0', 'cm', 'numeric'), "
            "('2024-02-01', 'p1', 'e1', 'vital-signs', '29463-7', 'Body Weight', '70.0', 'kg', 'numeric')"
        )

    def card(table: str, sheet: str, columns: list[str]) -> dict:
        return {
            "table_name": table,
            "sheet_name": sheet,
            "file_path": f"C:/docs/clinic/{sheet}.csv",
            "column_names": columns,
            "column_headers": [c.upper() for c in columns],
            "column_types": {c: "VARCHAR" for c in columns},
        }

    cards = [
        card("tbl_1_careplans", "careplans", ["patient", "reasondescription"]),
        card("tbl_2_medications", "medications", ["patient", "reasondescription"]),
        card("tbl_3_procedures", "procedures", ["patient", "reasondescription"]),
        card("tbl_4_supplies", "supplies", ["patient", "description"]),
        card("tbl_5_organizations", "organizations", ["name"]),
        card(
            "tbl_9_conditions",
            "conditions",
            ["start", "stop", "patient", "description", "system", "code"],
        ),
        card(
            "tbl_10_observations",
            "observations",
            ["date", "patient", "encounter", "category", "code", "description", "value", "units", "type"],
        ),
    ]
    return db, cards


def test_entity_hints_include_observations_and_conditions_without_noise(tmp_path: Path):
    db, cards = _resolver_clinic_schema(tmp_path)
    hints = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query=(
            "For patients diagnosed with Diabetes or Prediabetes, what is the average "
            "recorded Body Mass Index (BMI) observation value?"
        ),
        entity_names=None,
    )
    assert "tbl_10_observations.description = 'Body mass index (BMI) [Ratio]'" in hints
    assert "tbl_9_conditions.description" in hints
    assert "'Prediabetes (finding)'" in hints
    assert "'Diabetes mellitus type 2 (disorder)'" in hints
    assert "Body Height" not in hints
    assert "Kidney part" not in hints
    assert "MASS GENERAL" not in hints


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


def test_entity_hints_ignore_generic_words_and_label_related_fields_as_context(tmp_path: Path):
    db, cards = _permit_card(tmp_path)
    hints = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query="What is the work type and permit status for permit P1001 at 424 ELLERSLIE?",
        entity_names=["work type", "permit status"],
    )
    assert "MEN AT WORK" not in hints
    assert "related stored fields from the matched row" in hints
    assert "do not add filters for attributes the question did not mention" in hints


def test_entity_hints_omit_unrequested_related_code_fields(tmp_path: Path):
    db, cards = _permit_card(tmp_path)
    hints = build_entity_hints(
        duckdb_path=db,
        schema_cards=cards,
        query="How many permits are recorded for P1001 at 424 ELLERSLIE?",
        entity_names=["P1001"],
    )
    assert "related stored fields" not in hints
    assert "permit_status=" not in hints
    assert "work_type=" not in hints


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
