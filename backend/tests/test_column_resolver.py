from __future__ import annotations

from backend.rag.column_resolver import column_metric_hints


def _cards():
    return [
        {
            "table_name": "tbl_10_encounters",
            "file_path": "C:/data/encounters.csv",
            "sheet_name": "encounters",
            "column_names": ["id", "patient", "encounterclass", "base_encounter_cost"],
            "column_headers": ["Id", "Patient", "Encounter Class", "BASE_ENCOUNTER_COST"],
            "column_types": {
                "id": "VARCHAR",
                "patient": "VARCHAR",
                "encounterclass": "VARCHAR",
                "base_encounter_cost": "DOUBLE",
            },
        },
        {
            "table_name": "tbl_11_procedures",
            "file_path": "C:/data/procedures.csv",
            "sheet_name": "procedures",
            "column_names": ["encounter", "description", "base_cost"],
            "column_headers": ["Encounter", "Description", "BASE_COST"],
            "column_types": {"encounter": "VARCHAR", "description": "VARCHAR", "base_cost": "DOUBLE"},
        },
        {
            "table_name": "tbl_12_medications",
            "file_path": "C:/data/medications.csv",
            "sheet_name": "medications",
            "column_names": ["patient", "description", "base_cost"],
            "column_headers": ["Patient", "Description", "BASE_COST"],
            "column_types": {"patient": "VARCHAR", "description": "VARCHAR", "base_cost": "DOUBLE"},
        },
    ]


def test_column_metric_hints_prefer_exact_header_and_focus_table():
    hints = column_metric_hints(
        "what is its average BASE_COST?",
        _cards(),
        focus_tables=["tbl_11_procedures"],
    )
    assert "tbl_11_procedures.base_cost" in hints
    assert "exact match for 'BASE_COST'" in hints or "exact match for 'base_cost'" in hints.lower()
    assert "tbl_10_encounters.base_encounter_cost" not in hints
    assert "tbl_12_medications.base_cost" not in hints
    assert "Focus tables" in hints
    assert "tbl_11_procedures" in hints


def test_column_metric_hints_ignore_unrelated_columns():
    hints = column_metric_hints("How many patients are there?", _cards())
    assert "base_cost" not in hints


def test_column_metric_hints_require_relevant_table_or_focus():
    from backend.rag.column_resolver import column_metric_hints

    cards = [
        {
            "table_name": "tbl_providers",
            "file_path": "C:/clinic_records/providers.csv",
            "sheet_name": "providers",
            "column_names": ["id", "encounters"],
            "column_headers": ["Id", "ENCOUNTERS"],
            "column_types": {"id": "VARCHAR", "encounters": "BIGINT"},
        }
    ]
    hints = column_metric_hints("How many clinic encounters were recorded?", cards)
    assert "tbl_providers.encounters" not in hints
