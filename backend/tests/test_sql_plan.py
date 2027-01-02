from __future__ import annotations

from backend.rag.sql_plan import extract_plan_json, render_sql_plan


def _cards():
    return [
        {
            "table_name": "tbl_1_meds",
            "column_names": ["patient", "description", "start"],
            "column_types": {"patient": "VARCHAR", "description": "VARCHAR", "start": "VARCHAR"},
        },
        {
            "table_name": "tbl_2_obs",
            "column_names": ["patient", "description", "date", "value"],
            "column_types": {
                "patient": "VARCHAR",
                "description": "VARCHAR",
                "date": "VARCHAR",
                "value": "VARCHAR",
            },
        },
    ]


def test_render_sql_plan_count_distinct_with_filter_and_join():
    plan = {
        "supported": True,
        "mode": "aggregate",
        "filters": [
            {"table": "tbl_1_meds", "column": "description", "op": "=", "value": "lisinopril 10 MG Oral Tablet"},
            {"table": "tbl_2_obs", "column": "description", "op": "=", "value": "Systolic Blood Pressure"},
        ],
        "joins": [
            {
                "left_table": "tbl_1_meds",
                "left_column": "patient",
                "right_table": "tbl_2_obs",
                "right_column": "patient",
                "type": "inner",
            }
        ],
        "aggregates": [
            {"function": "count_distinct", "table": "tbl_1_meds", "column": "patient", "alias": "n"}
        ],
    }
    sql, error = render_sql_plan(plan, _cards())
    assert error == ""
    assert 'COUNT(DISTINCT t1."patient") AS "n"' in sql
    assert 'INNER JOIN "tbl_2_obs" t2 ON t1."patient" = t2."patient"' in sql
    assert "t1.\"description\" = 'lisinopril 10 MG Oral Tablet'" in sql
    assert "t2.\"description\" = 'Systolic Blood Pressure'" in sql


def test_render_sql_plan_group_order_limit_and_numeric_conversion():
    plan = {
        "supported": True,
        "mode": "aggregate",
        "filters": [{"table": "tbl_2_obs", "column": "value", "op": ">=", "value": 120}],
        "group_by": [{"table": "tbl_2_obs", "column": "patient"}],
        "aggregates": [
            {"function": "avg", "table": "tbl_2_obs", "column": "value", "alias": "avg_value"},
            {"function": "count", "table": "tbl_2_obs", "column": None, "alias": "rows"},
        ],
        "select": [{"table": "tbl_2_obs", "column": "patient", "alias": "ignored"}],
        "order_by": [{"alias": "avg_value", "direction": "desc"}],
        "limit": 3,
    }
    sql, error = render_sql_plan(plan, _cards())
    assert error == ""
    assert 'AVG(TRY_CAST(t1."value" AS DOUBLE)) AS "avg_value"' in sql
    assert 'COUNT(*) AS "rows"' in sql
    assert 'GROUP BY t1."patient"' in sql
    assert "ORDER BY avg_value DESC LIMIT 3" in sql
    assert "ignored" not in sql


def test_render_sql_plan_rows_mode_and_invalid_plan():
    rows_plan = {
        "supported": True,
        "mode": "rows",
        "filters": [{"table": "tbl_1_meds", "column": "description", "op": "contains", "value": "lisinopril"}],
        "select": [{"table": "tbl_1_meds", "column": "patient", "alias": "patient"}],
        "limit": 5,
    }
    sql, error = render_sql_plan(rows_plan, _cards())
    assert error == ""
    assert 'SELECT t1."patient" AS "patient"' in sql
    assert "ILIKE '%lisinopril%'" in sql
    assert "LIMIT 5" in sql

    bad, bad_error = render_sql_plan(
        {
            "supported": True,
            "mode": "aggregate",
            "filters": [{"table": "tbl_1_meds", "column": "missing", "op": "=", "value": "x"}],
            "aggregates": [{"function": "count", "table": "tbl_1_meds", "column": None, "alias": "n"}],
        },
        _cards(),
    )
    assert bad == ""
    assert "unknown table/column" in bad_error

    disconnected, disconnected_error = render_sql_plan(
        {
            "supported": True,
            "mode": "aggregate",
            "filters": [{"table": "tbl_1_meds", "column": "description", "op": "=", "value": "x"}],
            "aggregates": [
                {"function": "count", "table": "tbl_1_meds", "column": None, "alias": "a"},
                {"function": "count", "table": "tbl_2_obs", "column": None, "alias": "b"},
            ],
        },
        _cards(),
    )
    assert disconnected == ""
    assert "disconnected" in disconnected_error


def test_extract_plan_json_handles_fenced_and_unsupported():
    assert extract_plan_json('{"supported": false}') == {"supported": False}
    assert extract_plan_json('```json\n{"supported": true, "mode": "rows"}\n```') == {
        "supported": True,
        "mode": "rows",
    }
    assert extract_plan_json("not json") is None


def test_render_sql_plan_rejects_duplicate_aggregate_expressions():
    plan = {
        "supported": True,
        "mode": "aggregate",
        "filters": [{"table": "tbl_1_meds", "column": "description", "op": "=", "value": "x"}],
        "aggregates": [
            {"function": "count", "table": "tbl_1_meds", "column": None, "alias": "a"},
            {"function": "count", "table": "tbl_1_meds", "column": None, "alias": "b"},
        ],
    }
    sql, error = render_sql_plan(plan, _cards())
    assert sql == ""
    assert "duplicate aggregate" in error


def test_render_sql_plan_rejects_duplicate_row_select_columns():
    plan = {
        "supported": True,
        "mode": "rows",
        "select": [
            {"table": "tbl_2_obs", "column": "value", "alias": "systolic"},
            {"table": "tbl_2_obs", "column": "value", "alias": "diastolic"},
        ],
    }
    sql, error = render_sql_plan(plan, _cards())
    assert sql == ""
    assert "duplicate select" in error
