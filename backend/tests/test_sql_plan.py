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


def _temporal_cards():
    return [
        {
            "table_name": "tbl_meds",
            "column_names": ["patient", "description", "start"],
            "column_types": {"patient": "VARCHAR", "description": "VARCHAR", "start": "VARCHAR"},
        },
        {
            "table_name": "tbl_obs",
            "column_names": ["patient", "description", "date", "value"],
            "column_types": {
                "patient": "VARCHAR", "description": "VARCHAR", "date": "VARCHAR", "value": "VARCHAR",
            },
        },
    ]


def _temporal_plan(boundary: str):
    return {
        "supported": True,
        "mode": "temporal_baseline",
        "cohort": {
            "table": "tbl_meds",
            "entity_column": "patient",
            "filters": [{"column": "description", "op": "=", "value": "lisinopril 10 MG Oral Tablet"}],
            "event_date_column": "start",
        },
        "measurement": {
            "table": "tbl_obs",
            "entity_column": "patient",
            "date_column": "date",
            "value_column": "value",
            "filters": [{"column": "description", "op": "=", "value": "Systolic Blood Pressure"}],
        },
        "baseline": "earliest",
        "comparison": "later_lower",
        "boundary": boundary,
    }


def test_render_temporal_baseline_plan_executes_with_correct_baseline(tmp_path):
    from backend.storage.duckdb_store import get_duckdb_connection

    db_path = tmp_path / "temporal.duckdb"
    conn = get_duckdb_connection(db_path)
    try:
        conn.execute("CREATE TABLE tbl_meds(patient VARCHAR, description VARCHAR, start VARCHAR)")
        conn.execute("CREATE TABLE tbl_obs(patient VARCHAR, description VARCHAR, date VARCHAR, value VARCHAR)")
        conn.execute(
            "INSERT INTO tbl_meds VALUES "
            "('p1', 'lisinopril 10 MG Oral Tablet', '2024-01-02'), "
            "('p2', 'lisinopril 10 MG Oral Tablet', '2024-01-02'), "
            "('p3', 'lisinopril 10 MG Oral Tablet', '2024-01-02'), "
            "('p4', 'lisinopril 10 MG Oral Tablet', '2024-01-02'), "
            "('p5', 'lisinopril 10 MG Oral Tablet', '2024-01-02')"
        )
        conn.execute(
            "INSERT INTO tbl_obs VALUES "
            "('p1', 'Systolic Blood Pressure', '2024-01-01', '140'), "
            "('p1', 'Systolic Blood Pressure', '2024-01-03', '130'), "
            "('p2', 'Systolic Blood Pressure', '2024-01-01', '150'), "
            "('p2', 'Systolic Blood Pressure', '2024-01-03', '155'), "
            "('p3', 'Systolic Blood Pressure', '2024-01-01', '160'), "
            "('p3', 'Systolic Blood Pressure', '2024-01-02', '150'), "
            "('p3', 'Systolic Blood Pressure', '2024-01-03', '140'), "
            "('p4', 'Systolic Blood Pressure', '2024-01-01', '100'), "
            "('p4', 'Systolic Blood Pressure', '2024-01-02', '120'), "
            "('p4', 'Systolic Blood Pressure', '2024-01-03', '130'), "
            "('p5', 'Systolic Blood Pressure', '2024-01-03', '140'), "
            "('p5', 'Systolic Blood Pressure', '2024-01-04', '130')"
        )
    finally:
        conn.close()

    overall_sql, overall_error = render_sql_plan(_temporal_plan("overall"), _temporal_cards())
    assert overall_error == ""
    assert "ROW_NUMBER()" in overall_sql
    assert "WHERE rn = 1" in overall_sql
    after_sql, after_error = render_sql_plan(_temporal_plan("after_event"), _temporal_cards())
    assert after_error == ""
    assert "obs_date <= event_date" in after_sql
    assert "o.obs_date > o.event_date" in after_sql

    conn = get_duckdb_connection(db_path)
    try:
        overall = conn.execute(overall_sql).fetchall()
        after = conn.execute(after_sql).fetchall()
    finally:
        conn.close()
    # cohort 5; overall: p1,p3,p5 qualify (3); after_event: p1,p3 qualify (2), p5 lacks a pre-event baseline
    assert overall == [(5, 3)]
    assert after == [(5, 2)]


def test_render_temporal_baseline_plan_rejects_missing_columns():
    bad = _temporal_plan("overall")
    bad["measurement"]["value_column"] = "missing_value"
    sql, error = render_sql_plan(bad, _temporal_cards())
    assert sql == ""
    assert "unknown entity/date/value column" in error


def test_render_sql_plan_date_part_grouping_year():
    plan = {
        "supported": True,
        "mode": "aggregate",
        "group_by": [{"table": "tbl_1_meds", "column": "start", "date_part": "year"}],
        "aggregates": [{"function": "count", "table": "tbl_1_meds", "column": None, "alias": "n"}],
        "order_by": [{"alias": "n", "direction": "desc"}],
        "limit": 1,
    }
    cards = [
        {
            "table_name": "tbl_1_meds",
            "column_names": ["patient", "description", "start"],
            "column_types": {"patient": "VARCHAR", "description": "VARCHAR", "start": "VARCHAR"},
        }
    ]
    sql, error = render_sql_plan(plan, cards)
    assert error == ""
    assert 'EXTRACT(YEAR FROM TRY_CAST(t1."start" AS TIMESTAMP))' in sql
    assert "GROUP BY EXTRACT(YEAR" in sql
