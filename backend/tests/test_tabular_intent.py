from __future__ import annotations

import asyncio
import json
from pathlib import Path

from backend.rag.router import RouteDecision
from backend.rag.service import RAGService
from backend.rag.tabular_planner import find_schema_cards, match_indexed_tabular_tables
from backend.storage.duckdb_store import init_duckdb, open_duckdb
from backend.rag.events import RagEvent


def _seed_sales_db(tmp_path: Path) -> Path:
    db = tmp_path / "tabular.duckdb"
    init_duckdb(db)
    with open_duckdb(db) as conn:
        conn.execute(
            'CREATE TABLE "tbl_1_sales" ("region" VARCHAR, "product" VARCHAR, "revenue" BIGINT, "units_sold" BIGINT)'
        )
        conn.execute("INSERT INTO \"tbl_1_sales\" VALUES ('North', 'Widget', 1200, 4)")
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (1, "C:/docs/sales_2024.csv", "sales", 1, json.dumps({"region": "REGION", "product": "PRODUCT", "revenue": "REVENUE", "units_sold": "UNITS_SOLD"})),
        )
        conn.execute('CREATE TABLE "tbl_2_support_tickets" ("ticket_id" VARCHAR, "priority" VARCHAR, "opened_date" VARCHAR)')
        conn.execute("INSERT INTO \"tbl_2_support_tickets\" VALUES ('T-1', 'High', '2024-01-02')")
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (2, "C:/docs/support_tickets.csv", "support_tickets", 1, json.dumps({"ticket_id": "TICKET_ID", "priority": "PRIORITY", "opened_date": "OPENED_DATE"})),
        )
        conn.execute('CREATE TABLE "tbl_3_people" ("first" VARCHAR, "last" VARCHAR, "notes" VARCHAR)')
        conn.execute("INSERT INTO \"tbl_3_people\" VALUES ('Ada', 'Lovelace', 'example')")
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (3, "C:/docs/people.csv", "people", 1, json.dumps({"first": "FIRST", "last": "LAST", "notes": "NOTES"})),
        )
    return db


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events = []
    for chunk in chunks:
        if hasattr(chunk, "to_sse"):
            chunk = chunk.to_sse()
        event = "message"
        data = ""
        for line in chunk.strip().splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data += line.split(":", 1)[1].strip()
        events.append((event, json.loads(data) if data else {}))
    return events


def test_match_indexed_tabular_tables_uses_file_and_column_metadata(tmp_path: Path):
    db = _seed_sales_db(tmp_path)

    by_columns = match_indexed_tabular_tables(
        "What was total revenue for Widget in the North region?",
        duckdb_path=db,
    )
    assert by_columns
    assert by_columns[0]["file_path"].endswith("sales_2024.csv")

    by_file = match_indexed_tabular_tables(
        "In support_tickets.csv, how many high priority tickets are open?",
        duckdb_path=db,
    )
    assert by_file
    assert by_file[0]["file_path"].endswith("support_tickets.csv")

    unrelated = match_indexed_tabular_tables(
        "Summarize the employee handbook policy on leave.",
        duckdb_path=db,
    )
    assert unrelated == []

    generic_column_word = match_indexed_tabular_tables(
        "Which story is told in first person about a long journey?",
        duckdb_path=db,
    )
    assert generic_column_word == []

    explanatory = match_indexed_tabular_tables(
        "Why did total revenue for Widget in the North region change?",
        duckdb_path=db,
    )
    assert explanatory == []

    explanatory_file = match_indexed_tabular_tables(
        "How does sales_2024.csv revenue compare across regions?",
        duckdb_path=db,
    )
    assert explanatory_file == []


def test_match_indexed_tabular_tables_rejects_generic_collisions_and_keeps_permit_tables(tmp_path: Path):
    db = tmp_path / "tabular.duckdb"
    init_duckdb(db)
    with open_duckdb(db) as conn:
        conn.execute(
            'CREATE TABLE "tbl_10_patients" '
            '("id" VARCHAR, "address" VARCHAR, "city" VARCHAR, "state" VARCHAR, "gender" VARCHAR, "birthdate" VARCHAR)'
        )
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (10, "C:/docs/synthea_csv/patients.csv", "patients", 1, "{}"),
        )
        conn.execute(
            'CREATE TABLE "tbl_11_open_toronto_permits" '
            '("permit_num" VARCHAR, "permit_status" VARCHAR, "issued_date" VARCHAR, "builder_name" VARCHAR)'
        )
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (11, "C:/docs/open_toronto_permits.csv", "open_toronto_permits", 1, "{}"),
        )
        conn.execute(
            'CREATE TABLE "tbl_12_nyc_dob_permits_sample" '
            '("job_number" VARCHAR, "permit_status" VARCHAR, "issuance_date" VARCHAR, "work_type" VARCHAR, "borough" VARCHAR)'
        )
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (12, "C:/docs/nyc_dob_permits_sample.csv", "nyc_dob_permits_sample", 1, "{}"),
        )
        conn.execute(
            'CREATE TABLE "tbl_13_patient_40d21d8c_entry" '
            '("recorded" VARCHAR, "series" VARCHAR, "code" VARCHAR, "description" VARCHAR)'
        )
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (13, "C:/docs/synthea_fhir/Sharyl439_40d21d8c-1b90-ff08-b28e2da96950.json", "patient_40d21d8c_entry", 1, "{}"),
        )
        conn.execute(
            'CREATE TABLE "tbl_14_open_ottawa_zoning_sample" '
            '("objectid" BIGINT, "uniqueid" VARCHAR, "zone_code" VARCHAR, "zone_main" VARCHAR, '
            '"cons_date" VARCHAR, "zname_en" VARCHAR, "parentzone" VARCHAR, "bylaw_num" VARCHAR)'
        )
        conn.execute(
            "INSERT INTO \"tbl_14_open_ottawa_zoning_sample\" VALUES (1, 'ZN00000664', 'O1', 'O1', 'June 25, 2008', 'Open Space Zones', 'O1', ' ') "
        )
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (14, "C:/docs/open_ottawa_zoning_sample.geojson", "open_ottawa_zoning_sample", 1,
             json.dumps({"UNIQUEID": "UNIQUEID", "ZONE_CODE": "ZONE_CODE", "CONS_DATE": "CONS_DATE"})),
        )

    false_positive_queries = [
        "What property address is inspected in the Sean Fogarty sample report?",
        "What is the email address of the sender of the Enron message with subject \"Winter Ops Meeting\"?",
        "Does HER2 immunoreactivity provide prognostic information in locally advanced urothelial carcinoma patients receiving adjuvant M-VEC chemotherapy?",
        "What science fantasy young adult series, told in first person, has a set of companion books?",
    ]
    for query in false_positive_queries:
        assert match_indexed_tabular_tables(query, duckdb_path=db) == [], query

    nyc_matches = match_indexed_tabular_tables(
        "In the NYC DOB Permit Issuance sample, what is the permit status for job number 440551485 at 148-36 89TH AVENUE?",
        duckdb_path=db,
    )
    assert nyc_matches and nyc_matches[0]["sheet_name"] == "nyc_dob_permits_sample"

    ottawa_matches = match_indexed_tabular_tables(
        "In the Open Ottawa zoning sample, what is the CONS_DATE value for the feature with UNIQUEID ZN00001632?",
        duckdb_path=db,
    )
    assert ottawa_matches and ottawa_matches[0]["sheet_name"] == "open_ottawa_zoning_sample"

    synthea_matches = match_indexed_tabular_tables(
        "For Synthea patient 40d21d8c-1b90-ff08-b28e2da96950, what is the recorded date of birth (YYYY-MM-DD)?",
        duckdb_path=db,
    )
    assert synthea_matches

    toronto_matches = match_indexed_tabular_tables(
        "In the Open Toronto permits dataset, what is the status of building permit 23 116563 BLD at 16 DONALBERT?",
        duckdb_path=db,
    )
    assert toronto_matches and toronto_matches[0]["sheet_name"] == "open_toronto_permits"


def test_find_schema_cards_merges_all_duckdb_columns_and_samples(tmp_path: Path):
    db = tmp_path / "tabular.duckdb"
    init_duckdb(db)
    columns = [f"field_{i}" for i in range(25)]
    with open_duckdb(db) as conn:
        defs = ", ".join(f'"{name}" VARCHAR' for name in columns)
        conn.execute(f'CREATE TABLE "tbl_7_wide" ({defs})')
        values = ", ".join(f"'v{i}'" for i in range(25))
        conn.execute(f'INSERT INTO "tbl_7_wide" VALUES ({values})')
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json) VALUES (?,?,?,?,?)",
            (7, "C:/docs/wide.csv", "wide", 1, json.dumps({name: name.upper() for name in columns})),
        )
    cards = find_schema_cards("What is field_24?", duckdb_path=db, limit=4)

    assert cards
    card = cards[0]
    assert len(card["column_names"]) == 25
    assert "field_24" in card["text"]
    assert 'field_24 (VARCHAR, source header "FIELD_24")' in card["text"]
    assert "FIELD_24 [field_24]" not in card["text"]
    assert "Sample rows:" in card["text"]

    from backend.rag.tabular_planner import _card_column_metadata

    names, headers, _ = _card_column_metadata({
        "text": 'Columns:\n- c_2019 (VARCHAR, source header "2019")'
    })
    assert names == ["c_2019"]
    assert headers == ["2019"]


def test_answer_stream_promotes_direct_lookup_when_table_metadata_matches(tmp_path: Path):
    db = _seed_sales_db(tmp_path)
    svc = RAGService(llm=type("_DisabledLLM", (), {"enabled": False})(), duckdb_path=db)
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters={}, reason="test", domain_hint="general_business")

    async def fake_tabular(message, preset, filters, *, session_id, cancel_check, effort="standard"):
        captured["called"] = True
        captured["effort"] = effort
        yield RagEvent("done", {"ok": True})

    svc.router.route = fake_route
    svc._stream_tabular = fake_tabular

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="What was total revenue for Widget in the North region?")]

    events = _parse_sse(asyncio.run(collect()))
    route = next(data for name, data in events if name == "route")
    assert route["intent"] == "TABULAR_ANALYTICS"
    assert route["thinking_enabled"] is False
    assert route["thinking_level"] == "off"
    assert "indexed table metadata" in route["reason"]
    assert captured.get("called") is True
    assert captured.get("effort") == "standard"


def test_record_matching_ignores_quoted_contract_identifiers_and_classification(tmp_path: Path):
    from backend.rag.tabular_planner import _query_identifiers, _references_table_identity

    contract_q = 'In the contract "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT", what does the contract say about "Renewal Term"?'
    assert _query_identifiers(contract_q) == []
    classification_q = 'Classify the statement about the NDA "1588052992CCTV%20Non%20Disclosure%20Agreement.pdf" as Entailment or Contradiction: "Confidential Information shall only include technical information."'
    assert _query_identifiers(classification_q) == []
    assert match_indexed_tabular_tables(classification_q, duckdb_path=_seed_sales_db(tmp_path)) == []

    card = {"file_path": "C:/docs/open_ottawa_zoning_sample.geojson", "sheet_name": "open_ottawa_zoning_sample", "table_name": "tbl_1_open_ottawa_zoning_sample"}
    assert _references_table_identity("In the Open Ottawa zoning sample, what is the ZONE_CODE?", card)
