from __future__ import annotations

import asyncio
import json
from pathlib import Path

from backend.rag.router import RouteDecision
from backend.rag.service import RAGService, find_schema_cards, match_indexed_tabular_tables
from backend.storage.duckdb_store import init_duckdb, open_duckdb
from backend.storage.lancedb_store import init_lancedb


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
    lance_dir = tmp_path / "lancedb_data"
    init_lancedb(lance_dir)

    cards = find_schema_cards("What is field_24?", lancedb_dir=lance_dir, duckdb_path=db, limit=4)

    assert cards
    card = cards[0]
    assert len(card["column_names"]) == 25
    assert "field_24" in card["text"]
    assert "Sample rows:" in card["text"]


def test_answer_stream_promotes_direct_lookup_when_table_metadata_matches(tmp_path: Path):
    db = _seed_sales_db(tmp_path)
    svc = RAGService(llm=type("_DisabledLLM", (), {"enabled": False})(), duckdb_path=db)
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters={}, reason="test", domain_hint="general_business")

    async def fake_tabular(message, preset, filters, *, session_id, cancel_check, enable_thinking=True):
        captured["called"] = True
        captured["enable_thinking"] = enable_thinking
        yield 'event: done\ndata: {"ok": true}\n\n'

    svc.router.route = fake_route
    svc._stream_tabular = fake_tabular

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="What was total revenue for Widget in the North region?")]

    events = _parse_sse(asyncio.run(collect()))
    route = next(data for name, data in events if name == "route")
    assert route["intent"] == "TABULAR_ANALYTICS"
    assert route["thinking_enabled"] is True
    assert "indexed table metadata" in route["reason"]
    assert captured.get("called") is True
    assert captured.get("enable_thinking") is True
