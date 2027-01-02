from __future__ import annotations

import asyncio
import json
from pathlib import Path

from backend.rag.events import RagEvent
from backend.rag.prompts import get_domain_preset
from backend.rag.sql_tool import DuckDBSQLTool, validate_read_only_sql
from backend.storage.duckdb_store import get_duckdb_connection
from backend.rag import tabular_answerer as tabular_answerer_module


class FakeSQLLLM:
    def __init__(self):
        self.calls = 0
    async def chat_completion(self, messages, **kwargs):
        self.calls += 1
        class R:
            content = "SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor ORDER BY total DESC"
        return R()


def test_compact_sql_schema_card_puts_canonical_column_first():
    from backend.rag.sql_prompt import _compact_sql_schema_card

    card = {
        "table_name": "tbl_1_sheet1",
        "sheet_name": "Sheet1",
        "file_path": "C:/docs/report.txt",
        "row_count": 4,
        "column_names": ["c_2019", "job__"],
        "column_headers": ["2019", "Job"],
        "column_types": {"c_2019": "VARCHAR", "job__": "VARCHAR"},
    }
    text = _compact_sql_schema_card(card)
    assert 'c_2019 (VARCHAR, source header "2019")' in text
    assert 'job__ (VARCHAR, source header "Job")' in text
    assert "2019 [c_2019]" not in text


def test_sql_validator_blocks_destructive():
    bad = [
        "DROP TABLE tbl_1_sheet1",
        "DELETE FROM tbl_1_sheet1",
        "INSERT INTO tbl_1_sheet1 VALUES (1)",
        "UPDATE tbl_1_sheet1 SET amount=0",
        "ALTER TABLE tbl_1_sheet1 ADD COLUMN x INT",
        "ATTACH 'x.db' as x",
        "DETACH x",
        "COPY tbl_1_sheet1 TO 'x.csv'",
        "TRUNCATE tbl_1_sheet1",
        "MERGE INTO tbl_1_sheet1 USING src ON 1=1",
        "REPLACE INTO tbl_1_sheet1 VALUES (1)",
        "SELECT 1; DROP TABLE tbl_1_sheet1",
        "SELECT * FROM tbl_1_sheet1 -- comment",
        "WITH x AS (DELETE FROM tbl_1_sheet1 RETURNING *) SELECT * FROM x",
    ]
    for q in bad:
        v = validate_read_only_sql(q)
        assert v.ok is False


def test_sql_validator_allows_read_only_functions_and_literals():
    good = [
        "SELECT replace(vendor, 'Acme', 'Beta') AS vendor FROM tbl_1_sheet1",
        "SELECT 'delete' AS action FROM tbl_1_sheet1",
        "WITH totals AS (SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor) SELECT * FROM totals",
        "SELECT vendor FROM tbl_1_sheet1;",
    ]
    for q in good:
        v = validate_read_only_sql(q)
        assert v.ok is True, v.reason


def test_sql_validator_blocks_file_functions_and_disallowed_tables():
    bad = [
        "SELECT * FROM read_csv_auto('C:/secret.csv')",
        "SELECT * FROM read_parquet('C:/secret.parquet')",
        "SELECT * FROM glob('C:/**')",
        "SELECT * FROM query('SELECT * FROM tbl_2_sheet1')",
        "SELECT * FROM 'C:/secret.csv'",
    ]
    for q in bad:
        assert validate_read_only_sql(q).ok is False, q
    assert validate_read_only_sql("SELECT * FROM tbl_2_sheet1", allowed_tables={"tbl_1_sheet1"}).ok is False
    assert validate_read_only_sql("SELECT * FROM tbl_1_sheet1, tbl_2_secret", allowed_tables={"tbl_1_sheet1"}).ok is False
    assert validate_read_only_sql("SELECT * FROM tabular_rows", allowed_tables={"tbl_1_sheet1"}).ok is False
    allowed = [
        "SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor",
        'SELECT vendor FROM "tbl_1_sheet1"',
        "WITH totals AS (SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor) SELECT * FROM totals",
    ]
    for q in allowed:
        v = validate_read_only_sql(q, allowed_tables={"tbl_1_sheet1"})
        assert v.ok is True, (q, v.reason)


def test_sql_tool_enforces_allowed_tables_and_reports_truncation(tmp_path: Path):
    db_path = tmp_path / "tabular.duckdb"
    conn = get_duckdb_connection(db_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0), ('Acme', 50.0), ('Beta', 25.0)")
        conn.execute("CREATE TABLE tbl_2_secret(secret VARCHAR)")
        conn.execute("INSERT INTO tbl_2_secret VALUES ('do not read')")
    finally:
        conn.close()
    tool = DuckDBSQLTool(db_path)
    out = tool.execute_read_only(
        "SELECT vendor, amount FROM tbl_1_sheet1 ORDER BY amount DESC",
        allowed_tables={"tbl_1_sheet1"},
        max_rows=1,
    )
    assert out["row_count"] == 1
    assert out["truncated"] is True
    assert out["rows"][0]["vendor"] == "Acme"
    try:
        tool.execute_read_only("SELECT * FROM tbl_2_secret", allowed_tables={"tbl_1_sheet1"})
        assert False, "disallowed table query should have been rejected"
    except ValueError as exc:
        assert "outside the allowed schema" in str(exc)


def test_sql_tool_executes_read_only_aggregation(tmp_path: Path):
    db_path = tmp_path / "tabular.duckdb"
    conn = get_duckdb_connection(db_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0), ('Acme', 50.0), ('Beta', 25.0)")
    finally:
        conn.close()

    tool = DuckDBSQLTool(db_path)
    out = tool.execute_read_only("SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor ORDER BY total DESC")
    assert out["columns"] == ["vendor", "total"]
    assert out["rows"][0]["vendor"] == "Acme"
    assert float(out["rows"][0]["total"]) == 150.0

    # LLM-assisted path
    res = asyncio.run(tool.answer_with_sql(question="total by vendor", schema_cards=[{"table_name":"tbl_1_sheet1","file_path":"ledger.xlsx","sheet_name":"Sheet1","columns":["vendor","amount"],"sample_rows":[{"vendor":"Acme","amount":100.0}]}], llm_client=FakeSQLLLM()))
    assert res["ok"] is True
    assert res["result"]["rows"][0]["total"] == 150.0


def test_sql_tool_converts_decimal_and_date_values_to_json_safe_types(tmp_path: Path):
    db_path = tmp_path / "tabular.duckdb"
    conn = get_duckdb_connection(db_path)
    try:
        conn.execute("CREATE TABLE tbl_1_money(amount DECIMAL(10,2), booked DATE)")
        conn.execute("INSERT INTO tbl_1_money VALUES (12.50, DATE '2024-01-02'), (7.50, DATE '2024-01-03')")
    finally:
        conn.close()
    out = DuckDBSQLTool(db_path).execute_read_only(
        "SELECT SUM(amount) AS total, MIN(booked) AS first_date FROM tbl_1_money"
    )
    rows = json.loads(json.dumps(out["rows"]))
    assert rows == [{"total": 20, "first_date": "2024-01-02"}]


class FakeSQLChatLLM:
    enabled = True
    def __init__(self, sql: str = "SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor ORDER BY total DESC"):
        self.sql = sql
    async def chat_completion(self, messages, **kwargs):
        sql = self.sql
        class R:
            content = sql
        return R()


def test_rag_service_tabular_stream_executes_validated_sql(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0), ('Acme', 50.0), ('Beta', 25.0)")
    finally:
        conn.close()

    svc = RAGService(llm=FakeSQLChatLLM(), sqlite_path=sqlite_path, duckdb_path=duck_path)
    monkeypatch.setattr(
        tabular_answerer_module,
        "find_schema_cards",
        lambda *args, **kwargs: [{
            "file_id": 1,
            "file_path": str(tmp_path / "ledger.xlsx"),
            "section_header": "Table Schema: Sheet1",
            "text": "Table: Sheet1\nRows: 3\nColumns:\nvendor, amount",
            "table_name": "tbl_1_sheet1",
            "sheet_name": "Sheet1",
        }],
    )

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None


    async def run():
        events = []
        async for ev in svc._stream_tabular("total by vendor", get_domain_preset("general_business"), {}, session_id=None):
            events.append(ev)
        return events

    events = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in asyncio.run(run())]
    joined = "\n".join(events)
    assert "event: sql" in joined
    assert "event: sql_result" in joined
    assert '"vendor": "Acme"' in joined
    assert "event: done" in joined
    assert '"ok": true' in events[-1]


def _parse_sse_event(chunk: str) -> tuple[str, dict]:
    if hasattr(chunk, "to_sse"):
        chunk = chunk.to_sse()
    event = "message"
    data = ""
    for line in chunk.strip().splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data += line.split(":", 1)[1].strip()
    return event, json.loads(data) if data else {}


def test_rag_service_tabular_stream_serializes_decimal_and_cites_referenced_table(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_money(amount DECIMAL(10,2), booked DATE)")
        conn.execute("INSERT INTO tbl_1_money VALUES (12.50, DATE '2024-01-02'), (7.50, DATE '2024-01-03')")
    finally:
        conn.close()

    cards = [
        {
            "file_id": 1,
            "file_path": str(tmp_path / "ledger.xlsx"),
            "section_header": "Table Schema: money",
            "text": "Table: money\nRows: 2\nColumns:\namount, booked",
            "table_name": "tbl_1_money",
            "sheet_name": "money",
        },
        {
            "file_id": 2,
            "file_path": str(tmp_path / "unrelated.xlsx"),
            "section_header": "Table Schema: other",
            "text": "Table: other\nRows: 1\nColumns:\nname",
            "table_name": "tbl_2_other",
            "sheet_name": "other",
        },
    ]
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: cards)

    svc = RAGService(
        llm=FakeSQLChatLLM("SELECT SUM(amount) AS total, MIN(booked) AS first_date FROM tbl_1_money"),
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
    )

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "What is the total amount in the money table?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
            )
        ]

    events = [_parse_sse_event(ev) for ev in asyncio.run(run())]
    names = [name for name, _ in events]
    assert "sql_result" in names
    sql_result = next(data for name, data in events if name == "sql_result")
    assert sql_result["rows"] == [{"total": 20, "first_date": "2024-01-02"}]
    citations = next(data for name, data in events if name == "citations")["citations"]
    assert [c["file_path"] for c in citations] == [str(tmp_path / "ledger.xlsx")]
    assert events[-1][0] == "done"
    assert events[-1][1]["ok"] is True


def test_rag_service_tabular_stream_joins_multiple_clinic_tables(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.rag.tabular_planner import select_tabular_schema_cards
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute('CREATE TABLE "tbl_1_patients" ("id" VARCHAR, "first" VARCHAR, "last" VARCHAR)')
        conn.execute('CREATE TABLE "tbl_2_encounters" ("id" VARCHAR, "patient" VARCHAR, "encounterclass" VARCHAR)')
        conn.execute('CREATE TABLE "tbl_3_conditions" ("patient" VARCHAR, "encounter" VARCHAR, "description" VARCHAR)')
        conn.execute('CREATE TABLE "tbl_4_medications" ("patient" VARCHAR, "encounter" VARCHAR, "description" VARCHAR)')
        conn.execute(
            "INSERT INTO tabular_files(file_id, file_path, sheet_name, row_count, column_headers_json, table_name, dataset_id, dataset_root) VALUES "
            "(1, 'C:/clinic/patients.csv', 'patients', 2, '{}', 'tbl_1_patients', 'ds:clinic', 'C:/clinic'), "
            "(2, 'C:/clinic/encounters.csv', 'encounters', 2, '{}', 'tbl_2_encounters', 'ds:clinic', 'C:/clinic'), "
            "(3, 'C:/clinic/conditions.csv', 'conditions', 2, '{}', 'tbl_3_conditions', 'ds:clinic', 'C:/clinic'), "
            "(4, 'C:/clinic/medications.csv', 'medications', 2, '{}', 'tbl_4_medications', 'ds:clinic', 'C:/clinic')"
        )
        conn.execute("INSERT INTO tbl_1_patients VALUES ('p1', 'Jane', 'Doe'), ('p2', 'John', 'Smith')")
        conn.execute("INSERT INTO tbl_2_encounters VALUES ('e1', 'p1', 'ambulatory'), ('e2', 'p2', 'emergency')")
        conn.execute(
            "INSERT INTO tbl_3_conditions VALUES "
            "('p1', 'e1', 'Essential hypertension (disorder)'), ('p2', 'e2', 'Essential hypertension (disorder)')"
        )
        conn.execute(
            "INSERT INTO tbl_4_medications VALUES "
            "('p1', 'e1', 'lisinopril 10 MG Oral Tablet'), ('p2', 'e2', 'lisinopril 10 MG Oral Tablet')"
        )
    finally:
        conn.close()

    cards = select_tabular_schema_cards(
        "What are the most common medications prescribed to patients diagnosed with Essential hypertension?",
        duckdb_path=duck_path,
    )
    assert {"patients", "encounters", "conditions", "medications"}.issubset({c["sheet_name"] for c in cards})

    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [])
    sql = (
        "SELECT m.description, COUNT(*) AS n "
        "FROM tbl_4_medications m JOIN tbl_3_conditions c ON c.patient = m.patient "
        "WHERE c.description = 'Essential hypertension (disorder)' "
        "GROUP BY m.description ORDER BY n DESC"
    )
    svc = RAGService(
        llm=FakeSQLChatLLM(sql),
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
    )

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "What are the most common medications prescribed to patients diagnosed with Essential hypertension?",
                get_domain_preset("healthcare"),
                {},
                session_id=None,
            )
        ]

    events = [_parse_sse_event(ev) for ev in asyncio.run(run())]
    sql_result = next(data for name, data in events if name == "sql_result")
    assert sql_result["rows"] == [{"description": "lisinopril 10 MG Oral Tablet", "n": 2}]
    citations = next(data for name, data in events if name == "citations")["citations"]
    cited_names = {Path(c["file_path"]).name for c in citations}
    assert {"medications.csv", "conditions.csv"}.issubset(cited_names)
    assert events[-1][0] == "done"
    assert events[-1][1]["ok"] is True


def test_rag_service_tabular_stream_falls_back_when_empty_result_has_no_strong_match(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0)")
    finally:
        conn.close()

    card = {
        "file_id": 1,
        "file_path": str(tmp_path / "unrelated.xlsx"),
        "section_header": "Table Schema: Sheet1",
        "text": "Table: Sheet1\nRows: 1\nColumns:\nvendor, amount",
        "table_name": "tbl_1_sheet1",
        "sheet_name": "Sheet1",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])

    svc = RAGService(
        llm=FakeSQLChatLLM("SELECT amount FROM tbl_1_sheet1 WHERE vendor = 'Missing'"),
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
    )
    called = {"fallback": False}

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard"):
        called["fallback"] = True
        yield RagEvent("done", {"ok": True, "fallback": True})

    svc._stream_direct_lookup = fake_direct

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "What is the amount for Missing in Sheet1?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
            )
        ]

    events = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in asyncio.run(run())]
    assert called["fallback"] is True
    assert all("event: sql_result" not in ev for ev in events)
    assert any("searching local documents instead" in ev for ev in events)


class RepairingSQLChatLLM:
    enabled = True

    def __init__(self):
        self.calls = 0
        self.prompts: list[str] = []

    async def chat_completion(self, messages, **kwargs):
        self.calls += 1
        prompt = str(messages[-1].get("content") or "")
        self.prompts.append(prompt)
        sql_calls = sum(1 for item in self.prompts if "JSON query plan" not in item)
        if "JSON query plan" in prompt:
            content = '{"supported": false}'
        elif sql_calls == 1:
            content = "SELECT amount AS total FROM tbl_1_sheet1 WHERE vendor = 'Missing'"
        else:
            content = "SELECT COUNT(*) AS row_count, SUM(amount) AS total FROM tbl_1_sheet1"
        class R:
            pass
        resp = R()
        resp.content = content
        return resp


def test_rag_service_tabular_retries_identifier_only_for_empty_result(tmp_path: Path, monkeypatch):
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute('CREATE TABLE tbl_1_permits(job__ VARCHAR, permit_status VARCHAR, house__ VARCHAR, street_name VARCHAR)')
        conn.execute("INSERT INTO tbl_1_permits VALUES ('440551485', 'ISSUED', '148-36', '89TH AVENUE')")
    finally:
        conn.close()

    card = {
        "file_id": 1,
        "file_path": str(tmp_path / "nyc_dob_permits_sample.csv"),
        "section_header": "Table Schema: nyc_dob_permits_sample",
        "text": "Table: nyc_dob_permits_sample\nRows: 1",
        "table_name": "tbl_1_permits",
        "sheet_name": "nyc_dob_permits_sample",
        "column_names": ["job__", "permit_status", "house__", "street_name"],
        "column_headers": ["Job Number", "Permit Status", "House Number", "Street Name"],
        "dataset_id": "ds:permits",
        "dataset_root": str(tmp_path),
        "dataset_label": "permits",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda *args, **kwargs: [card])

    class _LLM:
        enabled = True

        def __init__(self):
            self.calls = 0

        async def chat_completion(self, messages, **kwargs):
            self.calls += 1
            prompt = str(messages[-1].get("content") or "")
            if "Result values:" in prompt:
                content = "The permit status is ISSUED in nyc_dob_permits_sample.csv."
            else:
                content = (
                    "SELECT permit_status FROM tbl_1_permits "
                    "WHERE job__ = '440551485' AND house__ = '148' AND street_name LIKE '%89TH%'"
                )
            response = type("R", (), {})()
            response.content = content
            return response

    llm = _LLM()
    svc = RAGService(llm=llm, sqlite_path=sqlite_path, duckdb_path=duck_path)

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "What is the permit status for job number 440551485 at 148-36 89TH AVENUE?",
                get_domain_preset("real_estate_trades"),
                {},
                session_id=None,
            )
        ]

    events = asyncio.run(run())
    joined = "\n".join(ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in events)
    assert llm.calls == 3
    assert '"permit_status": "ISSUED"' in joined
    assert "street_name" not in next(ev for ev in events if ev.name == "sql").data["sql"]
    assert "house__" not in next(ev for ev in events if ev.name == "sql").data["sql"]


def test_rag_service_tabular_retries_no_match_when_entity_matches_exist(tmp_path: Path, monkeypatch):
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute('CREATE TABLE tbl_1_permits(job__ VARCHAR, permit_status VARCHAR, house__ VARCHAR, street_name VARCHAR)')
        conn.execute("INSERT INTO tbl_1_permits VALUES ('440551485', 'ISSUED', '148-36', '89TH AVENUE')")
    finally:
        conn.close()

    card = {
        "file_id": 1,
        "file_path": str(tmp_path / "nyc_dob_permits_sample.csv"),
        "section_header": "Table Schema: nyc_dob_permits_sample",
        "text": "Table: nyc_dob_permits_sample\nRows: 1",
        "table_name": "tbl_1_permits",
        "sheet_name": "nyc_dob_permits_sample",
        "column_names": ["job__", "permit_status", "house__", "street_name"],
        "column_headers": ["Job Number", "Permit Status", "House Number", "Street Name"],
        "column_types": {name: "VARCHAR" for name in ["job__", "permit_status", "house__", "street_name"]},
        "dataset_id": "ds:permits",
        "dataset_root": str(tmp_path),
        "dataset_label": "permits",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda *args, **kwargs: [card])

    class _LLM:
        enabled = True

        def __init__(self):
            self.calls = 0

        async def chat_completion(self, messages, **kwargs):
            self.calls += 1
            prompt = str(messages[-1].get("content") or "")
            if "Result values:" in prompt:
                content = "The permit status is ISSUED in nyc_dob_permits_sample.csv."
            elif self.calls == 1:
                content = "NO_MATCH"
            else:
                content = "SELECT permit_status FROM tbl_1_permits WHERE job__ = '440551485'"
            response = type("R", (), {})()
            response.content = content
            return response

    llm = _LLM()
    svc = RAGService(llm=llm, sqlite_path=sqlite_path, duckdb_path=duck_path)

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "What is the permit status for job number 440551485?",
                get_domain_preset("real_estate_trades"),
                {},
                session_id=None,
            )
        ]

    events = asyncio.run(run())
    joined = "\n".join(ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in events)
    assert llm.calls == 3
    assert '"permit_status": "ISSUED"' in joined


def test_rag_service_tabular_repair_uses_diagnostics_for_empty_result(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0), ('Beta', 50.0)")
    finally:
        conn.close()

    card = {
        "file_id": 1,
        "file_path": str(tmp_path / "ledger.xlsx"),
        "section_header": "Table Schema: Sheet1",
        "text": "Source file: ledger.xlsx\nDuckDB table: tbl_1_sheet1\nTable: Sheet1\nRows: 2\nColumns:\n- vendor (VARCHAR)\n- amount (DOUBLE)",
        "table_name": "tbl_1_sheet1",
        "sheet_name": "Sheet1",
        "column_names": ["vendor", "amount"],
        "column_headers": ["Vendor", "Amount"],
        "dataset_id": "ds:test",
        "dataset_root": str(tmp_path),
        "dataset_label": tmp_path.name,
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda *args, **kwargs: [card])

    llm = RepairingSQLChatLLM()
    svc = RAGService(llm=llm, sqlite_path=sqlite_path, duckdb_path=duck_path)

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "How many rows and what is the total amount in the Sheet1 table?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
            )
        ]

    events = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in asyncio.run(run())]
    joined = "\n".join(events)
    assert llm.calls == 4
    assert "Diagnostics:" in llm.prompts[2]
    assert "Result values:" in llm.prompts[3]
    assert "row_count=2" in llm.prompts[2]
    assert '"total": 150.0' in joined
    assert '"row_count": 2' in joined
    assert "event: done" in joined
    assert '"ok": true' in events[-1]


def test_sql_semantic_issues_catch_temporal_aliases_and_identical_comparisons():
    from backend.rag.sql_tool import sql_semantic_issue

    temporal_max = (
        "SELECT MAX(CASE WHEN description='Systolic Blood Pressure' THEN CAST(value AS DOUBLE) END) AS bp "
        "FROM tbl_10_observations"
    )
    assert "temporal measurement" in sql_semantic_issue(
        temporal_max, "What were the most recent systolic blood pressure observations?"
    )
    temporal_first = (
        "SELECT patient, FIRST(systolic_value) AS earliest FROM tbl_10_observations GROUP BY patient"
    )
    assert "FIRST" in sql_semantic_issue(
        temporal_first, "What was the earliest recorded systolic reading?"
    )
    duplicate_alias = (
        "WITH x AS (SELECT COUNT(*) AS c, (SELECT COUNT(*) FROM t) AS c FROM t) "
        "SELECT c FROM x"
    )
    assert "duplicate" in sql_semantic_issue(duplicate_alias, "How many rows started in 2024 and 2021?")
    identical_comparison = (
        "SELECT AVG(CASE WHEN duration_days IS NOT NULL THEN duration_days END) AS avg_a, "
        "AVG(CASE WHEN duration_days IS NOT NULL THEN duration_days END) AS avg_b FROM t"
    )
    assert "identical" in sql_semantic_issue(
        identical_comparison, "Compare average duration for drug A versus drug B."
    )
    normal = "SELECT COUNT(*) AS n FROM tbl_1_sheet1 WHERE vendor = 'Acme'"
    assert sql_semantic_issue(normal, "How many rows for Acme?") == ""
    date_and_window = (
        "WITH earliest AS ("
        "SELECT patient, MIN(measurement_date) AS first_date FROM tbl_10_observations GROUP BY patient"
        "), ranked AS ("
        "SELECT patient, FIRST_VALUE(systolic_value) OVER (PARTITION BY patient ORDER BY measurement_date) AS first_value "
        "FROM tbl_10_observations"
        ") SELECT * FROM earliest JOIN ranked USING (patient)"
    )
    assert sql_semantic_issue(date_and_window, "What was the earliest recorded systolic reading?") == ""
    unrequested_code = (
        "SELECT COUNT(DISTINCT m.patient) FROM tbl_9_medications m "
        "WHERE m.description = 'lisinopril 10 MG Oral Tablet' AND m.code = 205923"
    )
    assert "unrequested" in sql_semantic_issue(
        unrequested_code,
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many distinct patients were prescribed it?",
    )


def test_sql_resolved_value_guard_rejects_conflicting_description_filters():
    from backend.rag.sql_tool import sql_resolved_value_issue

    hints = (
        "- Mention 'body mass index' in tbl_10_observations: "
        "tbl_10_observations.description = 'Body mass index (BMI) [Ratio]' -> related stored fields from the matched row "
        "(context only; do not add filters for attributes the question did not mention): "
        "'Body mass index (BMI) [Ratio]' has code='39156-5', category='laboratory'\n"
        "- Mention 'bmi' in tbl_10_observations: "
        "tbl_10_observations.description matches one of "
        "('Body mass index (BMI) [Ratio]', 'Body mass index (BMI) [Percentile] Per age and sex')\n"
        "- Mention 'Prediabetes' in tbl_9_conditions: "
        "tbl_9_conditions.description = 'Prediabetes (finding)'"
    )
    bad = (
        "SELECT AVG(TRY_CAST(o.value AS DOUBLE)) FROM tbl_10_observations o "
        "JOIN tbl_9_conditions c ON o.patient = c.patient "
        "WHERE o.description = 'Body Height' AND c.description = 'Prediabetes (finding)'"
    )
    issue = sql_resolved_value_issue(bad, hints)
    assert "Body Height" in issue
    assert "body mass index (bmi) [ratio]" in issue.lower()

    good = (
        "SELECT AVG(TRY_CAST(o.value AS DOUBLE)) FROM tbl_10_observations o "
        "JOIN tbl_9_conditions c ON o.patient = c.patient "
        "WHERE o.description = 'Body mass index (BMI) [Ratio]' "
        "AND c.description = 'Prediabetes (finding)'"
    )
    assert sql_resolved_value_issue(good, hints) == ""

    like_prefix = (
        "SELECT AVG(TRY_CAST(value AS DOUBLE)) FROM tbl_10_observations "
        "WHERE description LIKE '%BMI%'"
    )
    assert sql_resolved_value_issue(like_prefix, hints) == ""

    unqualified_bad = (
        "SELECT AVG(TRY_CAST(value AS DOUBLE)) FROM tbl_10_observations "
        "WHERE description = 'Body Height'"
    )
    assert "conflicts with resolved stored value" in sql_resolved_value_issue(unqualified_bad, hints)

    conditions_bad = (
        "SELECT COUNT(*) FROM tbl_9_conditions WHERE description = 'Body Height'"
    )
    assert "conflicts with resolved stored value" in sql_resolved_value_issue(conditions_bad, hints)

    wrong_code = (
        "SELECT COUNT(*) FROM tbl_10_observations "
        "WHERE description = 'Body Mass Index (BMI) [Ratio]' AND code = '99999-9'"
    )
    code_issue = sql_resolved_value_issue(wrong_code, hints)
    assert "code" in code_issue.lower()
    assert "39156-5" in code_issue.lower()
    assert sql_resolved_value_issue(
        "SELECT COUNT(*) FROM tbl_10_observations WHERE description = 'Body Mass Index (BMI) [Ratio]' AND code = '39156-5'",
        hints,
    ) == ""


def test_diagnostics_identify_zero_match_filters(tmp_path: Path):
    from backend.rag.sql_tool import DuckDBSQLTool

    db_path = tmp_path / "tabular.duckdb"
    conn = get_duckdb_connection(db_path)
    try:
        conn.execute("CREATE TABLE tbl_1_meds(description VARCHAR, code BIGINT)")
        conn.execute("INSERT INTO tbl_1_meds VALUES ('lisinopril 10 MG Oral Tablet', 314076)")
    finally:
        conn.close()
    card = {
        "table_name": "tbl_1_meds",
        "column_names": ["description", "code"],
        "column_types": {"description": "VARCHAR", "code": "BIGINT"},
    }
    diagnostics = DuckDBSQLTool(db_path).diagnose_result(
        "SELECT COUNT(*) AS n FROM tbl_1_meds m WHERE m.code = 205923",
        [card],
        allowed_tables={"tbl_1_meds"},
    )
    assert "Filter tbl_1_meds.code = 205923 matched 0 row(s)" in diagnostics


def test_resolved_zero_result_is_treated_as_suspicious():
    from backend.rag.tabular_answerer import _resolved_result_problem

    hints = "- Mention 'lisinopril 10 MG Oral Tablet' in tbl_1_meds: tbl_1_meds.description = 'lisinopril 10 MG Oral Tablet'"
    assert _resolved_result_problem("zero_result", hints) == "zero_result_with_resolved_matches"
    assert _resolved_result_problem("zero_result", "") == "zero_result"
    assert _resolved_result_problem("empty_result", hints) == "empty_result"


def test_sql_result_problem_classification():
    from backend.rag.sql_tool import classify_result_problem

    assert classify_result_problem(None, "How many rows?") == "execution_error"
    assert classify_result_problem({"columns": ["n"], "rows": []}, "How many rows?") == "empty_result"
    assert classify_result_problem({"columns": ["n"], "rows": [{"n": None}]}, "How many rows?") == "all_null_result"
    assert classify_result_problem(
        {"columns": ["active", "stopped"], "rows": [{"active": 9, "stopped": None}]},
        "How many active versus stopped records?",
    ) == "missing_values"
    assert classify_result_problem(
        {"columns": ["active", "stopped"], "rows": [{"active": 9, "stopped": 480}]},
        "How many active versus stopped records?",
    ) == ""


def test_rag_service_tabular_stream_refuses_analytical_sql_failure_without_retrieval_fallback(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0)")
    finally:
        conn.close()

    card = {
        "file_id": 1,
        "file_path": str(tmp_path / "ledger.xlsx"),
        "section_header": "Table Schema: Sheet1",
        "text": "Table: Sheet1\nRows: 1\nColumns:\nvendor, amount",
        "table_name": "tbl_1_sheet1",
        "sheet_name": "Sheet1",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])

    svc = RAGService(
        llm=FakeSQLChatLLM("DROP TABLE tbl_1_sheet1"),
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
    )
    called = {"fallback": False}

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard"):
        called["fallback"] = True
        yield RagEvent("done", {"ok": True, "fallback": True})

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None
    svc._stream_direct_lookup = fake_direct

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "How many rows are in the Sheet1 table?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
            )
        ]

    events = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in asyncio.run(run())]
    assert called["fallback"] is False
    assert all("event: sql_result" not in ev for ev in events)
    assert any("could not compute" in ev for ev in events)
    assert "fallback_blocked" in events[-1]


def test_sql_helpers_handle_non_finite_duplicate_and_derived_cases():
    from backend.rag.sql_prompt import _format_sql_value
    from backend.rag.sql_tool import (
        calculation_guidance,
        classify_result_problem,
        dedupe_result_rows,
        identifier_only_sql,
        sql_semantic_issue,
    )

    assert classify_result_problem({"columns": ["x"], "rows": [{"x": float("inf")}]}, "what is x") == "non_finite_result"
    rows = [{"n": -1266}, {"n": -1266}]
    assert dedupe_result_rows(rows) == [{"n": -1266}]
    q = "How much did net financing costs increase by between 2018 and 2019?"
    assert _format_sql_value(-1266, "n", q) == "1,266"
    assert _format_sql_value("-1266.0", "n", q) == "1,266"
    assert _format_sql_value("£-1,266.0", "n", q) == "£1,266"
    assert _format_sql_value(24.69, "pct", "what percentage of total comes from canada?") == "24.69%"
    assert _format_sql_value("24.69%", "pct", "what percentage of total comes from canada?") == "24.69%"
    per_q = "what is the average payment volume per transaction for american express?"
    issue = sql_semantic_issue("SELECT AVG(payments) AS average_payment_volume_per_transaction FROM t", per_q)
    assert "divide" in issue
    percent_guidance = calculation_guidance("what percentage of revenue comes from widgets?")
    assert "denominator" in percent_guidance
    assert "subtotal" in percent_guidance.lower()
    assert "average per" in calculation_guidance(per_q).lower() or "per unit" in calculation_guidance(per_q).lower()
    total_guidance = calculation_guidance("What was the combined total across 2018 and 2019?")
    assert "multiple periods" in total_guidance.lower()

    assert "constant literal" in sql_semantic_issue("SELECT 'ISSUED' AS permit_status", "What is the permit status?")
    assert "constant literal" in sql_semantic_issue("SELECT 0.0 AS percentage", "What is the percentage?")
    assert "numeric" in sql_semantic_issue(
        "SELECT CAST(-1266.0 AS VARCHAR) AS increase FROM tbl_1_sheet1",
        "How much did costs increase by?",
    )

    sql = (
        "SELECT permit_status FROM tbl_1_nyc_dob_permits_sample "
        "WHERE job__ = '440551485' AND street_name LIKE '%89TH%' AND house__ = '148-36'"
    )
    retry_sql = identifier_only_sql(sql, ["440551485"])
    assert "job__ = '440551485'" in retry_sql
    assert "street_name" not in retry_sql
    assert "house__" not in retry_sql


def test_json_safe_value_converts_non_finite_floats_to_strings():
    from backend.rag.sql_tool import _json_safe_value

    assert _json_safe_value(float("inf")) == "inf"
    assert _json_safe_value(float("nan")) == "nan"
    assert _json_safe_value(1.5) == 1.5


def test_build_sql_user_prompt_fits_context_with_many_schema_cards():
    from backend.rag.sql_prompt import _prompt_token_estimate, build_sql_user_prompt
    from backend.rag.sql_tool import SQL_SYSTEM_PROMPT

    cards = []
    for index in range(20):
        column_names = [f"column_{col}" for col in range(60)]
        cards.append({
            "file_id": index + 1,
            "file_path": rf"C:\data\dataset\table_{index}.csv",
            "table_name": f"tbl_{index}_table_{index}",
            "sheet_name": f"table_{index}",
            "row_count": 5000,
            "column_names": column_names,
            "column_headers": [f"Column {col}" for col in range(60)],
            "column_types": {name: "VARCHAR" for name in column_names},
            "profiles": {
                name: {
                    "distinct_count": 120,
                    "null_count": 3,
                    "top_values": [{"value": f"value-{row}", "count": row} for row in range(6)],
                }
                for name in column_names
            },
            "row_labels": [f"row label {row} with descriptive text" for row in range(120)],
            "context_text": "long context " * 60,
            "sample_rows": ['{"column_0": "' + ("sample " * 40) + '"}'] * 2,
        })
    user = build_sql_user_prompt(
        message="How many rows are in the dataset?",
        dataset_root=r"C:\data\dataset",
        schema_cards=cards,
        rel_text="tbl_0 joins tbl_1 on column_0",
        entity_hints="Resolved value: Acme Corp",
        guidance="Use COUNT(*) for row counts.",
        n_ctx=8192,
        max_tokens=1200,
    )
    total_prompt_tokens = _prompt_token_estimate(SQL_SYSTEM_PROMPT) + _prompt_token_estimate(user)
    assert total_prompt_tokens <= 8192 - 1200
    assert "How many rows are in the dataset?" in user
    assert "tbl_0_table_0" in user
    assert "tbl_19_table_19" in user


def test_rag_service_tabular_stream_refuses_when_sql_generation_request_fails(tmp_path: Path, monkeypatch):
    from backend.rag import service as service_module
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    class RaisingChatLLM:
        enabled = True

        async def chat_completion(self, messages, **kwargs):
            raise RuntimeError("Local model request failed (400): request (24185 tokens) exceeds the available context size (8192 tokens)")

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0)")
    finally:
        conn.close()

    card = {
        "file_id": 1,
        "file_path": str(tmp_path / "ledger.xlsx"),
        "section_header": "Table Schema: Sheet1",
        "text": "Table: Sheet1\nRows: 1\nColumns:\nvendor, amount",
        "table_name": "tbl_1_sheet1",
        "sheet_name": "Sheet1",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])

    svc = RAGService(llm=RaisingChatLLM(), sqlite_path=sqlite_path, duckdb_path=duck_path)

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "How many rows are in the Sheet1 table?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
            )
        ]

    events = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in asyncio.run(run())]
    assert any("could not compute" in ev for ev in events)
    assert "fallback_blocked" in events[-1]
    assert "sql_generation_failed" in events[-1]


def test_temporal_preflight_allows_later_min_when_baseline_is_date_ordered():
    from backend.rag.sql_tool import sql_semantic_issue

    question = (
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many distinct patients were prescribed it, "
        "and how many had a later systolic blood pressure observation lower than their earliest recorded systolic reading?"
    )
    sql = (
        "WITH readings AS ("
        "SELECT patient, CAST(date AS TIMESTAMP) AS dt, TRY_CAST(value AS DOUBLE) AS systolic "
        "FROM tbl_2_obs WHERE description = 'Systolic Blood Pressure'"
        "), ranked AS ("
        "SELECT patient, dt, systolic, ROW_NUMBER() OVER (PARTITION BY patient ORDER BY dt) AS rn FROM readings"
        "), later AS ("
        "SELECT patient, MIN(systolic) AS min_later FROM ranked WHERE rn > 1 GROUP BY patient"
        ") SELECT COUNT(*) AS n FROM later"
    )
    assert sql_semantic_issue(sql, question) == ""
    direct = "SELECT MIN(value) AS earliest FROM tbl_2_obs WHERE description = 'Systolic Blood Pressure'"
    assert "without a date-ordered selection" in sql_semantic_issue(direct, question)


def test_sql_tool_explain_read_only_catches_binder_errors_and_cross_products(tmp_path: Path):
    from backend.storage.duckdb_store import get_duckdb_connection

    db_path = tmp_path / "tabular.duckdb"
    conn = get_duckdb_connection(db_path)
    try:
        conn.execute("CREATE TABLE a(id VARCHAR, v DOUBLE)")
        conn.execute("CREATE TABLE b(id VARCHAR, w DOUBLE)")
    finally:
        conn.close()
    tool = DuckDBSQLTool(db_path)
    assert tool.explain_read_only("SELECT a.id, a.v FROM a")["ok"] is True
    missing = tool.explain_read_only("SELECT a.nope FROM a")
    assert missing["ok"] is False
    assert "nope" in missing["error"]
    cross = tool.explain_read_only("SELECT * FROM a, b")
    assert cross["ok"] is True
    assert cross["has_cross_product"] is True


def test_split_compound_question_preserves_shared_prefix():
    from backend.rag.tabular_answerer import _split_compound_question

    question = (
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many distinct patients were prescribed it, "
        "and how many had a later systolic blood pressure observation lower than their earliest recorded systolic reading?"
    )
    parts = _split_compound_question(question)
    assert len(parts) == 2
    assert parts[0].endswith("prescribed it?")
    assert parts[1].startswith("Among patients prescribed lisinopril 10 MG Oral Tablet,")
    assert "later systolic blood pressure" in parts[1]


def test_standalone_question_allows_internal_pronouns_but_rewrites_short_followups():
    from backend.rag.conversation import _is_standalone_query

    question = (
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many distinct patients were prescribed it, "
        "and how many had a later systolic blood pressure observation lower than their earliest recorded systolic reading?"
    )
    assert _is_standalone_query(question) is True
    assert _is_standalone_query("How many patients were prescribed it?") is False
    assert _is_standalone_query("What was their total?") is False
    assert _is_standalone_query("How many of those patients were born before 1960?") is False


def test_rag_service_decomposes_prefixed_compound_question(tmp_path: Path, monkeypatch):
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_meds(patient VARCHAR, description VARCHAR)")
        conn.execute("CREATE TABLE tbl_2_obs(patient VARCHAR, description VARCHAR, date VARCHAR, value VARCHAR)")
        conn.execute(
            "INSERT INTO tbl_1_meds VALUES ('p1', 'lisinopril 10 MG Oral Tablet'), ('p2', 'lisinopril 10 MG Oral Tablet')"
        )
        conn.execute(
            "INSERT INTO tbl_2_obs VALUES "
            "('p1', 'Systolic Blood Pressure', '2024-01-01', '140'), "
            "('p1', 'Systolic Blood Pressure', '2024-02-01', '130'), "
            "('p2', 'Systolic Blood Pressure', '2024-01-01', '150'), "
            "('p2', 'Systolic Blood Pressure', '2024-02-01', '155')"
        )
    finally:
        conn.close()

    class CompoundLLM:
        enabled = True
        calls = 0

        async def chat_completion(self, messages, **kwargs):
            self.calls += 1
            content = str(messages[-1].get("content") or "")
            if "how many distinct patients" in content:
                sql = (
                    "SELECT COUNT(DISTINCT patient) AS patient_count FROM tbl_1_meds "
                    "WHERE description = 'lisinopril 10 MG Oral Tablet'"
                )
            elif "later systolic blood pressure" in content:
                sql = (
                    "WITH ranked AS ("
                    "SELECT patient, TRY_CAST(value AS DOUBLE) AS v, "
                    "ROW_NUMBER() OVER (PARTITION BY patient ORDER BY CAST(date AS TIMESTAMP)) AS rn "
                    "FROM tbl_2_obs WHERE description = 'Systolic Blood Pressure'"
                    ") SELECT COUNT(DISTINCT a.patient) AS lower_count FROM ranked a JOIN ranked b "
                    "ON a.patient = b.patient WHERE b.rn = 1 AND a.rn > 1 AND a.v < b.v"
                )
            else:
                sql = "The result is 2 and 1."
            class R:
                pass
            r = R()
            r.content = sql
            return r

    cards = [
        {
            "file_id": 1,
            "file_path": str(tmp_path / "meds.csv"),
            "section_header": "Table Schema: meds",
            "text": "meds",
            "table_name": "tbl_1_meds",
            "sheet_name": "meds",
            "column_names": ["patient", "description"],
            "column_headers": ["patient", "description"],
            "column_types": {"patient": "VARCHAR", "description": "VARCHAR"},
        },
        {
            "file_id": 2,
            "file_path": str(tmp_path / "obs.csv"),
            "section_header": "Table Schema: obs",
            "text": "obs",
            "table_name": "tbl_2_obs",
            "sheet_name": "obs",
            "column_names": ["patient", "description", "date", "value"],
            "column_headers": ["patient", "description", "date", "value"],
            "column_types": {
                "patient": "VARCHAR", "description": "VARCHAR", "date": "VARCHAR", "value": "VARCHAR",
            },
        },
    ]
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: cards)
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda *args, **kwargs: cards)

    svc = RAGService(llm=CompoundLLM(), sqlite_path=sqlite_path, duckdb_path=duck_path)

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    question = (
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many distinct patients were prescribed it, "
        "and how many had a later systolic blood pressure observation lower than their earliest recorded systolic reading?"
    )

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                question, get_domain_preset("general_business"), {}, session_id=None
            )
        ]

    events = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in asyncio.run(run())]
    joined = "\n".join(events)
    assert "patient_count" in joined
    assert "lower_count" in joined
    assert '"ok": true' in events[-1]
    assert "fallback_blocked" not in events[-1]


def test_resolve_tabular_scope_relaxes_stale_document_file_type_filter(monkeypatch):
    card = {
        "file_id": 1,
        "file_path": "C:/clinic_records/medications.csv",
        "section_header": "Table Schema: medications",
        "text": "medications",
        "table_name": "tbl_1_medications",
        "sheet_name": "medications",
        "column_names": ["patient", "description"],
        "column_headers": ["patient", "description"],
        "column_types": {"patient": "VARCHAR", "description": "VARCHAR"},
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda *args, **kwargs: [card])

    class _Svc:
        duckdb_path = None

        def _collection_mention_scores(self, query, groups):
            return {}

        async def _dataset_evidence_scores(self, message, preset, filters, candidate_roots):
            return {}

    result = asyncio.run(
        tabular_answerer_module._resolve_tabular_scope(
            _Svc(),
            "How many rows are in the medications table?",
            get_domain_preset("general_business"),
            {"file_type": "eml"},
        )
    )
    assert result["cards"]
    assert result["cards"][0]["table_name"] == "tbl_1_medications"


def test_compound_dependency_detection_distinguishes_result_references():
    from backend.rag.tabular_answerer import _compound_part_depends_on_previous

    assert _compound_part_depends_on_previous(
        "For encounters with a diagnosis of Acute bronchitis (disorder), what is its average BASE_COST?",
        1,
    ) is True
    assert _compound_part_depends_on_previous(
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many had a later systolic blood pressure "
        "observation lower than their earliest recorded systolic reading?",
        1,
    ) is False
    assert _compound_part_depends_on_previous("What is the first part?", 0) is False


def test_temporal_row_number_cte_validation_rejects_unfiltered_baseline():
    from backend.rag.sql_tool import sql_semantic_issue

    question = (
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many had a later systolic blood pressure "
        "observation lower than their earliest recorded systolic reading?"
    )
    flawed = (
        "WITH earliest_bp AS ("
        "SELECT patient, date, value AS earliest_value, "
        "ROW_NUMBER() OVER (PARTITION BY patient ORDER BY CAST(date AS DATE)) AS rn "
        "FROM tbl_obs WHERE description = 'Systolic Blood Pressure'"
        ") SELECT COUNT(DISTINCT eb.patient) FROM earliest_bp eb"
    )
    issue = sql_semantic_issue(flawed, question)
    assert "ROW_NUMBER" in issue
    assert "rn = 1" in issue
    valid = (
        "WITH earliest_bp AS ("
        "SELECT patient, date, value AS earliest_value, "
        "ROW_NUMBER() OVER (PARTITION BY patient ORDER BY CAST(date AS DATE)) AS rn "
        "FROM tbl_obs WHERE description = 'Systolic Blood Pressure'"
        ") SELECT COUNT(DISTINCT eb.patient) FROM earliest_bp eb WHERE eb.rn = 1"
    )
    assert sql_semantic_issue(valid, question) == ""


def test_dependent_compound_part_receives_bound_result_and_metric_focus(tmp_path: Path, monkeypatch):
    from backend.rag.service import RAGService
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_conditions(encounter VARCHAR, description VARCHAR)")
        conn.execute("CREATE TABLE tbl_2_procedures(encounter VARCHAR, description VARCHAR, base_cost DOUBLE)")
        conn.execute("CREATE TABLE tbl_3_encounters(id VARCHAR, base_encounter_cost DOUBLE)")
        conn.execute(
            "INSERT INTO tbl_1_conditions VALUES "
            "('e1', 'Acute bronchitis (disorder)'), ('e2', 'Acute bronchitis (disorder)')"
        )
        conn.execute(
            "INSERT INTO tbl_2_procedures VALUES "
            "('e1', 'Measurement of respiratory function (procedure)', 300), "
            "('e2', 'Measurement of respiratory function (procedure)', 400), "
            "('e2', 'Other procedure', 50)"
        )
        conn.execute("INSERT INTO tbl_3_encounters VALUES ('e1', 85), ('e2', 85)")
    finally:
        conn.close()

    class DependentLLM:
        enabled = True

        def __init__(self):
            self.prompts: list[str] = []

        async def chat_completion(self, messages, **kwargs):
            prompt = str(messages[-1].get("content") or "")
            self.prompts.append(prompt)
            if "JSON query plan" in prompt:
                content = '{"supported": false}'
            elif "its average BASE_COST" in prompt:
                content = (
                    "SELECT AVG(p.base_cost) AS avg_base_cost FROM tbl_2_procedures p "
                    "WHERE p.description = 'Measurement of respiratory function (procedure)' "
                    "AND p.encounter IN (SELECT encounter FROM tbl_1_conditions "
                    "WHERE description = 'Acute bronchitis (disorder)')"
                )
            elif "most frequently performed" in prompt:
                content = (
                    "SELECT p.description AS procedure_name, COUNT(*) AS frequency "
                    "FROM tbl_2_procedures p JOIN tbl_1_conditions c ON c.encounter = p.encounter "
                    "WHERE c.description = 'Acute bronchitis (disorder)' "
                    "GROUP BY p.description ORDER BY frequency DESC LIMIT 1"
                )
            else:
                content = "The most frequent procedure had an average BASE_COST of 350."
            response = type("R", (), {})()
            response.content = content
            return response

    cards = [
        {
            "file_id": 1,
            "file_path": str(tmp_path / "conditions.csv"),
            "section_header": "Table Schema: conditions",
            "text": "conditions",
            "table_name": "tbl_1_conditions",
            "sheet_name": "conditions",
            "column_names": ["encounter", "description"],
            "column_headers": ["Encounter", "Description"],
            "column_types": {"encounter": "VARCHAR", "description": "VARCHAR"},
        },
        {
            "file_id": 2,
            "file_path": str(tmp_path / "procedures.csv"),
            "section_header": "Table Schema: procedures",
            "text": "procedures",
            "table_name": "tbl_2_procedures",
            "sheet_name": "procedures",
            "column_names": ["encounter", "description", "base_cost"],
            "column_headers": ["Encounter", "Description", "BASE_COST"],
            "column_types": {"encounter": "VARCHAR", "description": "VARCHAR", "base_cost": "DOUBLE"},
        },
        {
            "file_id": 3,
            "file_path": str(tmp_path / "encounters.csv"),
            "section_header": "Table Schema: encounters",
            "text": "encounters",
            "table_name": "tbl_3_encounters",
            "sheet_name": "encounters",
            "column_names": ["id", "base_encounter_cost"],
            "column_headers": ["Id", "BASE_ENCOUNTER_COST"],
            "column_types": {"id": "VARCHAR", "base_encounter_cost": "DOUBLE"},
        },
    ]
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: cards)
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda *args, **kwargs: cards)

    llm = DependentLLM()
    svc = RAGService(llm=llm, sqlite_path=sqlite_path, duckdb_path=duck_path)

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    question = (
        "For encounters with a diagnosis of Acute bronchitis (disorder), which procedure is most frequently "
        "performed at the same encounter, and what is its average BASE_COST?"
    )

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                question, get_domain_preset("general_business"), {}, session_id=None
            )
        ]

    events = asyncio.run(run())
    sse = [ev.to_sse() if hasattr(ev, "to_sse") else ev for ev in events]
    joined = "\n".join(sse)
    part2_prompts = [
        p for p in llm.prompts
        if "its average BASE_COST" in p and ("Column matching hints" in p or "Resolved entity matches" in p)
    ]
    assert part2_prompts
    assert "Measurement of respiratory function (procedure)" in part2_prompts[-1]
    assert "tbl_2_procedures.base_cost" in part2_prompts[-1]
    assert "Focus tables" in part2_prompts[-1]
    assert "350" in joined
    assert "fallback_blocked" not in events[-1].to_sse()


def test_temporal_row_number_validation_allows_multiple_rank_columns_in_scalar_subqueries():
    from backend.rag.sql_tool import sql_semantic_issue

    question = "For patient X, what were the earliest and most recent hemoglobin A1c observations and dates?"
    sql = (
        "WITH observations AS ("
        "SELECT date, value, ROW_NUMBER() OVER (PARTITION BY patient ORDER BY CAST(date AS DATE)) AS rn_earliest, "
        "ROW_NUMBER() OVER (PARTITION BY patient ORDER BY CAST(date AS DATE) DESC) AS rn_latest "
        "FROM tbl_obs WHERE patient = 'p1'"
        ") SELECT "
        "(SELECT value FROM observations WHERE rn_earliest = 1) AS earliest_value, "
        "(SELECT (SELECT value FROM observations WHERE rn_latest = 1) FROM observations LIMIT 1) AS latest_value"
    )
    assert sql_semantic_issue(sql, question) == ""


def test_sql_semantic_issue_does_not_mark_exists_case_expression_constant():
    from backend.rag.sql_tool import sql_semantic_issue

    sql = (
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM tbl_allergies a WHERE a.patient = 'p1') "
        "THEN 'Yes' ELSE 'No' END AS has_allergies, "
        "COUNT(CASE WHEN c.stop IS NULL THEN 1 END) AS active_care_plans "
        "FROM tbl_careplans c WHERE c.patient = 'p1'"
    )
    assert sql_semantic_issue(sql, "Does patient p1 have any documented allergies, and how many active care plans are recorded?") == ""


def test_resolved_value_guard_respects_quoted_table_qualifiers():
    from backend.rag.sql_tool import sql_resolved_value_issue

    hints = (
        "- Mention 'body mass index' in tbl_2_obs: tbl_2_obs.description = 'Body mass index (BMI) [Ratio]'\n"
        "- Mention 'Diabetes' in tbl_1_conditions: tbl_1_conditions.description matches one of "
        "('Diabetes mellitus type 2 (disorder)', 'Prediabetes (finding)')"
    )
    sql = (
        'SELECT AVG(TRY_CAST(t2."value" AS DOUBLE)) FROM "tbl_1_conditions" t1 '
        'INNER JOIN "tbl_2_obs" t2 ON t1."patient" = t2."patient" '
        'WHERE t1."description" IN (\'Diabetes mellitus type 2 (disorder)\', \'Prediabetes (finding)\') '
        'AND t2."description" = \'Body mass index (BMI) [Ratio]\''
    )
    assert sql_resolved_value_issue(sql, hints) == ""


def test_sql_required_value_issue_requires_bound_filter():
    from backend.rag.sql_tool import sql_required_value_issue

    required = [{"table": "tbl_2_procedures", "column": "description", "values": ["Measurement of respiratory function (procedure)"]}]
    missing = "SELECT AVG(base_cost) FROM tbl_2_procedures p WHERE p.reasondescription = 'Acute bronchitis (disorder)'"
    assert "must filter tbl_2_procedures.description" in sql_required_value_issue(missing, required)
    good = "SELECT AVG(base_cost) FROM tbl_2_procedures p WHERE p.description = 'Measurement of respiratory function (procedure)'"
    assert sql_required_value_issue(good, required) == ""
