from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from backend.rag import tabular_answerer as tabular_answerer_module
from backend.rag.prompts import get_domain_preset
from backend.rag.tabular_cleanup import cleanup_sql_answer, format_sql_result
from backend.storage.duckdb_store import get_duckdb_connection
from backend.storage.sqlite_store import init_sqlite

CITATIONS = [{
    "file_id": 7,
    "file_path": "C:/docs/conditions.csv",
    "page_number": 0,
    "chunk_id": "schema:tbl_1_conditions",
}]
MARKER = "[[cite:7:0:schema:tbl_1_conditions]]"


class _FakeCleanupLLM:
    enabled = True

    def __init__(self, content: str):
        self.content = content
        self.messages: list[dict[str, str]] = []
        self.kwargs: dict = {}

    async def chat_completion(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        class Response:
            content = self.content
        return Response()


def test_format_sql_result_is_plain_language_and_humanizes_columns():
    text = format_sql_result(
        question="How many new Essential hypertension (disorder) diagnoses started in 2020 and 2022?",
        columns=["new_diagnoses_count"],
        rows=[{"new_diagnoses_count": 5}],
        citations=CITATIONS,
    )
    assert "SQL" not in text
    assert "Columns:" not in text
    assert "New diagnoses count is 5 in conditions.csv." in text
    assert text.endswith(MARKER)


def test_format_sql_result_lists_multiple_rows_without_sql_scaffolding():
    text = format_sql_result(
        question="total by vendor",
        columns=["vendor", "total"],
        rows=[{"vendor": "Acme", "total": 150}, {"vendor": "Beta", "total": 25}],
        citations=[{
            "file_id": 1,
            "file_path": "C:/docs/ledger.xlsx",
            "page_number": 0,
            "chunk_id": "schema:tbl_1_sheet1",
        }],
    )
    assert text.startswith("From ledger.xlsx (2 results): [[cite:1:0:schema:tbl_1_sheet1]]")
    assert "- vendor: Acme; total: 150" in text
    assert "- vendor: Beta; total: 25" in text
    assert "SQL result for" not in text


MULTI_ROWS = [
    {"year": 2020, "diagnoses": 5},
    {"year": 2022, "diagnoses": 3},
]


def test_cleanup_uses_compact_llm_for_single_row_result():
    llm = _FakeCleanupLLM("There were 5 new diagnoses started in 2020 and 2022 in conditions.csv.")
    answer = asyncio.run(cleanup_sql_answer(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["new_diagnoses_count"],
        rows=[{"new_diagnoses_count": 5}],
        citations=CITATIONS,
        llm=llm,
    ))
    assert answer == f"There were 5 new diagnoses started in 2020 and 2022 in conditions.csv. {MARKER}"
    assert llm.kwargs["max_tokens"] == 128
    assert llm.kwargs["enable_thinking"] is False
    assert "one computed local result row" in llm.messages[0]["content"]
    assert "Result values:" in llm.messages[1]["content"]
    assert "new diagnoses count [new_diagnoses_count]: 5" in llm.messages[1]["content"]


def test_cleanup_single_row_rejects_invented_values_and_falls_back():
    llm = _FakeCleanupLLM("There were 7 new diagnoses in conditions.csv.")
    answer = asyncio.run(cleanup_sql_answer(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["new_diagnoses_count"],
        rows=[{"new_diagnoses_count": 5}],
        citations=CITATIONS,
        llm=llm,
    ))
    assert answer == f"New diagnoses count is 5 in conditions.csv. {MARKER}"


def test_cleanup_pass_uses_llm_natural_answer_and_appends_citation():
    llm = _FakeCleanupLLM("In 2020 there were 5 diagnoses and in 2022 there were 3 in conditions.csv.")
    answer = asyncio.run(cleanup_sql_answer(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["year", "diagnoses"],
        rows=MULTI_ROWS,
        citations=CITATIONS,
        llm=llm,
    ))
    assert answer == f"In 2020 there were 5 diagnoses and in 2022 there were 3 in conditions.csv. {MARKER}"
    assert llm.kwargs["max_tokens"] == 320
    assert llm.messages[0]["role"] == "system"
    assert "Result values:" in llm.messages[1]["content"]
    assert "diagnoses [diagnoses]: 5" in llm.messages[1]["content"]


def test_cleanup_pass_rejects_invented_values_and_falls_back():
    llm = _FakeCleanupLLM("In 2020 there were 7 diagnoses and in 2022 there were 3 in conditions.csv.")
    answer = asyncio.run(cleanup_sql_answer(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["year", "diagnoses"],
        rows=MULTI_ROWS,
        citations=CITATIONS,
        llm=llm,
    ))
    expected = format_sql_result(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["year", "diagnoses"],
        rows=MULTI_ROWS,
        citations=CITATIONS,
    )
    assert answer == expected
    assert "There were 7" not in answer


def test_cleanup_pass_falls_back_when_llm_fails_or_changes_citation():
    class FailingLLM:
        enabled = True

        async def chat_completion(self, messages, **kwargs):
            raise RuntimeError("local model failed")

    expected = format_sql_result(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["year", "diagnoses"],
        rows=MULTI_ROWS,
        citations=CITATIONS,
    )
    answer = asyncio.run(cleanup_sql_answer(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["year", "diagnoses"],
        rows=MULTI_ROWS,
        citations=CITATIONS,
        llm=FailingLLM(),
    ))
    assert answer == expected

    wrong_cite = _FakeCleanupLLM("In 2020 there were 5 diagnoses and in 2022 there were 3 in conditions.csv. [[cite:99:0:other]]")
    answer = asyncio.run(cleanup_sql_answer(
        question="How many new diagnoses started in 2020 and 2022?",
        columns=["year", "diagnoses"],
        rows=MULTI_ROWS,
        citations=CITATIONS,
        llm=wrong_cite,
    ))
    assert answer == expected


def test_tabular_stream_emits_cleaned_answer(tmp_path: Path, monkeypatch):
    from backend.rag.service import RAGService

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_conditions(new_diagnoses_count BIGINT)")
        conn.execute("INSERT INTO tbl_1_conditions VALUES (5)")
    finally:
        conn.close()

    card = {
        "file_id": 7,
        "file_path": str(tmp_path / "conditions.csv"),
        "section_header": "Table Schema: conditions",
        "text": "Table: conditions\nRows: 1\nColumns:\nnew_diagnoses_count",
        "table_name": "tbl_1_conditions",
        "sheet_name": "conditions",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])

    class SequencedLLM:
        enabled = True

        def __init__(self):
            self.calls = 0
            self.sql_calls = 0
            self.kwargs: list[dict] = []

        async def chat_completion(self, messages, **kwargs):
            self.calls += 1
            self.kwargs.append(kwargs)
            prompt = str(messages[-1].get("content") or "")
            if "JSON query plan" in prompt:
                content = '{"supported": false}'
            else:
                self.sql_calls += 1
                if self.sql_calls == 1:
                    content = "SELECT new_diagnoses_count FROM tbl_1_conditions"
                else:
                    content = "There were 5 new diagnoses started in 2020 and 2022 in conditions.csv."
            return SimpleNamespace(content=content)

    class FakeContext:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeContext()

    llm = SequencedLLM()
    svc = RAGService(llm=llm, sqlite_path=sqlite_path, duckdb_path=duck_path)
    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None

    async def run():
        return [
            event
            async for event in svc._stream_tabular(
                "How many new Essential hypertension (disorder) diagnoses started in 2020 and 2022?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
            )
        ]

    events = asyncio.run(run())
    token = next(event for event in events if event.name == "token")
    assert token.data["text"] == f"There were 5 new diagnoses started in 2020 and 2022 in conditions.csv. {MARKER}"
    assert "SQL result for" not in token.data["text"]
    assert llm.calls == 3
    assert llm.kwargs[2]["max_tokens"] == 128
    done = next(event for event in events if event.name == "done")
    assert isinstance(done.data.get("cleanup_seconds"), float)
