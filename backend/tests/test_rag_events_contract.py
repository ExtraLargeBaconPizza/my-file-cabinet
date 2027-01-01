from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from backend.rag import service as service_module
from backend.rag.events import RagEvent
from backend.rag.grounding import AnswerVerifier
from backend.rag.prompts import get_domain_preset
from backend.rag.router import RouteDecision
from backend.rag.service import RAGService
from backend.storage.duckdb_store import get_duckdb_connection
from backend.storage.sqlite_store import add_watched_folder, get_connection, init_sqlite
from backend.rag import tabular_answerer as tabular_answerer_module


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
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


def _names(events: list[tuple[str, dict]]) -> list[str]:
    return [name for name, _ in events]


def _signature(events: list[tuple[str, dict]]) -> list[tuple[str, list[str]]]:
    return [(name, sorted(data.keys())) for name, data in events]


def _done(events: list[tuple[str, dict]]) -> dict:
    assert events and events[-1][0] == "done"
    return events[-1][1]


async def _collect(stream) -> list[str]:
    return [chunk async for chunk in stream]


class _ExplodingLLM:
    enabled = True

    async def chat_completion(self, **kwargs):
        raise AssertionError("chat_completion must not be called")

    async def stream_chat(self, **kwargs):
        raise AssertionError("stream_chat must not be called")
        yield {}  # pragma: no cover


class _DisabledLLM:
    enabled = False


class _RefusingRetriever:
    def retrieve(self, query, *, filters=None, preset=None, top_k=8, candidate_k=35, neighbor_limit=2):
        return {"chunks": [], "refused": True, "reason": "test", "best_rerank_score": 0.0, "threshold": 0.2}


class _Hit:
    chunk_id = "c1"
    file_id = 1
    file_path = "C:/docs/a.pdf"
    folder_tag = "docs"
    file_type = "pdf"
    page_number = 1
    section_header = "Section"
    effective_date = ""
    entities_json = "[]"
    text = "Revenue was $41.8 million in 2019."
    bbox_json = "[]"
    score = 0.9
    vector_score = 0.9
    bm25_score = 0.9
    rerank_score = 0.9
    source = "hybrid"


class _OkRetriever:
    def retrieve(self, query, *, filters=None, preset=None, top_k=8, candidate_k=35, neighbor_limit=2):
        return {"chunks": [_Hit()], "refused": False, "best_rerank_score": 0.9, "threshold": 0.1}


class _StreamLLM:
    enabled = True

    async def chat_completion(self, **kwargs):
        raise AssertionError("verifier should not need the LLM for a grounded answer")

    async def stream_chat(self, *, messages, **kwargs):
        for token in ("Revenue was ", "$41.8 million in 2019. [[cite:1:1:c1]]"):
            yield {"type": "token", "text": token}
        yield {"type": "done"}


class _FakeContext:
    def __init__(self, session_id: int = 1):
        self.session_id = session_id

    async def build_prompt_messages(self, **kwargs):
        return SimpleNamespace(session_id=self.session_id, summary_updated=False, overflow_reduced=False, messages=[])

    def persist_turn(self, **kwargs):
        return None


def _init_connected_db(tmp_path: Path) -> Path:
    db = tmp_path / "state.db"
    init_sqlite(db)
    conn = get_connection(db)
    try:
        add_watched_folder(conn, "C:/docs")
    finally:
        conn.close()
    return db


def _route(intent: str, *, domain_hint: str = "general_business"):
    async def fake_route(query, *, use_llm=True):
        return RouteDecision(
            intent=intent,
            thinking_enabled=False,
            filters={},
            reason="test",
            domain_hint=domain_hint,
        )

    return fake_route


def test_meta_greeting_event_contract(tmp_path: Path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    svc = RAGService(llm=_ExplodingLLM(), sqlite_path=db)
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="hello"))))
    assert _signature(events) == [
        ("route", ["domain_hint", "effort", "filters", "intent", "meta_kind", "reason", "route_source", "thinking_enabled", "thinking_level"]),
        ("token", ["text"]),
        ("done", ["citations", "duration_seconds", "meta", "meta_kind", "ok", "session_id"]),
    ]
    assert events[0][1]["intent"] == "META"
    done = _done(events)
    assert done["ok"] is True and done["meta"] is True and done["citations"] == []


def test_empty_library_refusal_event_contract(tmp_path: Path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    svc = RAGService(llm=_DisabledLLM(), sqlite_path=db)
    svc.retriever = _RefusingRetriever()
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="Write a poem about the ocean"))))
    assert _names(events) == ["route", "status", "retrieval", "token", "citations", "confidence", "done"]
    assert _signature(events)[1:] == [
        ("status", ["message"]),
        ("retrieval", ["best_rerank_score", "chunk_ids", "file_paths", "query", "refused", "reranker_backend", "thinking_level", "threshold"]),
        ("token", ["text"]),
        ("citations", ["citations"]),
        ("confidence", ["abstained", "level", "score", "signals"]),
        ("done", ["citations", "duration_seconds", "ok", "refused", "session_id"]),
    ]
    assert events[2][1]["refused"] is True
    done = _done(events)
    assert done["ok"] is True and done["refused"] is True and done["citations"] == []


def test_connected_retrieval_refusal_event_contract(tmp_path: Path):
    db = _init_connected_db(tmp_path)
    svc = RAGService(llm=_DisabledLLM(), sqlite_path=db)
    svc.retriever = _RefusingRetriever()
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="Write a poem about the ocean"))))
    assert _names(events) == ["route", "status", "retrieval", "token", "citations", "confidence", "done"]
    done = _done(events)
    assert done["ok"] is True and done["refused"] is True and done["citations"] == []


def test_direct_lookup_success_event_contract(tmp_path: Path):
    db = _init_connected_db(tmp_path)
    llm = _StreamLLM()
    svc = RAGService(llm=llm, sqlite_path=db, verifier=AnswerVerifier(llm, mode="enforce"))
    svc.retriever = _OkRetriever()
    svc.context_manager = _FakeContext()
    svc._n_ctx = lambda: 8192
    svc.router.route = _route("DIRECT_LOOKUP")
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="What was revenue in 2019?"))))
    assert _signature(events) == [
        ("route", ["domain_hint", "effort", "filters", "intent", "meta_kind", "reason", "route_source", "thinking_enabled", "thinking_level"]),
        ("status", ["message"]),
        ("retrieval", ["best_rerank_score", "chunk_ids", "file_paths", "query", "refused", "reranker_backend", "thinking_level", "threshold"]),
        ("citations", ["citations"]),
        ("token", ["text"]),
        ("token", ["text"]),
        ("verification", ["escalated", "llm_reason", "llm_verdict", "mode", "reasons", "stage", "supporting_chunk_ids", "verdict"]),
        ("confidence", ["abstained", "level", "score", "signals"]),
        ("done", ["citations", "duration_seconds", "empty_answer", "finish_reason", "ok", "session_id", "thinking_chars"]),
    ]
    retrieval = events[2][1]
    assert retrieval["refused"] is False and retrieval["chunk_ids"] == ["c1"]
    verification = events[6][1]
    assert verification["verdict"] == "pass"
    done = _done(events)
    assert done["ok"] is True and done.get("refused") is not True
    assert [c["chunk_id"] for c in done["citations"]] == ["c1"]


def test_multihop_low_score_refusal_event_contract(tmp_path: Path):
    db = _init_connected_db(tmp_path)
    svc = RAGService(llm=_DisabledLLM(), sqlite_path=db)

    low_hit = SimpleNamespace(**{**{k: getattr(_Hit, k) for k in dir(_Hit) if not k.startswith("_") and not callable(getattr(_Hit, k))}, "rerank_score": 0.01})

    class _LowAgent:
        async def run(self, **kwargs):
            return {"chunks": [low_hit], "subqueries": ["test"], "followups": []}

    svc.router.route = _route("MULTIHOP_REASONING", domain_hint="legal_compliance")
    svc.agent = _LowAgent()
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="Compare the contracts"))))
    assert _signature(events) == [
        ("route", ["domain_hint", "effort", "filters", "intent", "meta_kind", "reason", "route_source", "thinking_enabled", "thinking_level"]),
        ("status", ["message"]),
        ("retrieval", ["best_rerank_score", "chunk_ids", "file_paths", "query", "refused", "reranker_backend", "thinking_level", "threshold"]),
        ("token", ["text"]),
        ("citations", ["citations"]),
        ("confidence", ["abstained", "level", "score", "signals"]),
        ("done", ["citations", "duration_seconds", "ok", "refused", "session_id", "subqueries"]),
    ]
    done = _done(events)
    assert done["ok"] is True and done["refused"] is True


def test_tabular_success_event_contract(tmp_path: Path, monkeypatch):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    init_sqlite(sqlite_path)
    conn = get_duckdb_connection(duck_path)
    try:
        conn.execute("CREATE TABLE tbl_1_sheet1(vendor VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO tbl_1_sheet1 VALUES ('Acme', 100.0), ('Acme', 50.0), ('Beta', 25.0)")
    finally:
        conn.close()

    class _FakeSQL:
        enabled = True

        async def chat_completion(self, messages, **kwargs):
            class R:
                content = "SELECT vendor, SUM(amount) AS total FROM tbl_1_sheet1 GROUP BY vendor ORDER BY total DESC"

            return R()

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
    svc = RAGService(llm=_FakeSQL(), sqlite_path=sqlite_path, duckdb_path=duck_path)
    svc.context_manager.build_prompt_messages = lambda **kwargs: _async_value(_FakeContext())
    svc.context_manager.persist_turn = lambda **kwargs: None
    events = _parse_sse(asyncio.run(_collect(svc._stream_tabular(
        "total by vendor", get_domain_preset("general_business"), {}, session_id=None
    ))))
    assert _signature(events) == [
        ("status", ["message"]),
        ("scope", ["dataset_id", "dataset_label", "dataset_root", "entity_hints", "selection_reason", "tables"]),
        ("sql_attempt", ["attempt", "columns", "error", "problem", "rows", "sql"]),
        ("sql", ["sql"]),
        ("sql_result", ["columns", "row_count", "rows", "sql", "truncated"]),
        ("citations", ["citations"]),
        ("token", ["text"]),
        ("verification", ["escalated", "llm_verdict", "mode", "reasons", "stage", "supporting_chunk_ids", "verdict"]),
        ("confidence", ["abstained", "level", "score", "signals"]),
        ("done", ["citations", "cleanup_seconds", "dataset_id", "dataset_label", "ok", "session_id", "sql"]),
    ]
    done = _done(events)
    assert done["ok"] is True and done.get("refused") is not True


async def _async_value(value):
    return value


def test_failure_event_contract(tmp_path: Path):
    class _FailingLLM:
        enabled = True

        async def stream_chat(self, **kwargs):
            raise RuntimeError("model crashed")
            yield {}  # pragma: no cover

    hit = SimpleNamespace(
        chunk_id="1:0:abc",
        file_id=1,
        file_path="C:/docs/memo.txt",
        folder_tag="docs",
        file_type="txt",
        page_number=0,
        section_header="",
        effective_date="",
        entities_json="[]",
        text="The policy requires approval by the board.",
        bbox_json="[]",
        score=1.0,
        rerank_score=1.0,
    )

    class _FakeRetriever:
        def retrieve(self, *args, **kwargs):
            return {"chunks": [hit], "best_rerank_score": 1.0, "threshold": 0.18}

    db = _init_connected_db(tmp_path)
    svc = RAGService(llm=_FailingLLM(), sqlite_path=db)
    svc.retriever = _FakeRetriever()
    svc.context_manager = _FakeContext(session_id=7)
    svc._n_ctx = lambda: 8192
    events = _parse_sse(asyncio.run(_collect(svc._stream_direct_lookup(
        "What is the policy?", get_domain_preset("general_business"), {}, session_id=7
    ))))
    assert _signature(events) == [
        ("status", ["message"]),
        ("retrieval", ["best_rerank_score", "chunk_ids", "file_paths", "query", "refused", "reranker_backend", "thinking_level", "threshold"]),
        ("citations", ["citations"]),
        ("status", ["message"]),
        ("done", ["citations", "error", "ok", "session_id"]),
    ]
    done = _done(events)
    assert done["ok"] is False and "retryable" not in done
    assert not any(name == "token" for name in _names(events))


def test_answer_stream_events_yields_typed_events(tmp_path: Path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    svc = RAGService(llm=_ExplodingLLM(), sqlite_path=db)

    async def collect_events():
        return [event async for event in svc.answer_stream_events(message="hello")]

    events = asyncio.run(collect_events())
    assert all(isinstance(event, RagEvent) for event in events)
    assert [event.name for event in events] == ["route", "token", "done"]
    assert events[0].data["intent"] == "META"
    assert isinstance(events[-1].data["duration_seconds"], (int, float))


def test_chat_collect_metadata_accepts_typed_events():
    from backend.api.chat import _collect_metadata

    metadata: dict = {}
    done, metadata = _collect_metadata(RagEvent("route", {"intent": "DIRECT_LOOKUP"}), metadata)
    assert done is None and metadata["route"]["intent"] == "DIRECT_LOOKUP"
    done, metadata = _collect_metadata(RagEvent("verification", {"verdict": "pass"}), metadata)
    done, metadata = _collect_metadata(RagEvent("confidence", {"level": "high"}), metadata)
    done, metadata = _collect_metadata(RagEvent("done", {"ok": True, "duration_seconds": 12.5}), metadata)
    assert done["duration_seconds"] == 12.5
    assert metadata["duration_seconds"] == 12.5
    assert metadata["verification"]["verdict"] == "pass"
    assert metadata["confidence"]["level"] == "high"
