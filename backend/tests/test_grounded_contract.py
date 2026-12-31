from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from backend.rag.router import RouteDecision
from backend.rag.service import RAGService
from backend.storage.sqlite_store import add_watched_folder, get_connection, init_sqlite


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


class _ExplodingLLM:
    def __init__(self, *, enabled: bool = True):
        self.enabled = enabled
        self.chat_calls = 0
        self.stream_calls = 0

    async def chat_completion(self, **kwargs):
        self.chat_calls += 1
        raise AssertionError("general/meta path must not call chat_completion")

    async def stream_chat(self, **kwargs):
        self.stream_calls += 1
        raise AssertionError("refused/meta path must not call stream_chat")
        yield {}


class _RefusingRetriever:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def retrieve(self, query, *, filters=None, preset=None, top_k=8, candidate_k=35, neighbor_limit=2):
        self.calls.append(query)
        return {"chunks": [], "refused": True, "reason": "test", "best_rerank_score": 0.0, "threshold": 0.2}


class _LowScoreRetriever:
    def retrieve(self, query, *, filters=None, preset=None, top_k=8, candidate_k=35, neighbor_limit=2):
        return {"chunks": [], "refused": False, "best_rerank_score": 0.0, "threshold": 0.2}


def _chunk(score: float):
    return SimpleNamespace(
        chunk_id="c1",
        file_id=1,
        file_path="C:/docs/a.pdf",
        folder_tag="docs",
        file_type="pdf",
        page_number=1,
        section_header="Section",
        effective_date="",
        entities_json="[]",
        text="Revenue was $41.8 million in 2019.",
        bbox_json="[]",
        score=score,
        vector_score=score,
        bm25_score=score,
        rerank_score=score,
        source="hybrid",
    )


def _service(tmp_path, llm, *, connected: bool = False):
    db = tmp_path / "state.db"
    init_sqlite(db)
    if connected:
        conn = get_connection(db)
        try:
            add_watched_folder(conn, "C:/docs")
        finally:
            conn.close()
    svc = RAGService(llm=llm, sqlite_path=db)
    svc._n_ctx = lambda: 8192
    return svc


def test_meta_greeting_is_deterministic_and_never_calls_llm(tmp_path):
    llm = _ExplodingLLM()
    svc = _service(tmp_path, llm)
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="hello"))))
    route = next(data for name, data in events if name == "route")
    token = next(data for name, data in events if name == "token")
    done = next(data for name, data in events if name == "done")
    assert route["intent"] == "META"
    assert token["text"].startswith("Hello.")
    assert done["meta"] is True
    assert done["citations"] == []
    assert llm.chat_calls == 0
    assert llm.stream_calls == 0


def test_meta_connected_sources_uses_app_state_not_llm(tmp_path):
    llm = _ExplodingLLM()
    svc = _service(tmp_path, llm, connected=True)
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="What folders do you have access to?"))))
    token = next(data for name, data in events if name == "token")
    assert "C:/docs" in token["text"]
    assert "Connected folders" in token["text"]
    assert llm.chat_calls == 0
    assert llm.stream_calls == 0


async def _collect(stream):
    return [chunk async for chunk in stream]


def test_off_topic_request_refuses_without_general_answer(tmp_path):
    llm = _ExplodingLLM(enabled=False)
    svc = _service(tmp_path, llm, connected=True)
    retriever = _RefusingRetriever()
    svc.retriever = retriever
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="Write a poem about the ocean"))))
    token = next(data for name, data in events if name == "token")
    done = next(data for name, data in events if name == "done")
    retrieval = next(data for name, data in events if name == "retrieval")
    assert retrieval["refused"] is True
    assert retriever.calls
    assert "couldn't find reliable information" in token["text"]
    assert done["refused"] is True
    assert done["citations"] == []
    assert llm.chat_calls == 0
    assert llm.stream_calls == 0


def test_refusal_when_no_folders_are_connected(tmp_path):
    llm = _ExplodingLLM(enabled=False)
    svc = _service(tmp_path, llm, connected=False)
    svc.retriever = _RefusingRetriever()
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="Write a poem about the ocean"))))
    token = next(data for name, data in events if name == "token")
    assert "No folders are connected yet" in token["text"]


def test_multihop_low_rerank_score_is_refused(tmp_path):
    llm = _ExplodingLLM(enabled=False)
    svc = _service(tmp_path, llm, connected=True)

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(
            intent="MULTIHOP_REASONING",
            thinking_enabled=False,
            filters={},
            reason="test",
            domain_hint="legal_compliance",
        )

    class _FakeAgent:
        async def run(self, **kwargs):
            return {"chunks": [_chunk(0.01)], "subqueries": ["test"], "followups": []}

    svc.router.route = fake_route
    svc.agent = _FakeAgent()
    events = _parse_sse(asyncio.run(_collect(svc.answer_stream(message="Compare the contracts"))))
    token = next(data for name, data in events if name == "token")
    done = next(data for name, data in events if name == "done")
    assert done["refused"] is True
    assert "couldn't find reliable information" in token["text"]
    assert llm.stream_calls == 0
