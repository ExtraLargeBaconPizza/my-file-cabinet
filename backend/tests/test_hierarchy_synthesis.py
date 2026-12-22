from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from backend.ingestion.hierarchy import build_document_sections
from backend.rag.context_manager import ContextManager
from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService
from backend.storage.sqlite_store import (
    get_connection,
    init_sqlite,
    list_document_sections,
    store_section_summary,
)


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


def _draft(idx: int, text: str, header: str = ""):
    return SimpleNamespace(
        chunk_id=f"1:{idx}:c{idx}",
        file_id=1,
        page_number=idx + 1,
        section_header=header,
        text=text,
    )


def _chunk(idx: int, text: str, header: str = ""):
    return SimpleNamespace(
        chunk_id=f"1:{idx}:c{idx}",
        file_id=1,
        file_path="C:/docs/meeting.txt",
        folder_tag="docs",
        file_type="txt",
        page_number=idx + 1,
        section_header=header,
        effective_date="2026-01-01",
        entities_json="[]",
        text=text,
        bbox_json="[]",
        score=1.0,
        vector_score=0.0,
        bm25_score=0.0,
        rerank_score=0.9,
        source="hybrid",
    )


def test_hierarchy_builds_header_sections_and_headerless_windows():
    drafts = [
        _draft(0, "alpha " * 200, "Intro"),
        _draft(1, "beta " * 200, "Intro"),
        _draft(2, "gamma " * 200, "Methods"),
    ]
    sections = build_document_sections(drafts, target_chars=1000, max_chunks=1)
    assert [s["section_header"] for s in sections] == ["Intro", "Intro", "Methods"]
    assert [s["section_index"] for s in sections] == [0, 1, 2]
    assert sections[0]["chunk_ids"] == ["1:0:c0"]
    assert sections[0]["chunk_start_ordinal"] == 0 and sections[0]["chunk_end_ordinal"] == 0

    headerless = build_document_sections([_draft(i, "text " * 600) for i in range(5)], target_chars=600, max_chunks=8)
    assert len(headerless) >= 2
    assert all(s["section_header"] == "" for s in headerless)
    assert [ordinal for s in headerless for ordinal in range(s["chunk_start_ordinal"], s["chunk_end_ordinal"] + 1)] == list(range(5))


def test_document_sections_cache_and_delete_cleanup(tmp_path: Path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    from backend.storage.sqlite_store import delete_file_inventory, replace_document_sections

    conn = get_connection(db)
    try:
        replace_document_sections(
            conn,
            file_id=5,
            content_hash="hash-a",
            sections=build_document_sections([_draft(0, "hello world", "S1")]),
            commit=True,
        )
        sections = list_document_sections(conn, 5)
        assert len(sections) == 1 and sections[0]["chunk_ids"] == ["1:0:c0"]
        store_section_summary(
            conn,
            file_id=5,
            content_hash="hash-a",
            model_key="model",
            section_index=0,
            section_header="S1",
            chunk_ids=["1:0:c0"],
            summary_text="digest",
        )
        row = conn.execute("SELECT COUNT(*) FROM document_summaries WHERE file_id=5").fetchone()[0]
        assert row == 1
        delete_file_inventory(conn, 5)
        assert conn.execute("SELECT COUNT(*) FROM document_sections WHERE file_id=5").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM document_summaries WHERE file_id=5").fetchone()[0] == 0
    finally:
        conn.close()


class _FakeLLM:
    enabled = True

    def __init__(self, map_reply: str = "- summary digest [[cite:1:1:1:0:c0]]"):
        self.map_reply = map_reply
        self.map_calls = 0
        self.stream_calls = 0

    async def chat_completion(self, **kwargs):
        self.map_calls += 1
        return SimpleNamespace(content=self.map_reply, thinking="", model="fake")

    async def stream_chat(self, **kwargs):
        self.stream_calls += 1
        yield {"type": "token", "text": "Synthesized summary of the document. [[cite:1:1:1:0:c0]]"}
        yield {"type": "done", "meta": {}}


class _FakeRetriever:
    def __init__(self, chunks=None, hits=None):
        self.chunks = chunks or []
        self.hits = hits if hits is not None else (self.chunks[:2] if self.chunks else [])

    def retrieve(self, *args, **kwargs):
        return {"chunks": list(self.hits), "best_rerank_score": 0.9, "threshold": 0.18}

    def fetch_full_document_chunks(self, *args, **kwargs):
        return list(self.chunks)


def _make_service(tmp_path: Path, *, chunks: list, llm: _FakeLLM | None = None) -> RAGService:
    db = tmp_path / "state.db"
    init_sqlite(db)
    fake_llm = llm or _FakeLLM()
    svc = RAGService(
        llm=fake_llm,
        sqlite_path=db,
        lancedb_dir=tmp_path / "lance",
        duckdb_path=tmp_path / "tab.duckdb",
    )
    svc.verifier.mode = "off"
    svc.retriever = _FakeRetriever(chunks)
    svc.context_manager = ContextManager(sqlite_path=db, llm=fake_llm)
    return svc


def test_synthesis_single_pass_covers_full_document(tmp_path: Path):
    chunks = [_chunk(i, f"Section {i} discusses project status and budget details.") for i in range(3)]
    svc = _make_service(tmp_path, chunks=chunks)
    preset = get_domain_preset("general_business")

    async def run():
        return [
            ev async for ev in svc._stream_synthesis(
                "Summarize the whole meeting.",
                preset,
                {},
                session_id=None,
                target_paths=["C:/docs/meeting.txt"],
                seed_hits=chunks[:2],
                best_rerank=0.9,
                rerank_threshold=0.18,
            )
        ]

    events = _parse_sse(asyncio.run(run()))
    names = [n for n, _ in events]
    synthesis = next(d for n, d in events if n == "synthesis")
    assert synthesis["mode"] == "single_pass"
    assert synthesis["chunk_count"] == 3
    assert "token" in names and "done" in names
    done = next(d for n, d in events if n == "done")
    assert done["ok"] is True
    assert done.get("citations")


def test_synthesis_map_reduce_uses_and_reuses_section_summary_cache(tmp_path: Path):
    chunks = [_chunk(i, "budget status " * 120, header=f"Section {i // 2}") for i in range(6)]
    llm = _FakeLLM()
    svc = _make_service(tmp_path, chunks=chunks, llm=llm)
    svc._n_ctx = lambda: 2048
    preset = get_domain_preset("general_business")

    async def run():
        return [
            ev async for ev in svc._stream_synthesis(
                "Summarize the discussion about budget status.",
                preset,
                {},
                session_id=None,
                target_paths=["C:/docs/meeting.txt"],
                seed_hits=chunks[:2],
                best_rerank=0.9,
                rerank_threshold=0.18,
            )
        ]

    first = _parse_sse(asyncio.run(run()))
    synthesis1 = next(d for n, d in first if n == "synthesis")
    assert synthesis1["mode"] == "map_reduce"
    assert synthesis1["map_calls"] >= 1
    assert synthesis1["cached_summaries"] == 0
    assert next(d for n, d in first if n == "done")["ok"] is True

    calls_after_first = llm.map_calls
    second = _parse_sse(asyncio.run(run()))
    synthesis2 = next(d for n, d in second if n == "synthesis")
    assert synthesis2["map_calls"] == 0
    assert synthesis2["cached_summaries"] >= 1
    assert llm.map_calls == calls_after_first


def test_direct_lookup_routes_summarization_to_synthesis(tmp_path: Path):
    chunks = [_chunk(0, "The committee discussed the law and budget.")]
    svc = _make_service(tmp_path, chunks=chunks)
    preset = get_domain_preset("general_business")
    captured: dict = {}

    async def fake_synthesis(message, preset_arg, filters, **kwargs):
        captured["message"] = message
        captured["paths"] = kwargs.get("target_paths")
        yield 'event: done\ndata: {"ok": true, "citations": []}\n\n'

    svc._stream_synthesis = fake_synthesis

    async def run():
        return [
            chunk async for chunk in svc._stream_direct_lookup(
                "Summarize the whole meeting.",
                preset,
                {},
                session_id=None,
            )
        ]

    events = _parse_sse(asyncio.run(run()))
    assert captured.get("message") == "Summarize the whole meeting."
    assert captured.get("paths") == ["C:/docs/meeting.txt"]
    assert events[-1][0] == "done"
