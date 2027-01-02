from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from backend.hardware import probe as probe_module
from backend.ingestion.indexer import LocalEmbedder, chunk_parse_blocks
from backend.rag.prompts import get_domain_preset
from backend.rag.retriever import HybridRetriever, LocalReranker, _dedupe_candidate_texts
from backend.rag.document_answerer import _citations_from_hits
from backend.rag.events import RagEvent
from backend.rag.router import RouteDecision
from backend.rag.service import RAGService
from backend.storage.lancedb_store import init_lancedb, open_chunks_table
from backend.storage.sqlite_store import add_chat_message, get_connection, init_sqlite


def _row(cid: str, fid: int, path: str, text: str, vector: list[float], *, file_type: str = "pdf", effective_date: str = "") -> dict:
    return {
        "chunk_id": cid,
        "file_id": fid,
        "file_path": path,
        "folder_tag": "docs",
        "file_type": file_type,
        "page_number": 1,
        "bbox_json": "[]",
        "section_header": "Section",
        "effective_date": effective_date,
        "entities_json": "[]",
        "text": text,
        "vector": vector,
    }


def _seed(lance_dir: Path, sqlite_path: Path, rows: list[dict]) -> None:
    init_sqlite(sqlite_path)
    db = init_lancedb(lance_dir)
    table = db.open_table("chunks")
    table.add(rows)


def test_metadata_filter_is_pushed_before_top_k(tmp_path: Path):
    embedder = LocalEmbedder(dim=1024)
    text = "Unlawful detainer indemnity clause requires written notice."
    query_vec = embedder.embed_texts([text])[0]
    rows = []
    for i in range(1, 9):
        rows.append(_row(f"{i}:0:txt", i, f"C:/docs/note{i}.txt", text, query_vec, file_type="txt"))
    rows.append(_row("99:0:pdf", 99, "C:/docs/contract.pdf", text, query_vec, file_type="pdf"))
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    _seed(lance_dir, sqlite_path, rows)
    retriever = HybridRetriever(
        lancedb_dir=lance_dir,
        sqlite_path=sqlite_path,
        embedder=embedder,
        reranker=LocalReranker(),
    )
    res = retriever.retrieve(
        "indemnity clause written notice",
        filters={"file_type": "pdf"},
        preset=get_domain_preset("legal_compliance"),
        top_k=1,
        candidate_k=1,
    )
    assert res["filter_pushdown"] is True
    assert [c.chunk_id for c in res["chunks"]][:1] == ["99:0:pdf"]


def test_missing_effective_date_does_not_match_date_filter(tmp_path: Path):
    embedder = LocalEmbedder(dim=1024)
    vec = embedder.embed_texts(["quarterly report"])[0]
    rows = [_row("1:0:dated", 1, "C:/docs/dated.txt", "quarterly report dated", vec, file_type="txt", effective_date="2020-05-01")]
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    _seed(lance_dir, sqlite_path, rows)
    retriever = HybridRetriever(
        lancedb_dir=lance_dir,
        sqlite_path=sqlite_path,
        embedder=embedder,
        reranker=LocalReranker(),
    )
    res = retriever.retrieve(
        "quarterly report",
        filters={"date_range": {"start": "2019-01-01", "end": "2019-12-31"}},
        preset=get_domain_preset("accounting_finance"),
        top_k=3,
        candidate_k=3,
    )
    assert res["refused"] is True
    assert res["chunks"] == []


def test_fts_fallback_scans_full_table_and_ignores_stopword_noise(tmp_path: Path, monkeypatch):
    import backend.rag.retriever as retriever_module

    embedder = LocalEmbedder(dim=1024)
    vec = embedder.embed_texts(["objective instruments"])[0]
    rows = [
        _row(f"{i}:0:noise", i, f"C:/docs/noise{i}.txt", "the of was in on to and", vec, file_type="txt")
        for i in range(1, 13)
    ]
    rows.append(
        _row(
            "99:0:target",
            99,
            "C:/docs/target.txt",
            "The objective of these instruments is to reduce variability in forecasted payments.",
            vec,
            file_type="txt",
        )
    )
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    _seed(lance_dir, sqlite_path, rows)
    real_table = open_chunks_table(lance_dir)

    class BrokenFtsTable:
        def __init__(self, table):
            self._table = table

        def search(self, *args, **kwargs):
            if kwargs.get("query_type") == "fts":
                raise RuntimeError("stale fts index")
            return self._table.search(*args, **kwargs)

        def to_lance(self):
            return self._table.to_lance()

        def to_arrow(self):
            return self._table.to_arrow()

    monkeypatch.setattr(retriever_module, "open_chunks_table", lambda *args, **kwargs: BrokenFtsTable(real_table))
    retriever = HybridRetriever(
        lancedb_dir=lance_dir,
        sqlite_path=sqlite_path,
        embedder=embedder,
        reranker=LocalReranker(),
    )

    hits = retriever._fts_search("What was the objective of the instruments?", 5)

    assert hits
    assert hits[0]["chunk_id"] == "99:0:target"


def test_chunk_delete_fallback_preserves_all_unrelated_rows(tmp_path: Path):
    from backend.ingestion.indexer import delete_chunks_for_files

    embedder = LocalEmbedder(dim=1024)
    vec = embedder.embed_texts(["chunk"])[0]
    rows = [_row("1:0:drop", 1, "C:/docs/drop/a.txt", "drop me", vec, file_type="txt")]
    rows.extend(
        _row(f"{i}:0:keep", i, f"C:/docs/keep/file{i}.txt", f"keep {i}", vec, file_type="txt")
        for i in range(2, 17)
    )
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    _seed(lance_dir, sqlite_path, rows)

    removed = delete_chunks_for_files([1], lance_dir, file_path_prefix="C:/docs/drop")

    table = open_chunks_table(lance_dir)
    remaining = table.to_lance().to_table(columns=["file_id"]).column("file_id").to_pylist()
    assert removed >= 1
    assert len(remaining) == 15
    assert all(int(fid) != 1 for fid in remaining)


def test_neighbor_expansion_adds_adjacent_chunks(tmp_path: Path):
    embedder = LocalEmbedder(dim=1024)
    texts = [
        "Preamble and parties.",
        "The special indemnity clause requires written notice before any claim.",
        "Signature page for the parties.",
    ]
    vecs = embedder.embed_texts(texts)
    rows = [
        _row("1:0:aaa", 1, "C:/docs/contract.txt", texts[0], vecs[0], file_type="txt"),
        _row("1:1:bbb", 1, "C:/docs/contract.txt", texts[1], vecs[1], file_type="txt"),
        _row("1:2:ccc", 1, "C:/docs/contract.txt", texts[2], vecs[2], file_type="txt"),
    ]
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    _seed(lance_dir, sqlite_path, rows)
    retriever = HybridRetriever(
        lancedb_dir=lance_dir,
        sqlite_path=sqlite_path,
        embedder=embedder,
        reranker=LocalReranker(),
    )
    res = retriever.retrieve(
        "special indemnity clause requires written notice",
        preset=get_domain_preset("legal_compliance"),
        top_k=1,
        candidate_k=5,
    )
    ids = [c.chunk_id for c in res["chunks"]]
    assert ids[0] == "1:1:bbb"
    assert "1:0:aaa" in ids and "1:2:ccc" in ids


def test_chunk_ids_are_stable_and_embeddings_include_section_context():
    class CapturingEmbedder:
        def __init__(self):
            self.inputs: list[list[str]] = []

        def embed_texts(self, texts):
            self.inputs.append(list(texts))
            return [[0.0] * 4 for _ in texts]

    blocks = [
        SimpleNamespace(text="Payment is due within 30 days.", page_number=2, bbox_json="[]", section_header="Payment Terms"),
        SimpleNamespace(text="Either party may terminate with notice.", page_number=3, bbox_json="[]", section_header="Termination"),
    ]
    embedder = CapturingEmbedder()
    first, _ = chunk_parse_blocks(
        file_id=7,
        file_path="C:/docs/contract.pdf",
        folder_tag="docs",
        file_type="pdf",
        blocks=blocks,
        embedder=embedder,
        effective_date="2024-03-15",
    )
    second, _ = chunk_parse_blocks(
        file_id=7,
        file_path="C:/docs/contract.pdf",
        folder_tag="docs",
        file_type="pdf",
        blocks=blocks,
        embedder=embedder,
        effective_date="2024-03-15",
    )
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert all(c.effective_date == "2024-03-15" for c in first)
    assert all("contract.pdf > " in text for text in embedder.inputs[-1])
    assert all(c.text in embedder.inputs[-1][i] for i, c in enumerate(first))


class _RewriteLLM:
    enabled = True

    def __init__(self, rewritten: str = "What are the payment terms for Vendor B?"):
        self.rewritten = rewritten
        self.calls = 0

    async def chat_completion(self, **kwargs):
        self.calls += 1

        class R:
            content = self.rewritten

        return R()


def test_followup_query_rewrite_uses_recent_history(tmp_path: Path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    llm = _RewriteLLM()
    svc = RAGService(llm=llm, sqlite_path=db)
    sid = svc.context_manager.ensure_session(None)
    conn = get_connection(db)
    try:
        add_chat_message(conn, session_id=sid, role="user", content="Compare Vendor A and Vendor B payment terms.")
        add_chat_message(conn, session_id=sid, role="assistant", content="Vendor A pays in 30 days. [[cite:1:1:c1]]")
    finally:
        conn.close()
    rewritten = asyncio.run(svc._rewrite_followup_query("What about the second one?", sid, lambda: False))
    assert rewritten == llm.rewritten
    assert llm.calls == 1


def test_followup_query_rewrite_skipped_for_standalone_question(tmp_path: Path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    llm = _RewriteLLM()
    svc = RAGService(llm=llm, sqlite_path=db)
    sid = svc.context_manager.ensure_session(None)
    conn = get_connection(db)
    try:
        add_chat_message(conn, session_id=sid, role="user", content="Compare Vendor A and Vendor B payment terms.")
        add_chat_message(conn, session_id=sid, role="assistant", content="Vendor A pays in 30 days. [[cite:1:1:c1]]")
    finally:
        conn.close()
    question = "What is the termination notice period in the Vendor A agreement?"
    assert asyncio.run(svc._rewrite_followup_query(question, sid, lambda: False)) == question
    assert llm.calls == 0


def test_standalone_query_detection():
    from backend.rag.conversation import _is_standalone_query

    assert _is_standalone_query("What is the termination notice period in the Vendor A agreement?")
    assert _is_standalone_query('What does the contract "LIMEENERGYCO" say about renewals?')
    for followup in (
        "What about the second one?",
        "And the notice period?",
        "What does it say about indemnity?",
        "Summarize that",
        "How about their payment terms?",
    ):
        assert not _is_standalone_query(followup), followup


def test_followup_query_rewrite_falls_back_when_llm_fails(tmp_path: Path):
    class FailingLLM:
        enabled = True

        async def chat_completion(self, **kwargs):
            raise RuntimeError("offline")

    db = tmp_path / "state.db"
    init_sqlite(db)
    svc = RAGService(llm=FailingLLM(), sqlite_path=db)
    sid = svc.context_manager.ensure_session(None)
    conn = get_connection(db)
    try:
        add_chat_message(conn, session_id=sid, role="user", content="Earlier question")
    finally:
        conn.close()
    assert asyncio.run(svc._rewrite_followup_query("What about it?", sid, lambda: False)) == "Earlier question — What about it?"


def test_followup_history_uses_latest_messages_in_chronological_order(tmp_path: Path):
    from backend.rag.conversation import _load_followup_messages

    db = tmp_path / "state.db"
    init_sqlite(db)
    svc = RAGService(llm=_RewriteLLM(), sqlite_path=db)
    sid = svc.context_manager.ensure_session(None)
    contents = [
        ("user", f"Old question {index}")
        if index % 2 == 0 else ("assistant", f"Old answer {index}")
        for index in range(10)
    ] + [
        ("user", "Which SEC form type (8-K or 10-K) contained the TEMPORARY LEASE AGREEMENT (ANADARKO) exhibit?"),
        ("assistant", "It was contained in a 10-K form. [[cite:1:1:c1]]"),
    ]
    conn = get_connection(db)
    try:
        for role, content in contents:
            add_chat_message(conn, session_id=sid, role=role, content=content)
    finally:
        conn.close()
    rows = _load_followup_messages(svc, sid)
    assert len(rows) == 8
    assert [row["content"] for row in rows] == [content for _, content in contents[-8:]]
    assert rows[-2]["role"] == "user"
    assert "SEC form type" in rows[-2]["content"]
    assert rows[-1]["role"] == "assistant"


def test_followup_rewrite_prioritizes_latest_exchange(tmp_path: Path):
    class CaptureLLM:
        enabled = True

        def __init__(self):
            self.user_prompt = ""

        async def chat_completion(self, **kwargs):
            self.user_prompt = kwargs["messages"][1]["content"]

            class R:
                content = "What does the 10-K form answer mean?"

            return R()

    db = tmp_path / "state.db"
    init_sqlite(db)
    llm = CaptureLLM()
    svc = RAGService(llm=llm, sqlite_path=db)
    sid = svc.context_manager.ensure_session(None)
    conn = get_connection(db)
    try:
        for index in range(4):
            add_chat_message(conn, session_id=sid, role="user", content=f"Summarize the meeting about reasonable punishment {index}.")
            add_chat_message(conn, session_id=sid, role="assistant", content=f"Meeting summary {index}.")
        add_chat_message(
            conn,
            session_id=sid,
            role="user",
            content="Which SEC form type (8-K or 10-K) contained the TEMPORARY LEASE AGREEMENT (ANADARKO) exhibit filed on 2019-03-13?",
        )
        add_chat_message(
            conn,
            session_id=sid,
            role="assistant",
            content="The TEMPORARY LEASE AGREEMENT (ANADARKO) was contained in a 10-K form. [[cite:1:1:c1]]",
        )
    finally:
        conn.close()
    rewritten = asyncio.run(svc._rewrite_followup_query("what does this mean", sid, lambda: False))
    assert rewritten == "What does the 10-K form answer mean?"
    prompt = llm.user_prompt
    latest_pos = prompt.index("Most recent exchange (highest priority):")
    earlier_pos = prompt.index("Earlier conversation (secondary; use only if needed):")
    sec_pos = prompt.index("Which SEC form type (8-K or 10-K)")
    assert latest_pos < earlier_pos
    assert latest_pos < sec_pos < earlier_pos
    assert "[[cite:" not in prompt


def test_followup_rewrite_without_llm_anchors_to_previous_question(tmp_path: Path):
    class DisabledLLM:
        enabled = False

    db = tmp_path / "state.db"
    init_sqlite(db)
    svc = RAGService(llm=DisabledLLM(), sqlite_path=db)
    sid = svc.context_manager.ensure_session(None)
    conn = get_connection(db)
    try:
        add_chat_message(conn, session_id=sid, role="user", content="Which SEC form type contained the ANADARKO exhibit?")
        add_chat_message(conn, session_id=sid, role="assistant", content="It was a 10-K form.")
    finally:
        conn.close()
    assert asyncio.run(svc._rewrite_followup_query("what does this mean", sid, lambda: False)) == "Which SEC form type contained the ANADARKO exhibit? — what does this mean"


def test_followup_resolution_is_used_for_routing_and_retrieval():
    svc = RAGService(llm=SimpleNamespace(enabled=False))
    resolved = "Which SEC form type contained the ANADARKO exhibit? what does this mean"
    captured = {}

    async def fake_rewrite(message, session_id, cancel_check):
        return resolved

    async def fake_route(query, *, use_llm=True):
        captured["route_query"] = query
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters={}, reason="test")

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard", resolved_query=None):
        captured["message"] = message
        captured["resolved_query"] = resolved_query
        yield RagEvent("done", {"ok": True})

    svc._rewrite_followup_query = fake_rewrite
    svc.router.route = fake_route
    svc._stream_direct_lookup = fake_direct

    async def collect():
        return [event async for event in svc.answer_stream_events(message="what does this mean", session_id=7)]

    asyncio.run(collect())
    assert captured["route_query"] == resolved
    assert captured["message"] == "what does this mean"
    assert captured["resolved_query"] == resolved


def test_duplicate_chunk_text_and_same_file_page_are_deduped():
    candidates = [
        {"chunk_id": "a", "text": "Same passage.\n", "score": 0.9},
        {"chunk_id": "b", "text": " same   passage. ", "score": 0.8},
        {"chunk_id": "c", "text": "Different passage.", "score": 0.7},
    ]
    assert [c["chunk_id"] for c in _dedupe_candidate_texts(candidates)] == ["a", "c"]

    def hit(cid: str, fid: int, path: str, text: str, page: int = 1):
        return SimpleNamespace(
            chunk_id=cid,
            file_id=fid,
            file_path=path,
            page_number=page,
            section_header="",
            text=text,
            bbox_json="[]",
            rerank_score=1.0,
        )

    hits = [
        hit("1:0:a", 1, "C:/docs/a.txt", "Same passage."),
        hit("2:0:b", 2, "C:/docs/b.txt", "Same passage."),
        hit("1:0:c", 1, "C:/docs/a.txt", "Another chunk on page one.", page=1),
        hit("1:0:d", 1, "C:/docs/a.txt", "Different page.", page=2),
    ]
    citations = _citations_from_hits(hits, 8)
    assert [c["chunk_id"] for c in citations] == ["1:0:a", "1:0:d"]


def test_embedding_status_reports_degraded_hash_fallback(tmp_path: Path, monkeypatch):
    from backend.ingestion import embeddings

    embeddings.shutdown_gpu_embedding_service()
    monkeypatch.setenv("BRIEFCASE_EMBEDDING_BACKEND", "llama")
    monkeypatch.setenv("BRIEFCASE_EMBEDDING_MODEL", str(tmp_path / "missing.gguf"))
    from backend.hardware import planner as planner_module

    monkeypatch.setattr(
        planner_module,
        "cached_hardware_plan",
        lambda: {"embedding_backend": "llama", "embedding": {"filename": "missing-embed.gguf"}, "residency": {}},
    )
    status = embeddings.embedding_status()
    assert status["selected_backend"] == "llama"
    assert status["effective_backend"] == "hash"
    assert status["degraded"] is True
    assert "unavailable" in (status["warning"] or "")
