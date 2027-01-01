from __future__ import annotations

import asyncio
from dataclasses import dataclass

from backend.rag.context_manager import (
    MAX_EVIDENCE_TOKENS,
    THINKING_RESERVE_TOKENS,
    ContextManager,
    estimate_tokens,
)
from backend.storage.sqlite_store import add_chat_message, get_connection, init_sqlite, list_chat_messages


@dataclass
class _Hit:
    file_id: int
    page_number: int
    chunk_id: str
    file_path: str
    section_header: str
    text: str
    rerank_score: float = 0.9


def test_context_manager_prunes_old_history_and_keeps_recent(tmp_path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    conn = get_connection(db)
    try:
        conn.execute("INSERT INTO chat_sessions(title, created_at, updated_at) VALUES('t','now','now')")
        session_id = int(conn.execute("SELECT id FROM chat_sessions").fetchone()["id"])
        conn.commit()
        # create > 6 turns (12 messages) to trigger rolling summary
        for i in range(8):
            add_chat_message(conn, session_id=session_id, role="user", content=f"Question {i} about contract {i} with detail " + ("x" * 120))
            add_chat_message(conn, session_id=session_id, role="assistant", content=f"Answer {i} cites [[cite:1:{i}:chunk-{i}]] " + ("y" * 120))
    finally:
        conn.close()

    cm = ContextManager(sqlite_path=db, llm=None)
    hits = [_Hit(file_id=1, page_number=1, chunk_id=f"c{i}", file_path="C:/docs/a.pdf", section_header="Sec", text=("Evidence " * 300)) for i in range(6)]
    built = asyncio.run(cm.build_prompt_messages(
        system_prompt="System rules " + ("s" * 500),
        user_message="What is the latest status?",
        session_id=session_id,
        n_ctx=2048,
        evidence_hits=hits,
    ))

    # Zone C: recent messages kept (not whole history)
    assert built.stats["recent_messages_kept"] <= 8
    assert built.pruned_history_messages > 0
    # Zone D should be bounded (ephemeral evidence trimmed/compacted)
    assert built.stats["zone_tokens"]["D"] <= int(2048 * 0.53)
    # summary created for old turns
    assert built.summary_text
    assert "Key entities" in built.summary_text

    # Persist turn should store only citation IDs/metadata, not raw chunk text in history rows
    cm.persist_turn(session_id=built.session_id, user_message="What is the latest status?", assistant_message="Answer with citation [[cite:1:2:c2]]", citations=[
        {"file_id": 1, "file_path": "C:/docs/a.pdf", "page_number": 2, "chunk_id": "c2", "section_header": "Sec", "snippet": "BIG RAW SNIPPET SHOULD NOT BE STORED", "score": 0.9}
    ])
    conn = get_connection(db)
    try:
        msgs = list_chat_messages(conn, built.session_id)
        last = msgs[-1]
        assert "BIG RAW SNIPPET SHOULD NOT BE STORED" not in (last["citations_json"] or "")
        assert "c2" in (last["citations_json"] or "")
    finally:
        conn.close()


def test_single_question_gives_unused_history_space_to_full_evidence(tmp_path):
    db = tmp_path / "state.db"
    init_sqlite(db)
    cm = ContextManager(sqlite_path=db, llm=None)
    hits = [
        _Hit(file_id=1, page_number=1, chunk_id=f"c{i}", file_path="C:/docs/a.pdf", section_header="Sec", text=("Word " * 520))
        for i in range(7)
    ]
    built = asyncio.run(cm.build_prompt_messages(
        system_prompt="System rules",
        user_message="What does the agreement say about renewals?",
        session_id=None,
        n_ctx=8192,
        evidence_hits=hits,
    ))

    assert built.overflow_reduced is False
    for i in range(7):
        assert f"chunk_id=c{i}" in built.evidence_text
    assert built.stats["zone_tokens"]["D"] > int(8192 * 0.53)


def test_evidence_compaction_does_not_duplicate_overflow_chunk():
    cm = ContextManager(llm=None)
    hits = [
        _Hit(
            file_id=1,
            page_number=1,
            chunk_id=f"c{i}",
            file_path="C:/docs/a.pdf",
            section_header="Sec",
            text=("Term " + str(i) + " applies to the agreement. " * 40),
        )
        for i in range(5)
    ]
    text, overflow = cm._format_evidence(hits, 260, query="term 1 agreement")
    assert overflow is True
    for i in range(5):
        assert text.count(f"chunk_id=c{i}") <= 1
    assert "c0" in text


def _seed_history(db, *, turns: int = 12) -> int:
    init_sqlite(db)
    conn = get_connection(db)
    try:
        conn.execute("INSERT INTO chat_sessions(title, created_at, updated_at) VALUES('t','now','now')")
        session_id = int(conn.execute("SELECT id FROM chat_sessions").fetchone()["id"])
        conn.commit()
        for i in range(turns):
            add_chat_message(conn, session_id=session_id, role="user", content=f"Earlier question {i} about contract {i} terms and renewal dates. " + ("context " * 20))
            add_chat_message(conn, session_id=session_id, role="assistant", content=f"Earlier answer {i} cites [[cite:1:{i}:chunk-{i}]] " + ("details " * 20))
        return session_id
    finally:
        conn.close()


def test_large_context_caps_evidence_and_keeps_thinking_headroom(tmp_path):
    db = tmp_path / "state.db"
    session_id = _seed_history(db, turns=12)
    cm = ContextManager(sqlite_path=db, llm=None)
    hits = [
        _Hit(
            file_id=1,
            page_number=1,
            chunk_id=f"big{i}",
            file_path="C:/docs/a.pdf",
            section_header="Sec",
            text=("Evidence detail for the matter. " * 120),
        )
        for i in range(60)
    ]
    system_prompt = "System rules for grounded answers."
    built = asyncio.run(cm.build_prompt_messages(
        system_prompt=system_prompt,
        user_message="Summarize the evidence.",
        session_id=session_id,
        n_ctx=262144,
        evidence_hits=hits,
    ))

    assert built.stats["n_ctx"] == 262144
    assert built.stats["zone_tokens"]["D"] <= MAX_EVIDENCE_TOKENS
    prompt_tokens = sum(estimate_tokens(m["content"]) for m in built.messages)
    assert prompt_tokens + THINKING_RESERVE_TOKENS <= 262144
    assert built.messages[0]["content"] == system_prompt
    assert built.stats["recent_messages_kept"] >= 4
    assert built.summary_text


def test_large_context_keeps_normal_evidence_without_truncation(tmp_path):
    db = tmp_path / "state.db"
    session_id = _seed_history(db, turns=12)
    cm = ContextManager(sqlite_path=db, llm=None)
    hits = [
        _Hit(
            file_id=1,
            page_number=1,
            chunk_id=f"normal{i}",
            file_path="C:/docs/a.pdf",
            section_header="Sec",
            text=("Normal evidence sentence about renewals and dates. " * 20),
        )
        for i in range(8)
    ]
    system_prompt = "System rules for grounded answers."
    built = asyncio.run(cm.build_prompt_messages(
        system_prompt=system_prompt,
        user_message="What does the agreement say about renewals?",
        session_id=session_id,
        n_ctx=262144,
        evidence_hits=hits,
    ))

    assert built.overflow_reduced is False
    for i in range(8):
        assert f"chunk_id=normal{i}" in built.evidence_text
    assert built.messages[0]["content"] == system_prompt
    assert built.stats["recent_messages_kept"] >= 4
    prompt_tokens = sum(estimate_tokens(m["content"]) for m in built.messages)
    assert prompt_tokens + THINKING_RESERVE_TOKENS <= 262144
