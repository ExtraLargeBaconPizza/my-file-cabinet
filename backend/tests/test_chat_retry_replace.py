from __future__ import annotations

import asyncio

from backend.api import chat as chat_api
from backend.rag.context_manager import ContextManager
from backend.rag.service import RAGService
from backend.storage import sqlite_store


def _seed_turn(db):
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        session = sqlite_store.create_chat_session(conn, title="Retry chat")
        sid = int(session["id"])
        user = sqlite_store.add_chat_message(conn, session_id=sid, role="user", content="hello")
        assistant = sqlite_store.add_chat_message(
            conn,
            session_id=sid,
            role="assistant",
            content="Old answer",
            citations=[{"chunk_id": "old"}],
            metadata={"confidence": {"level": "low"}},
        )
        return sid, int(user["id"]), int(assistant["id"])
    finally:
        conn.close()


def test_replace_chat_turn_overwrites_initial_output_in_place(tmp_path):
    db = tmp_path / "state.db"
    sid, user_id, assistant_id = _seed_turn(db)
    conn = sqlite_store.get_connection(db)
    try:
        assert sqlite_store.replace_chat_turn(
            conn,
            session_id=sid,
            assistant_message_id=assistant_id,
            user_message="hello",
            assistant_message="New answer",
            citations=[{"chunk_id": "new"}],
        ) is True
        rows = sqlite_store.list_chat_messages(conn, sid)
        assert [int(row["id"]) for row in rows] == [user_id, assistant_id]
        assert rows[0]["content"] == "hello"
        assert rows[1]["content"] == "New answer"
        assert "new" in rows[1]["citations_json"]
        assert "old" not in rows[1]["citations_json"]
        assert rows[1]["metadata_json"] == "{}"
    finally:
        conn.close()


def test_replace_chat_turn_rejects_other_session_or_role(tmp_path):
    db = tmp_path / "state.db"
    sid, user_id, assistant_id = _seed_turn(db)
    conn = sqlite_store.get_connection(db)
    try:
        assert sqlite_store.replace_chat_turn(
            conn,
            session_id=sid + 99,
            assistant_message_id=assistant_id,
            user_message="hello",
            assistant_message="Wrong",
        ) is False
        assert sqlite_store.replace_chat_turn(
            conn,
            session_id=sid,
            assistant_message_id=user_id,
            user_message="hello",
            assistant_message="Wrong",
        ) is False
        rows = sqlite_store.list_chat_messages(conn, sid)
        assert len(rows) == 2
        assert rows[1]["content"] == "Old answer"
    finally:
        conn.close()


def test_context_manager_excludes_retried_pair_and_rewrites_it(tmp_path):
    db = tmp_path / "state.db"
    sid, user_id, assistant_id = _seed_turn(db)
    cm = ContextManager(sqlite_path=db, llm=None)
    cm.replace_message_id = assistant_id

    built = asyncio.run(cm.build_prompt_messages(
        system_prompt="System rules",
        user_message="hello",
        session_id=sid,
        n_ctx=8192,
        evidence_hits=[],
    ))
    contents = "\n".join(message["content"] for message in built.messages)
    assert "Old answer" not in contents
    assert contents.count("hello") == 1

    cm.persist_turn(
        session_id=sid,
        user_message="hello",
        assistant_message="Greeting reply",
        citations=[{"chunk_id": "fresh"}],
    )
    conn = sqlite_store.get_connection(db)
    try:
        rows = sqlite_store.list_chat_messages(conn, sid)
        assert [int(row["id"]) for row in rows] == [user_id, assistant_id]
        assert rows[1]["content"] == "Greeting reply"
        assert "fresh" in rows[1]["citations_json"]
    finally:
        conn.close()


def test_service_threads_replace_message_id_to_context_manager(tmp_path):
    db = tmp_path / "state.db"
    sid, user_id, assistant_id = _seed_turn(db)
    svc = RAGService(
        llm=type("_OffLLM", (), {"enabled": False})(),
        sqlite_path=db,
        lancedb_dir=tmp_path / "lancedb",
        duckdb_path=tmp_path / "tabular.duckdb",
    )

    async def run():
        return [event async for event in svc.answer_stream_events(
            message="hello",
            session_id=sid,
            replace_message_id=assistant_id,
        )]

    events = asyncio.run(run())
    assert any(event.name == "done" and event.data.get("ok") for event in events)
    assert svc.context_manager.replace_message_id == assistant_id
    conn = sqlite_store.get_connection(db)
    try:
        rows = sqlite_store.list_chat_messages(conn, sid)
        assert [int(row["id"]) for row in rows] == [user_id, assistant_id]
        assert rows[1]["content"] != "Old answer"
    finally:
        conn.close()


def test_chat_api_resolves_replace_target_and_updates_that_assistant(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    sid, user_id, assistant_id = _seed_turn(db)
    monkeypatch.setattr(chat_api, "get_connection", lambda: sqlite_store.get_connection(db))

    assert chat_api._resolve_replace_target(assistant_id, sid) == (sid, assistant_id)
    assert chat_api._resolve_replace_target(assistant_id, sid + 5) == (sid + 5, None)
    assert chat_api._resolve_replace_target(assistant_id, None) == (sid, assistant_id)
    assert chat_api._resolve_replace_target(user_id, sid) == (sid, None)

    updated_id = chat_api._persist_stream_metadata(
        sid,
        {"confidence": {"level": "high"}},
        replace_message_id=assistant_id,
    )
    assert updated_id == assistant_id
    conn = sqlite_store.get_connection(db)
    try:
        rows = sqlite_store.list_chat_messages(conn, sid)
        assert len(rows) == 2
        assert '"high"' in rows[1]["metadata_json"]
    finally:
        conn.close()
