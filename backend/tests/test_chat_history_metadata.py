from __future__ import annotations

import asyncio
import json

from backend.api import chat as chat_api
from backend.storage import sqlite_store


def test_chat_history_detail_restores_assistant_metadata(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        session = sqlite_store.create_chat_session(conn, title="Contract review")
        sid = int(session["id"])
        sqlite_store.add_chat_message(conn, session_id=sid, role="user", content="What was revenue?")
        assistant = sqlite_store.add_chat_message(
            conn,
            session_id=sid,
            role="assistant",
            content="Revenue was $41.8 million. [[cite:1:1:c1]]",
            citations=[{"file_id": 1, "page_number": 1, "chunk_id": "c1", "file_path": "C:/docs/a.pdf"}],
        )
        metadata = {
            "route": {"intent": "DIRECT_LOOKUP", "domain_hint": "accounting_finance"},
            "verification": {"stage": "deterministic", "verdict": "pass"},
            "confidence": {"level": "high", "score": 88, "abstained": False, "signals": {}},
            "revised": False,
            "refused": False,
        }
        assert sqlite_store.update_last_assistant_message_metadata(conn, sid, metadata) is True
        row = conn.execute("SELECT metadata_json FROM chat_messages WHERE id=?", (int(assistant["id"]),)).fetchone()
        assert json.loads(row["metadata_json"])["confidence"]["score"] == 88
    finally:
        conn.close()

    monkeypatch.setattr(chat_api, "get_connection", lambda: sqlite_store.get_connection(db))
    detail = asyncio.run(chat_api.chat_session_detail(sid))
    assistant_message = [m for m in detail["messages"] if m["role"] == "assistant"][0]
    assert assistant_message["metadata"]["route"]["intent"] == "DIRECT_LOOKUP"
    assert assistant_message["metadata"]["confidence"]["level"] == "high"
    assert assistant_message["metadata"]["verification"]["verdict"] == "pass"
    assert assistant_message["citations"][0]["chunk_id"] == "c1"
