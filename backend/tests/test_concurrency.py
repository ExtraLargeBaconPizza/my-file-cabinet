from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

from backend.rag import conversation
from backend.rag.context_manager import ContextManager


def test_lancedb_write_lock_is_shared_between_store_and_indexer():
    from backend.ingestion import indexer
    from backend.storage import lancedb_store

    assert indexer._LANCEDB_WRITE_LOCK is lancedb_store.LANCEDB_WRITE_LOCK


def test_indexer_upsert_waits_for_shared_lancedb_write_lock(monkeypatch):
    from backend.ingestion.indexer import ChunkDraft, upsert_chunks_to_lancedb
    from backend.storage import lancedb_store

    calls: list[int] = []

    class _Merge:
        def when_matched_update_all(self):
            return self

        def when_not_matched_insert_all(self):
            return self

        def execute(self, rows):
            calls.append(len(rows))

    class _FakeTable:
        def merge_insert(self, key):
            assert key == "chunk_id"
            return _Merge()

    monkeypatch.setattr("backend.ingestion.indexer.open_chunks_table", lambda *args, **kwargs: _FakeTable())
    draft = ChunkDraft("c1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "text", [0.0] * 1024)
    lock_held = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    errors: list[BaseException] = []

    def holder():
        with lancedb_store.LANCEDB_WRITE_LOCK:
            lock_held.set()
            release.wait(5)

    def writer():
        try:
            upsert_chunks_to_lancedb([draft], None)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
        finally:
            finished.set()

    hold_thread = threading.Thread(target=holder)
    hold_thread.start()
    assert lock_held.wait(5)
    write_thread = threading.Thread(target=writer)
    write_thread.start()
    assert not finished.wait(0.15)
    assert calls == []
    release.set()
    hold_thread.join(5)
    write_thread.join(5)
    assert finished.is_set()
    assert not errors
    assert calls == [1]


def _run_with_ticker(coro_factory):
    ticks = {"count": 0}

    async def scenario():
        async def ticker():
            while True:
                ticks["count"] += 1
                await asyncio.sleep(0.01)

        task = asyncio.create_task(ticker())
        try:
            return await coro_factory()
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    started = time.monotonic()
    result = asyncio.run(scenario())
    elapsed = time.monotonic() - started
    return result, ticks["count"], elapsed


def test_followup_rewrite_offloads_sqlite_and_keeps_event_loop_ticking(monkeypatch):
    def slow_load(svc, session_id):
        time.sleep(0.2)
        return [{"role": "user", "content": "Earlier question about Vendor A"}]

    class _FakeLLM:
        enabled = True

        async def chat_completion(self, **kwargs):
            class R:
                content = "Vendor B payment terms"

            return R()

    svc = SimpleNamespace(llm=_FakeLLM(), sqlite_path=None)
    monkeypatch.setattr(conversation, "_load_followup_messages", slow_load)

    async def run():
        return await conversation._rewrite_followup_query(
            svc, "What about the second one?", 1, lambda: False
        )

    result, ticks, elapsed = _run_with_ticker(run)
    assert result == "Vendor B payment terms"
    assert elapsed >= 0.15
    assert ticks >= 5


def test_context_build_offloads_sqlite_and_keeps_event_loop_ticking(monkeypatch):
    cm = ContextManager(llm=None)

    def slow_state(*, session_id, domain_profile):
        time.sleep(0.2)
        return 1, [], ""

    monkeypatch.setattr(cm, "_load_prompt_state", slow_state)
    monkeypatch.setattr(cm, "_load_summary", lambda session_id: None)

    async def run():
        return await cm.build_prompt_messages(
            system_prompt="System rules",
            user_message="Hello",
            session_id=None,
            domain_profile="general_business",
            n_ctx=2048,
            evidence_hits=[],
        )

    built, ticks, elapsed = _run_with_ticker(run)
    assert built.session_id == 1
    assert elapsed >= 0.15
    assert ticks >= 5


def test_meta_stream_offloads_context_persistence_and_keeps_event_loop_ticking():
    from backend.rag.document_answerer import _stream_meta

    class _FakeContextManager:
        def ensure_session(self, session_id, *, domain_profile):
            return 7

        def persist_turn(self, **kwargs):
            time.sleep(0.2)

    svc = SimpleNamespace(
        context_manager=_FakeContextManager(),
        sqlite_path=None,
        _meta_answer=lambda meta_kind: "Hello from meta",
        _n_ctx=lambda: 2048,
    )
    preset = SimpleNamespace(key="general_business")

    async def run():
        return [
            event
            async for event in _stream_meta(
                svc,
                "hello",
                preset,
                session_id=None,
                meta_kind="greeting",
            )
        ]

    events, ticks, elapsed = _run_with_ticker(run)
    assert [event.name for event in events] == ["token", "done"]
    assert events[0].data["text"] == "Hello from meta"
    assert events[-1].data["session_id"] == 7
    assert elapsed >= 0.15
    assert ticks >= 5
