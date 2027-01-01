from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService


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


def _hit():
    return SimpleNamespace(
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
        return {"chunks": [_hit()], "best_rerank_score": 1.0, "threshold": 0.18}


class _FailingLLM:
    enabled = True

    async def stream_chat(self, **kwargs):
        raise RuntimeError("model crashed")
        yield  # pragma: no cover


def _service_with_failing_llm(tmp_path: Path) -> tuple[RAGService, dict]:
    svc = RAGService(
        llm=_FailingLLM(),
        sqlite_path=tmp_path / "state.db",
        lancedb_dir=tmp_path / "lancedb",
        duckdb_path=tmp_path / "tabular.duckdb",
    )
    svc.retriever = _FakeRetriever()
    state = {"persisted": 0}

    class _FakeContext:
        session_id = 7

        async def build_prompt_messages(self, **kwargs):
            return SimpleNamespace(
                session_id=7,
                summary_updated=False,
                overflow_reduced=False,
                messages=[{"role": "user", "content": kwargs.get("user_message", "")}],
            )

        def persist_turn(self, **kwargs):
            state["persisted"] += 1

    svc.context_manager = _FakeContext()
    return svc, state


def test_failed_generation_emits_error_done_without_persisting(tmp_path: Path):
    svc, state = _service_with_failing_llm(tmp_path)

    async def run():
        return [ev async for ev in svc._stream_direct_lookup(
            "What is the policy?",
            get_domain_preset("general_business"),
            {},
            session_id=7,
        )]

    events = _parse_sse(asyncio.run(run()))
    done = next(data for name, data in events if name == "done")
    assert done["ok"] is False
    assert "retryable" not in done
    assert "model crashed" in done["error"]
    assert state["persisted"] == 0
    assert not any(name == "token" for name, _ in events)


def test_unexpected_answer_stream_error_emits_error_done(tmp_path: Path):
    svc, state = _service_with_failing_llm(tmp_path)

    async def boom(*args, **kwargs):
        raise RuntimeError("routing failed")

    svc.router.route = boom

    async def run():
        return [ev async for ev in svc.answer_stream(message="What is the policy?")]

    events = _parse_sse(asyncio.run(run()))
    done = next(data for name, data in events if name == "done")
    assert done["ok"] is False
    assert "retryable" not in done
    assert state["persisted"] == 0


def test_empty_generation_is_not_retried(tmp_path: Path):
    class _EmptyLLM:
        enabled = True

        def __init__(self):
            self.calls = 0

        async def stream_chat(self, **kwargs):
            self.calls += 1
            yield {"type": "done", "meta": {}}

    svc = RAGService(
        llm=_EmptyLLM(),
        sqlite_path=tmp_path / "state.db",
        lancedb_dir=tmp_path / "lancedb",
        duckdb_path=tmp_path / "tabular.duckdb",
    )
    svc.retriever = _FakeRetriever()
    state = {"persisted": 0}

    class _FakeContext:
        session_id = 7

        async def build_prompt_messages(self, **kwargs):
            return SimpleNamespace(
                session_id=7,
                summary_updated=False,
                overflow_reduced=False,
                messages=[{"role": "user", "content": kwargs.get("user_message", "")}],
            )

        def persist_turn(self, **kwargs):
            state["persisted"] += 1

    svc.context_manager = _FakeContext()
    finalized = {"answer": None}

    async def fake_finalize(**kwargs):
        finalized["answer"] = kwargs.get("answer")
        return kwargs.get("answer"), kwargs.get("citations") or [], []

    svc._finalize_document_answer = fake_finalize

    async def run():
        return [ev async for ev in svc._stream_direct_lookup(
            "What is the policy?",
            get_domain_preset("general_business"),
            {},
            session_id=7,
        )]

    events = _parse_sse(asyncio.run(run()))
    done = next(data for name, data in events if name == "done")
    assert svc.llm.calls == 1
    assert done["ok"] is True
    assert finalized["answer"]
    assert state["persisted"] == 1


def test_leading_evidence_filler_is_stripped_from_stream(tmp_path: Path):
    class _FillerLLM:
        enabled = True

        async def stream_chat(self, **kwargs):
            yield {"type": "token", "text": "Based on the provided evidence, "}
            yield {"type": "token", "text": "the board must approve it. [[cite:1:0:abc]]"}
            yield {"type": "token", "text": " The policy states this."}
            yield {"type": "done", "meta": {"finish_reason": "stop"}}

    svc = RAGService(
        llm=_FillerLLM(),
        sqlite_path=tmp_path / "state.db",
        lancedb_dir=tmp_path / "lancedb",
        duckdb_path=tmp_path / "tabular.duckdb",
    )
    svc.retriever = _FakeRetriever()

    class _FakeContext:
        session_id = 7

        async def build_prompt_messages(self, **kwargs):
            return SimpleNamespace(
                session_id=7,
                summary_updated=False,
                overflow_reduced=False,
                messages=[{"role": "user", "content": kwargs.get("user_message", "")}],
            )

        def persist_turn(self, **kwargs):
            pass

    svc.context_manager = _FakeContext()
    finalized = {"answer": None}

    async def fake_finalize(**kwargs):
        finalized["answer"] = kwargs.get("answer")
        return kwargs.get("answer"), kwargs.get("citations") or [], []

    svc._finalize_document_answer = fake_finalize

    async def run():
        return [ev async for ev in svc._stream_direct_lookup(
            "What is the policy?",
            get_domain_preset("general_business"),
            {},
            session_id=7,
        )]

    events = _parse_sse(asyncio.run(run()))
    tokens = "".join(data.get("text", "") for name, data in events if name == "token")
    assert not tokens.startswith("Based on")
    assert tokens.startswith("The board must approve it.")
    assert finalized["answer"] == tokens


def test_leading_filler_filter_passes_normal_text_immediately():
    from backend.rag.document_answerer import _LeadingFillerFilter

    filler = _LeadingFillerFilter()
    assert filler.feed("The ") == "The "
    assert filler.feed("board approves.") == "board approves."
    assert filler.flush() == ""

    stripped = _LeadingFillerFilter()
    assert stripped.feed("Based on the ") == ""
    assert stripped.feed("provided evidence, the board") == "The board"
    assert stripped.flush() == ""
