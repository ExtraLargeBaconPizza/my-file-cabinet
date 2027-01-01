from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from backend.rag.prompts import get_domain_preset
from backend.rag.router import IntentRouter, RouteDecision
from backend.rag.service import RAGService
from backend.rag.thinking import bump_thinking_level, max_tokens_for_level, thinking_level_for_question
from backend.rag.events import RagEvent


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events = []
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


def test_thinking_level_scales_to_question_type_and_difficulty():
    assert thinking_level_for_question("hello", "META") == "off"
    assert thinking_level_for_question("What is the total by vendor?", "TABULAR_ANALYTICS") == "off"
    assert thinking_level_for_question("this is just a statement", "DIRECT_LOOKUP", reason="heuristic: non-question request (grounded lookup)") == "off"
    assert thinking_level_for_question("Who is the spouse of the Green performer?", "MULTIHOP_REASONING") == "full"
    assert thinking_level_for_question("What is our clinic's copay policy?", "DIRECT_LOOKUP") == "off"
    assert thinking_level_for_question("Summarize the meeting", "DIRECT_LOOKUP") == "off"
    assert thinking_level_for_question(
        "Compare the payment terms in the Vendor A agreement and the Vendor B agreement and flag differences",
        "DIRECT_LOOKUP",
    ) == "off"


def test_route_decision_derives_level_from_boolean():
    enabled = RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=True, reason="test")
    disabled = RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, reason="test")
    assert enabled.thinking_level == "brief" and enabled.thinking_enabled is True
    assert disabled.thinking_level == "off" and disabled.thinking_enabled is False


def test_bump_thinking_level_for_weak_or_scattered_evidence():
    assert bump_thinking_level("brief", best_rerank_score=0.9, threshold=0.1, distinct_files=2) == "brief"
    assert bump_thinking_level("brief", best_rerank_score=0.2, threshold=0.1, distinct_files=2) == "full"
    assert bump_thinking_level("brief", best_rerank_score=0.9, threshold=0.1, distinct_files=5) == "full"
    assert bump_thinking_level("off", best_rerank_score=0.0, threshold=0.1, distinct_files=5) == "off"
    assert bump_thinking_level("full", best_rerank_score=0.0, threshold=0.1, distinct_files=9) == "full"
    assert max_tokens_for_level("off") == 1024
    assert max_tokens_for_level("brief") == 1600
    assert max_tokens_for_level("full") == 2400


def test_router_sets_three_levels_on_heuristic_paths():
    router = IntentRouter(llm_client=None)
    assert asyncio.run(router.route("hello there", use_llm=False)).thinking_level == "off"
    simple = asyncio.run(router.route("What is the notice period?", use_llm=False))
    assert simple.intent == "DIRECT_LOOKUP" and simple.thinking_level == "off"
    summary = asyncio.run(router.route("Summarize the contract", use_llm=False))
    assert summary.thinking_level == "off"
    multi = asyncio.run(router.route("Who is the spouse of the Green performer?", use_llm=False))
    assert multi.intent == "MULTIHOP_REASONING" and multi.thinking_level == "full"


class _FakeLLM:
    enabled = True


def test_answer_stream_deep_effort_forces_full_thinking_and_passes_effort():
    svc = RAGService(llm=_FakeLLM())
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=True, filters={}, reason="test", domain_hint="general_business")

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard"):
        captured["thinking_level"] = thinking_level
        captured["effort"] = effort
        yield RagEvent("done", {"ok": True})

    svc.router.route = fake_route
    svc._stream_direct_lookup = fake_direct

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="Who was the duke?", effort="deep")]

    events = _parse_sse(asyncio.run(collect()))
    assert captured == {"thinking_level": "full", "effort": "deep"}
    route = next(data for name, data in events if name == "route")
    assert route["thinking_level"] == "full"
    assert route["effort"] == "deep"


def test_answer_stream_standard_effort_keeps_routed_level():
    svc = RAGService(llm=_FakeLLM())
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters={}, reason="test", domain_hint="general_business")

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard"):
        captured["thinking_level"] = thinking_level
        captured["effort"] = effort
        yield RagEvent("done", {"ok": True})

    svc.router.route = fake_route
    svc._stream_direct_lookup = fake_direct

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="What is our policy?")]

    events = _parse_sse(asyncio.run(collect()))
    route = next(data for name, data in events if name == "route")
    assert route["thinking_level"] == "off"
    assert route["effort"] == "standard"
    assert captured["thinking_level"] == "off"


class _AlternatesLLM:
    enabled = True

    async def chat_completion(self, **kwargs):
        class R:
            content = '["payment terms vendor agreement", "vendor agreement payment terms", "third alternate"]'
        return R()


def test_search_alternates_parses_dedupes_and_limits():
    svc = RAGService(llm=_AlternatesLLM())
    alternates = asyncio.run(
        svc._search_alternates("What are the payment terms in the vendor agreement?", lambda: False)
    )
    assert alternates == ["payment terms vendor agreement", "vendor agreement payment terms"]


class _RecordingLLM:
    enabled = True

    def __init__(self, tokens=("Answer.",)):
        self.tokens = tokens
        self.stream_kwargs: list[dict] = []

    async def stream_chat(self, *, messages, **kwargs):
        self.stream_kwargs.append(kwargs)
        for token in self.tokens:
            yield {"type": "token", "text": token}
        yield {"type": "done"}

    async def chat_completion(self, **kwargs):
        class R:
            content = '{"verdict":"supported","reason":"ok"}'
        return R()


class _FakeContextManager:
    async def build_prompt_messages(self, **kwargs):
        return SimpleNamespace(session_id=1, summary_updated=False, overflow_reduced=False, messages=[])

    def persist_turn(self, **kwargs):
        pass


def _hit(score: float, file_path: str = "C:/docs/a.pdf"):
    return SimpleNamespace(
        chunk_id="c1",
        file_id=1,
        file_path=file_path,
        folder_tag="docs",
        file_type="pdf",
        page_number=1,
        section_header="Terms",
        effective_date="",
        entities_json="[]",
        text="The notice period is thirty days.",
        bbox_json="[]",
        rerank_score=score,
    )


def _service_with_retrieval(score: float, threshold: float, llm: _RecordingLLM, *, files: int = 1):
    chunks = [_hit(score, f"C:/docs/{i}.pdf") for i in range(files)]
    svc = RAGService(llm=llm)
    svc.context_manager = _FakeContextManager()
    svc._n_ctx = lambda: 8192
    svc.retriever = SimpleNamespace(
        reranker=None,
        retrieve=lambda query, **kwargs: {"chunks": chunks, "refused": False, "best_rerank_score": score, "threshold": threshold},
    )
    return svc


def test_direct_lookup_disables_thinking_with_off_tokens():
    llm = _RecordingLLM()
    svc = _service_with_retrieval(0.95, 0.1, llm)
    preset = get_domain_preset("general_business")

    async def collect():
        return [
            chunk
            async for chunk in svc._stream_direct_lookup(
                "What is the notice period?", preset, {}, session_id=None, thinking_level="full"
            )
        ]

    events = _parse_sse(asyncio.run(collect()))
    retrieval = next(data for name, data in events if name == "retrieval")
    assert retrieval["thinking_level"] == "off"
    assert llm.stream_kwargs[0]["enable_thinking"] is False
    assert llm.stream_kwargs[0]["max_tokens"] == 1024


def test_direct_lookup_does_not_enable_thinking_for_marginal_evidence():
    llm = _RecordingLLM()
    svc = _service_with_retrieval(0.2, 0.1, llm)
    preset = get_domain_preset("general_business")

    async def collect():
        return [
            chunk
            async for chunk in svc._stream_direct_lookup(
                "What is the notice period?", preset, {}, session_id=None, thinking_level="brief"
            )
        ]

    events = _parse_sse(asyncio.run(collect()))
    retrieval = next(data for name, data in events if name == "retrieval")
    assert retrieval["thinking_level"] == "off"
    assert llm.stream_kwargs[0]["enable_thinking"] is False
    assert llm.stream_kwargs[0]["max_tokens"] == 1024


def test_answer_stream_done_event_reports_duration():
    svc = RAGService(llm=_FakeLLM())

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="META", thinking_enabled=False, filters={}, reason="test", domain_hint="general_business", meta_kind="greeting")

    async def fake_meta(message, preset, *, session_id, meta_kind="", cancel_check=lambda: False):
        yield RagEvent("done", {"ok": True})

    svc.router.route = fake_route
    svc._stream_meta = fake_meta

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="hello")]

    events = _parse_sse(asyncio.run(collect()))
    done = next(data for name, data in events if name == "done")
    assert isinstance(done.get("duration_seconds"), (int, float))
    assert done["duration_seconds"] >= 0


def test_chat_metadata_captures_done_duration():
    from backend.api.chat import _collect_metadata

    metadata: dict = {}
    done, metadata = _collect_metadata(RagEvent("done", {"ok": True, "duration_seconds": 12.5}), metadata)
    assert done["duration_seconds"] == 12.5
    assert metadata["duration_seconds"] == 12.5


def test_direct_lookup_deep_effort_uses_full_thinking_and_zero_temperature():
    llm = _RecordingLLM()
    svc = _service_with_retrieval(0.95, 0.1, llm)
    svc.llm.chat_completion = _AlternatesLLM().chat_completion
    preset = get_domain_preset("general_business")

    async def collect():
        return [
            chunk
            async for chunk in svc._stream_direct_lookup(
                "What is the notice period?", preset, {}, session_id=None, thinking_level="brief", effort="deep"
            )
        ]

    events = _parse_sse(asyncio.run(collect()))
    retrieval = next(data for name, data in events if name == "retrieval")
    assert retrieval["thinking_level"] == "full"
    assert llm.stream_kwargs[0]["enable_thinking"] is True
    assert llm.stream_kwargs[0]["max_tokens"] == 2400
    assert llm.stream_kwargs[0]["temperature"] == 0.0
