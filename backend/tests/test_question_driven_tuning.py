from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from backend.rag.prompts import get_domain_preset
from backend.rag.router import RouteDecision
from backend.rag.service import RAGService
from backend.rag import tabular_answerer as tabular_answerer_module


class _FakeLLM:
    enabled = True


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


def test_answer_stream_resolves_preset_from_route_domain_hint():
    svc = RAGService(llm=_FakeLLM())
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=True, filters={}, reason="test", domain_hint="healthcare")

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard"):
        captured["preset"] = preset
        captured["thinking_level"] = thinking_level
        yield "event: done\ndata: {\"ok\": true}\n\n"

    svc.router.route = fake_route
    svc._stream_direct_lookup = fake_direct

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="Summarize the weekly note")]

    events = _parse_sse(asyncio.run(collect()))
    assert captured["preset"].key == "healthcare"
    assert captured["thinking_level"] == "brief"
    route_events = [data for name, data in events if name == "route"]
    assert route_events and route_events[0]["domain_hint"] == "healthcare"


def test_answer_stream_defaults_to_general_preset_when_hint_unknown():
    svc = RAGService(llm=_FakeLLM())
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="META", thinking_enabled=False, filters={}, reason="test", domain_hint="unknown_domain", meta_kind="greeting")

    async def fake_meta(message, preset, *, session_id, meta_kind="", cancel_check=lambda: False):
        captured["preset"] = preset
        yield "event: done\ndata: {\"ok\": true}\n\n"

    svc.router.route = fake_route
    svc._stream_meta = fake_meta

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="hello")]

    asyncio.run(collect())
    assert captured["preset"].key == "general_business"


def test_tabular_fallback_preserves_thinking_flag(monkeypatch):
    import backend.rag.service as service_module

    svc = RAGService(llm=type("_DisabledLLM", (), {"enabled": False})())
    captured: dict = {}

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, thinking_level="off", effort="standard"):
        captured["thinking_level"] = thinking_level
        yield "event: done\ndata: {\"ok\": true}\n\n"

    card = {
        "file_id": 1,
        "file_path": "C:/docs/budget.xlsx",
        "section_header": "Table Schema: Sheet1",
        "text": "Table: Sheet1\nRows: 1",
        "table_name": "tbl_1_sheet1",
        "sheet_name": "Sheet1",
    }
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [card])
    monkeypatch.setattr(service_module, "_pick_relevant_schema_cards", lambda query, cards: cards)
    monkeypatch.setattr(
        tabular_answerer_module,
        "validate_read_only_sql",
        lambda *args, **kwargs: SimpleNamespace(ok=False, reason="blocked", normalized_sql=""),
    )
    svc._stream_direct_lookup = fake_direct

    async def collect():
        return [
            chunk
            async for chunk in svc._stream_tabular(
                "What is the vendor row in Sheet1?",
                get_domain_preset("general_business"),
                {},
                session_id=None,
                cancel_check=lambda: False,
            )
        ]

    asyncio.run(collect())
    assert captured["thinking_level"] == "brief"
