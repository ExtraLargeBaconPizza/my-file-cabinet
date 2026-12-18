from __future__ import annotations

import asyncio
import json

from backend.rag.router import RouteDecision
from backend.rag.service import RAGService


class _FakeLLM:
    enabled = True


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


def test_answer_stream_resolves_preset_from_route_domain_hint():
    svc = RAGService(llm=_FakeLLM())
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=True, filters={}, reason="test", domain_hint="healthcare")

    async def fake_direct(message, preset, filters, *, session_id, cancel_check, enable_thinking=False):
        captured["preset"] = preset
        captured["enable_thinking"] = enable_thinking
        yield "event: done\ndata: {\"ok\": true}\n\n"

    svc.router.route = fake_route
    svc._stream_direct_lookup = fake_direct

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="Summarize the weekly note")]

    events = _parse_sse(asyncio.run(collect()))
    assert captured["preset"].key == "healthcare"
    assert captured["enable_thinking"] is True
    route_events = [data for name, data in events if name == "route"]
    assert route_events and route_events[0]["domain_hint"] == "healthcare"


def test_answer_stream_defaults_to_general_preset_when_hint_unknown():
    svc = RAGService(llm=_FakeLLM())
    captured: dict = {}

    async def fake_route(query, *, use_llm=True):
        return RouteDecision(intent="CONVERSATIONAL", thinking_enabled=False, filters={}, reason="test", domain_hint="unknown_domain")

    async def fake_conversational(message, preset, *, session_id, cancel_check, enable_thinking=False):
        captured["preset"] = preset
        yield "event: done\ndata: {\"ok\": true}\n\n"

    svc.router.route = fake_route
    svc._stream_conversational = fake_conversational

    async def collect():
        return [chunk async for chunk in svc.answer_stream(message="hello")]

    asyncio.run(collect())
    assert captured["preset"].key == "general_business"
