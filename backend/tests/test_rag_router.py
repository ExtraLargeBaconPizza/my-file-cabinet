from __future__ import annotations

import asyncio

from backend.rag.router import IntentRouter


def test_router_heuristics_all_paths():
    router = IntentRouter(llm_client=None)
    cases = [
        ("hello there", "CONVERSATIONAL", False),
        ("thank you", "CONVERSATIONAL", False),
        ("test", "CONVERSATIONAL", False),
        ("how are you?", "CONVERSATIONAL", False),
        ("this is just a statement", "CONVERSATIONAL", False),
        ("ts", "CONVERSATIONAL", False),
        ("What folders do you have access to?", "CONVERSATIONAL", False),
        ("What can you do?", "CONVERSATIONAL", False),
        ("What is our clinic's copay policy?", "DIRECT_LOOKUP", False),
        ("Compare the indemnification clauses across Vendor A and Vendor B and flag discrepancies", "MULTIHOP_REASONING", True),
        ("What is the total amount by vendor in the spreadsheet?", "TABULAR_ANALYTICS", True),
    ]
    for q, expected, thinking in cases:
        d = asyncio.run(router.route(q, use_llm=False))
        assert d.intent == expected
        assert d.thinking_enabled is thinking


def test_router_heuristic_domain_hints():
    router = IntentRouter(llm_client=None)
    cases = [
        ("hello there", "general_business"),
        ("What is our clinic's copay policy?", "healthcare"),
        ("What is the total amount by vendor in the spreadsheet?", "accounting_finance"),
        ("Compare the indemnification clauses across Vendor A and Vendor B and flag discrepancies", "legal_compliance"),
        ("When is the property inspection for the lease?", "real_estate_trades"),
        ("Which regulation requires this agency reporting?", "government_compliance"),
    ]
    for q, expected in cases:
        d = asyncio.run(router.route(q, use_llm=False))
        assert d.domain_hint == expected, q


def test_router_uses_llm_domain_hint_in_classification_call():
    captured = {}

    class DomainLLM:
        async def chat_completion(self, messages, **kwargs):
            captured["system"] = messages[0]["content"]
            class R:
                content = '{"intent":"DIRECT_LOOKUP","domain":"healthcare","filters":{},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=DomainLLM())
    d = asyncio.run(router.route("Summarize the weekly status note from last week", use_llm=True))
    assert "domain" in captured["system"]
    assert d.intent == "DIRECT_LOOKUP"
    assert d.domain_hint == "healthcare"


def test_router_invalid_llm_domain_falls_back_to_heuristic_hint():
    class UnknownDomainLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"DIRECT_LOOKUP","domain":"space_law","filters":{},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=UnknownDomainLLM())
    d = asyncio.run(router.route("Summarize the weekly status note from last week", use_llm=True))
    assert d.domain_hint == "general_business"
    d2 = asyncio.run(router.route("Compare the contract clauses from last year", use_llm=True))
    assert d2.domain_hint == "legal_compliance"


def test_router_heuristic_override_keeps_llm_domain_hint():
    class OverrideLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"DIRECT_LOOKUP","domain":"legal_compliance","filters":{},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=OverrideLLM())
    d = asyncio.run(router.route("What is the total amount by vendor in the spreadsheet?", use_llm=True))
    assert d.intent == "TABULAR_ANALYTICS"
    assert d.domain_hint == "legal_compliance"


def test_router_llm_classification_fallback_to_heuristic_when_bad():
    class BadLLM:
        async def chat_completion(self, messages, **kwargs):
            class R: content = "not json"
            return R()
    router = IntentRouter(llm_client=BadLLM())
    d = asyncio.run(router.route("Compare contract A and contract B for termination dates", use_llm=True))
    assert d.intent == "MULTIHOP_REASONING"


def test_router_drops_invalid_llm_file_type_filter():
    class FilterLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"DIRECT_LOOKUP","filters":{"file_type":"recipes"},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=FilterLLM())
    d = asyncio.run(router.route("Which recipe uses more Oak Planks?", use_llm=True))
    assert "file_type" not in d.filters

    class ValidFilterLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"DIRECT_LOOKUP","filters":{"file_type":"json"},"subqueries":[],"reason":"test"}'
            return R()

    router2 = IntentRouter(llm_client=ValidFilterLLM())
    d2 = asyncio.run(router2.route("Which recipe uses more Oak Planks?", use_llm=True))
    assert d2.filters.get("file_type") == "json"
