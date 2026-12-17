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
