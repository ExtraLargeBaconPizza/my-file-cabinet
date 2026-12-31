from __future__ import annotations

import asyncio

from backend.rag.router import IntentRouter


def test_router_heuristics_all_paths():
    router = IntentRouter(llm_client=None)
    cases = [
        ("hello there", "META", "off"),
        ("thank you", "META", "off"),
        ("test", "META", "off"),
        ("how are you?", "META", "off"),
        ("this is just a statement", "DIRECT_LOOKUP", "off"),
        ("ts", "DIRECT_LOOKUP", "off"),
        ("What folders do you have access to?", "META", "off"),
        ("What can you do?", "META", "off"),
        ("How do citations work?", "META", "off"),
        ("hello, what is our clinic's copay policy?", "DIRECT_LOOKUP", "brief"),
        ("write a poem about our company", "DIRECT_LOOKUP", "off"),
        ("summarize that", "DIRECT_LOOKUP", "full"),
        ("What files mention the copayment policy?", "DIRECT_LOOKUP", "brief"),
        ("What is our clinic's copay policy?", "DIRECT_LOOKUP", "brief"),
        ("in 2010 what was the net change in net revenue in millions", "DIRECT_LOOKUP", "brief"),
        ("Who is the spouse of the Green performer?", "MULTIHOP_REASONING", "full"),
        ("Who founded the company that distributed the film UHF?", "MULTIHOP_REASONING", "full"),
        ("Compare the indemnification clauses across Vendor A and Vendor B and flag discrepancies", "MULTIHOP_REASONING", "full"),
        ("What is the total amount by vendor in the spreadsheet?", "TABULAR_ANALYTICS", "off"),
    ]
    for q, expected, level in cases:
        d = asyncio.run(router.route(q, use_llm=False))
        assert d.intent == expected, q
        assert d.thinking_level == level, q
        assert d.thinking_enabled is (level != "off"), q


def test_router_heuristic_domain_hints():
    router = IntentRouter(llm_client=None)
    cases = [
        ("hello there", "general_business"),
        ("What is our clinic's copay policy?", "healthcare"),
        ("What is the total amount by vendor in the spreadsheet?", "accounting_finance"),
        ("in 2010 what was the net change in net revenue in millions", "accounting_finance"),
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
                content = '{"intent":"TABULAR_ANALYTICS","domain":"accounting_finance","filters":{},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=OverrideLLM())
    d = asyncio.run(router.route("What is our clinic's copay policy?", use_llm=True))
    assert d.intent == "DIRECT_LOOKUP"
    assert d.domain_hint == "accounting_finance"


def test_router_skips_llm_for_decisive_heuristics():
    calls = []

    class CountingLLM:
        async def chat_completion(self, messages, **kwargs):
            calls.append(1)
            class R:
                content = '{"intent":"DIRECT_LOOKUP","domain":"legal_compliance","filters":{},"subqueries":[],"reason":"x"}'
            return R()

    router = IntentRouter(llm_client=CountingLLM())
    tabular = asyncio.run(router.route("What is the total amount by vendor in the spreadsheet?", use_llm=True))
    statement = asyncio.run(router.route("this is just a statement", use_llm=True))
    assert tabular.intent == "TABULAR_ANALYTICS"
    assert statement.intent == "DIRECT_LOOKUP"
    assert calls == []

    lookup = asyncio.run(router.route("What is our clinic's copay policy?", use_llm=True))
    assert lookup.intent == "DIRECT_LOOKUP"
    assert len(calls) == 1


def test_router_heuristic_lookup_overrides_llm_meta():
    class MetaLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"META","domain":"accounting_finance","filters":{},"subqueries":[],"reason":"misclassified"}'
            return R()

    router = IntentRouter(llm_client=MetaLLM())
    d = asyncio.run(router.route("in 2010 what was the net change in net revenue in millions", use_llm=True))
    assert d.intent == "DIRECT_LOOKUP"
    assert d.thinking_level == "brief"
    assert d.thinking_enabled is True
    assert d.domain_hint == "accounting_finance"


def test_router_legacy_conversational_label_never_opens_meta_path():
    class LegacyConversationalLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"CONVERSATIONAL","domain":"general_business","filters":{},"subqueries":[],"reason":"legacy"}'
            return R()

    router = IntentRouter(llm_client=LegacyConversationalLLM())
    d = asyncio.run(router.route("What is the notice period in the vendor agreement?", use_llm=True))
    assert d.intent == "DIRECT_LOOKUP"


def test_router_bridge_heuristic_overrides_llm_direct_lookup():
    class DirectLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"DIRECT_LOOKUP","domain":"general_business","filters":{},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=DirectLLM())
    d = asyncio.run(router.route("Who is the spouse of the Green performer?", use_llm=True))
    assert d.intent == "MULTIHOP_REASONING"
    assert d.thinking_enabled is True


def test_router_bridge_patterns_are_domain_general():
    router = IntentRouter(llm_client=None)
    for q in (
        "Who manages the company that operates the warehouse for Acme?",
        "Which organization owns the supplier of Beta?",
        "Who is the advisor to the director of Gamma?",
        "Which firm succeeded the owner of Delta?",
        "Who is Acme's regional manager?",
        "The arena where the team played can seat how many people?",
        "Who is the founder of the company that manufactures the devices?",
        "Which group was formed by the producer of that album?",
        "What is the name of the facility owned by the operator?",
    ):
        d = asyncio.run(router.route(q, use_llm=False))
        assert d.intent == "MULTIHOP_REASONING", q
        assert d.thinking_enabled is True


def test_router_rejects_llm_meta_for_content_question_without_meta_cue():
    class MetaLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"META","domain":"general_business","filters":{},"subqueries":[],"reason":"misclassified"}'
            return R()

    router = IntentRouter(llm_client=MetaLLM())
    d = asyncio.run(router.route("Describe the quarterly financial outlook for the northeast region in detail", use_llm=True))
    assert d.intent == "DIRECT_LOOKUP"
    assert d.meta_kind == ""


def test_router_llm_classification_fallback_to_heuristic_when_bad():
    class BadLLM:
        async def chat_completion(self, messages, **kwargs):
            class R: content = "not json"
            return R()
    router = IntentRouter(llm_client=BadLLM())
    d = asyncio.run(router.route("Compare contract A and contract B for termination dates", use_llm=True))
    assert d.intent == "MULTIHOP_REASONING"


def test_router_does_not_turn_document_years_into_file_date_filters():
    router = IntentRouter(llm_client=None)
    d = asyncio.run(router.route("How much was the average operating income from 2015 to 2019?", use_llm=False))
    assert d.intent == "TABULAR_ANALYTICS"
    assert "date_range" not in d.filters


def test_sanitize_route_filters_drops_content_period_dates_but_keeps_file_date_filters():
    from backend.rag.service import _sanitize_route_filters

    content_period = _sanitize_route_filters(
        {"date_range": {"start": "2015-01-01", "end": "2015-12-31"}},
        query="How much was the average operating income from 2015 to 2019?",
    )
    assert "date_range" not in content_period

    file_dates = _sanitize_route_filters(
        {"date_range": {"start": "2019-01-01", "end": "2019-12-31"}},
        query="Show documents modified in 2019",
    )
    assert file_dates["date_range"] == {"start": "2019-01-01", "end": "2019-12-31"}

    invalid = _sanitize_route_filters(
        {"date_range": {"start": "2019-13-40", "end": "not-a-date"}},
        query="Files updated in 2019",
    )
    assert "date_range" not in invalid


def test_router_routes_clinical_analytics_to_tabular_but_keeps_summaries_direct():
    router = IntentRouter(llm_client=None)
    for q in (
        "What are the most common medications prescribed to patients diagnosed with Essential hypertension?",
        "Which city has the highest number of registered patients?",
        "What were the counts of acute viral pharyngitis diagnoses in 2024-2026 and 2021-2023?",
        "Among patients prescribed lisinopril, how many had a later systolic blood pressure observation?",
    ):
        d = asyncio.run(router.route(q, use_llm=False))
        assert d.intent == "TABULAR_ANALYTICS", q
    direct = asyncio.run(
        router.route("Summarize the last clinical encounter for patient Jane Doe.", use_llm=False)
    )
    assert direct.intent == "DIRECT_LOOKUP"


def test_router_uses_general_quantitative_cues_for_tabular_intent():
    router = IntentRouter(llm_client=None)
    for q in (
        "What percentage of revenue came from services in 2022?",
        "What is the ratio of expenses to revenue in 2021?",
        "What was the average invoice amount in 2023?",
    ):
        d = asyncio.run(router.route(q, use_llm=False))
        assert d.intent == "TABULAR_ANALYTICS", q
        assert d.thinking_enabled is False
        assert d.thinking_level == "off"
    lookup = asyncio.run(router.route("in 2010 what was the net change in net revenue in millions", use_llm=False))
    assert lookup.intent == "DIRECT_LOOKUP"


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


def test_router_coerces_dict_subqueries_to_plain_strings():
    class DictSubqueryLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = (
                    '{"intent":"MULTIHOP_REASONING","domain":"general_business","filters":{},'
                    '"subqueries":[{"subquery":"Who owns Ciudad Deportiva?"},{"query":"Where is it located?"}],'
                    '"reason":"test"}'
                )
            return R()

    router = IntentRouter(llm_client=DictSubqueryLLM())
    d = asyncio.run(router.route("What entity is the owner of Ciudad Deportiva located in?", use_llm=True))
    assert d.subqueries == ["Who owns Ciudad Deportiva?", "Where is it located?"]
    assert all("{'subquery'" not in s for s in d.subqueries)


def test_router_routes_definitional_questions_to_direct_lookup():
    router = IntentRouter(llm_client=None)
    q = "How is the net average shell egg selling price calculated?"
    d = asyncio.run(router.route(q, use_llm=False))
    assert d.intent == "DIRECT_LOOKUP"
    assert d.route_source == "definitional_rule"


def test_router_overrides_llm_tabular_for_definitional_question():
    class TabularLLM:
        async def chat_completion(self, messages, **kwargs):
            class R:
                content = '{"intent":"TABULAR_ANALYTICS","domain":"accounting_finance","filters":{},"subqueries":[],"reason":"test"}'
            return R()

    router = IntentRouter(llm_client=TabularLLM())
    d = asyncio.run(router.route("How is the net average shell egg selling price calculated?", use_llm=True))
    assert d.intent == "DIRECT_LOOKUP"
    assert d.route_source == "definitional_rule"


def test_router_direct_lookup_does_not_treat_how_much_calculated_as_definitional():
    router = IntentRouter(llm_client=None)
    d = asyncio.run(router.route("How much was the average operating income from 2015 to 2019?", use_llm=False))
    assert d.intent == "TABULAR_ANALYTICS"
    assert d.route_source == "heuristic"
