from __future__ import annotations

from backend.rag.prompts import DOMAIN_PRESETS, get_domain_preset, build_system_prompt


def test_all_domain_presets_present_and_distinct():
    expected = {"legal_compliance", "healthcare", "government_compliance", "accounting_finance", "real_estate_trades", "general_business"}
    assert set(DOMAIN_PRESETS.keys()) == expected
    temps = {k: v.temperature for k, v in DOMAIN_PRESETS.items()}
    assert temps["legal_compliance"] == 0.1
    assert temps["healthcare"] == 0.1
    assert temps["government_compliance"] == 0.1
    assert temps["accounting_finance"] == 0.1
    assert temps["real_estate_trades"] == 0.2
    assert temps["general_business"] == 0.2
    assert all(value <= 0.2 for value in temps.values())
    prompts = {k: build_system_prompt(v) for k, v in DOMAIN_PRESETS.items()}
    assert len(set(prompts.values())) == 6
    assert "verbatim" in prompts["legal_compliance"].lower()
    assert "not medical advice" in prompts["healthcare"].lower()
    assert "clause numbers" in prompts["government_compliance"].lower()
    assert "never estimate numeric sums" in prompts["accounting_finance"].lower()
    assert "inspection dates" in prompts["real_estate_trades"].lower()
    assert "balanced evidence" in prompts["general_business"].lower()


def test_get_domain_preset_fallback():
    assert get_domain_preset(None).key == "general_business"
    assert get_domain_preset("unknown").key == "general_business"
