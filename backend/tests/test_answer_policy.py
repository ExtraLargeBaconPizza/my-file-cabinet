from __future__ import annotations

import asyncio
from types import SimpleNamespace

from backend.rag.answer_policy import build_answer_policy, detect_question_shape, extract_constrained_labels
from backend.rag.grounding import verify_with_llm
from backend.rag.prompts import build_system_prompt, get_domain_preset


def test_question_shapes_are_general():
    assert detect_question_shape("Is the agreement governed by California law?") == "polar"
    assert detect_question_shape("List all suppliers that delivered parts.") == "enumeration"
    assert detect_question_shape("Classify the statement as Entailment, Contradiction, or NotMentioned.") == "classification"
    assert detect_question_shape("What percentage of revenue came from services in 2022?") == "quantitative"
    assert detect_question_shape("Who sent the message about the invoice?") == "attribution"
    assert detect_question_shape("Summarize the meeting notes.") == "summarization"
    assert detect_question_shape("Tell me about the onboarding process.") == "open"


def test_constrained_labels_parsed_from_question():
    labels = extract_constrained_labels("Classify the sentence as Entailment, Contradiction, or NotMentioned.")
    assert labels == ["Entailment", "Contradiction", "NotMentioned"]


def test_common_policy_requires_relation_direction_and_exact_attributes():
    policy = build_answer_policy("Who swore fealty to whom?")
    assert "direction of the relation" in policy
    assert "near-miss attribute" in policy


def test_common_policy_orders_answer_reasoning_and_conclusion():
    policy = build_answer_policy("Who did King Charles III swear fealty to?")
    assert "Answer format:" in policy
    assert "one direct sentence" in policy
    assert "brief supporting reasoning" in policy
    assert "one-sentence conclusion" in policy
    assert "Based on the provided evidence" in policy


def test_answer_policy_composition_by_shape():
    polar = build_answer_policy("Is the policy optional for all staff?")
    assert "yes/no question" in polar.lower()
    assert "does not establish" in polar.lower()

    enum = build_answer_policy("List all approved vendors.")
    assert "every matching item" in enum.lower()

    quant = build_answer_policy("What is the total amount across all invoices in 2024?")
    assert "operands" in quant.lower()
    assert "derived unit" in quant.lower()

    attribution = build_answer_policy("Who sent the email and what address was used?")
    assert "exact identifiers" in attribution.lower()

    classification = build_answer_policy("Classify the statement as Supported, Refuted, or Unknown.")
    assert "Allowed labels from the question: Supported; Refuted; Unknown." in classification


def test_domain_prompts_are_not_hardcoded_to_benchmark_labels():
    legal = build_system_prompt(get_domain_preset("legal_compliance"))
    assert "Entailment =" not in legal
    assert "Contradiction =" not in legal
    assert "classification labels or definitions" in legal.lower()
    general = build_system_prompt(get_domain_preset("general_business"))
    assert "study's conclusion" not in general.lower()
    shaped = build_system_prompt(get_domain_preset("general_business"), question="Is the clause valid?")
    assert "yes/no question" in shaped.lower()


def test_prompts_do_not_hardcode_dataset_or_benchmark_details():
    prompts = [
        build_answer_policy("Classify the item using the supplied labels."),
        build_answer_policy("What is the total across all periods?"),
        build_system_prompt(get_domain_preset("legal_compliance")),
        build_system_prompt(get_domain_preset("healthcare")),
        build_system_prompt(get_domain_preset("general_business")),
    ]
    captured: dict[str, str] = {}

    class CaptureLLM:
        enabled = True

        async def chat_completion(self, messages, **kwargs):
            captured["system"] = messages[0]["content"]
            return SimpleNamespace(content='{"verdict":"supported","reason":"ok"}')

    chunk = SimpleNamespace(chunk_id="c1", file_path="C:/docs/a.txt", page_number=1, text="Evidence text.")
    asyncio.run(verify_with_llm("Question?", "Answer.", [chunk], CaptureLLM()))
    prompts.append(captured["system"])
    combined = "\n".join(prompts).lower()
    for term in (
        "notmentioned",
        ", cpi",
        "termination-for-cause",
        "2013 and 2012",
        "might have limited value",
        "retrospective series",
        "oak_slab",
        "est_const_cost",
        "work_type",
        "job_type",
        "companion books",
        "stage name",
        "dlr for german aerospace",
    ):
        assert term not in combined, term


def test_summarization_topics_and_policy_cover_requested_topics():
    from backend.rag.answer_policy import extract_requested_topics, is_summarization_question

    q = "Summarize the whole meeting. (meeting topics: Efficacy of the law, Divergence between the law in England and Wales)"
    assert is_summarization_question(q) is True
    assert extract_requested_topics(q) == ["Efficacy of the law", "Divergence between the law in England and Wales"]
    policy = build_answer_policy(q)
    assert "Cover each requested topic" in policy
    assert "Efficacy of the law" in policy
    assert "extract the key points" in policy.lower()
