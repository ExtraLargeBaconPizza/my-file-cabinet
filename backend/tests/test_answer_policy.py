from __future__ import annotations

from backend.rag.answer_policy import build_answer_policy, detect_question_shape, extract_constrained_labels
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
