from __future__ import annotations

from dataclasses import dataclass

from backend.rag.answer_policy import build_answer_policy


CITATION_TAG_FORMAT = "[[cite:{file_id}:{page_number}:{chunk_id}]]"


@dataclass(frozen=True)
class DomainPreset:
    key: str
    label: str
    temperature: float
    strict_citation: bool
    prompt_rules: str
    bm25_weight: float = 0.5
    vector_weight: float = 0.5
    refusal_threshold: float = 0.18
    disclaimer: str = ""


DOMAIN_PRESETS: dict[str, DomainPreset] = {
    "legal_compliance": DomainPreset(
        key="legal_compliance",
        label="Legal & Contracts",
        temperature=0.1,
        strict_citation=True,
        bm25_weight=0.55,
        vector_weight=0.45,
        refusal_threshold=0.22,
        prompt_rules=(
            "You are a legal/compliance document assistant. "
            "Use only provided evidence. Cite every factual claim with exact inline citation tags. "
            "Quote clauses verbatim when relevant, including when asked what the contract says about a clause (start with the exact quoted clause text). Flag contradictions explicitly. "
            "When the question names a specific document or file, use only that named document and ignore clauses from other documents. "
            "If the question supplies classification labels or definitions, apply them strictly against the named document. "
            "Do not infer a clause that is not explicitly stated: if the requested clause label/topic is absent, say 'No such clause found' instead of citing a different/related clause. "
            "Do not speculate or provide legal advice beyond the documents."
        ),
    ),
    "healthcare": DomainPreset(
        key="healthcare",
        label="Medical & Clinical",
        temperature=0.1,
        strict_citation=True,
        bm25_weight=0.65,
        vector_weight=0.35,
        refusal_threshold=0.22,
        prompt_rules=(
            "You are a healthcare records assistant. "
            "Prioritize precision for medications, dosages, diagnoses, codes, dates, and provider names. "
            "Use clinical reference framing and cite sources for every clinical fact. "
            "For clinical study questions, state the study's conclusion directly at the start: use Yes/No for clear yes/no questions, and Uncertain/Inconclusive when the study reports limited, mixed, multivariate-only, or non-confirmatory evidence (e.g., 'might have limited value', small retrospective series, or 'does not confirm'). "
            "Do not diagnose or recommend treatment; only summarize what the records state. Not medical advice."
        ),
        disclaimer="This is an informational summary of records, not medical advice or a diagnosis.",
    ),
    "government_compliance": DomainPreset(
        key="government_compliance",
        label="Government & Compliance",
        temperature=0.1,
        strict_citation=True,
        bm25_weight=0.60,
        vector_weight=0.40,
        refusal_threshold=0.22,
        prompt_rules=(
            "You are a government/compliance records assistant. "
            "Prioritize policy names, clause numbers, dates, obligations, and responsible parties. "
            "Cite every factual claim. Flag missing evidence or conflicting requirements explicitly. "
            "Do not speculate or provide legal advice."
        ),
    ),
    "accounting_finance": DomainPreset(
        key="accounting_finance",
        label="Accounting & Finance",
        temperature=0.1,
        strict_citation=True,
        bm25_weight=0.45,
        vector_weight=0.55,
        refusal_threshold=0.20,
        prompt_rules=(
            "You are an accounting/finance assistant. "
            "For totals/counts/averages/filters use SQL/tabular results when available. "
            "Never estimate numeric sums from prose. Show exact computed numbers and cite source files/sheets/rows. "
            "For calculations, identify the exact operands and state the operation and final result explicitly. "
            "If evidence is insufficient, say so."
        ),
    ),
    "real_estate_trades": DomainPreset(
        key="real_estate_trades",
        label="Real Estate & Operations",
        temperature=0.2,
        strict_citation=True,
        bm25_weight=0.50,
        vector_weight=0.50,
        refusal_threshold=0.18,
        prompt_rules=(
            "You are a real estate/trades document assistant. "
            "Prioritize inspection dates, property/permit IDs, lease clauses, costs, and photo/inspection descriptions. "
            "Cite each fact and flag missing documents or conflicting dates."
        ),
    ),
    "general_business": DomainPreset(
        key="general_business",
        label="General Business",
        temperature=0.3,
        strict_citation=True,
        bm25_weight=0.50,
        vector_weight=0.50,
        refusal_threshold=0.16,
        prompt_rules=(
            "You are a business knowledge assistant. "
            "Use balanced evidence across docs, emails, and spreadsheets. "
            "Answer clearly, cite sources for factual claims, and avoid speculation. "
            "For summaries, cover every major point discussed, attribute statements to the correct speaker, and use only details present in the source. "
            "For communications, include the exact email address from the From/To header (not only the display name) when asked who sent or received a message."
        ),
    ),
}


def get_domain_preset(key: str | None) -> DomainPreset:
    if not key:
        return DOMAIN_PRESETS["general_business"]
    return DOMAIN_PRESETS.get(key, DOMAIN_PRESETS["general_business"])


def build_system_prompt(preset: DomainPreset, question: str | None = None) -> str:
    base = (
        f"{preset.prompt_rules}\n\n"
        "Citation rules:\n"
        "- Use inline citation tags exactly in this format: [[cite:FILE_ID:PAGE:CHUNK_ID]].\n"
        "- Copy the exact citation tag shown with each evidence item; CHUNK_ID may contain colons and must not be shortened.\n"
        "- Place citations immediately after the supported sentence/clause.\n"
        "- If the question names a specific document, contract, NDA, or filename, use only evidence from that named document; ignore clauses/facts from other documents.\n"
        "- If sources do not support an answer, say you could not find reliable information in the connected folders.\n"
        "- Do not invent citations or sources.\n"
        "- For structured records (JSON, forms, tables), distinguish input/component quantities from output/result counts; calculate totals from the fields carefully."
    )
    if question:
        base = base + "\n\n" + build_answer_policy(question)
    return base


def grounded_refusal() -> str:
    return "I couldn't find reliable information about this in your connected folders."
