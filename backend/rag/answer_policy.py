from __future__ import annotations

import re
from typing import Literal

QuestionShape = Literal[
    "classification",
    "polar",
    "enumeration",
    "quantitative",
    "attribution",
    "summarization",
    "open",
]

_LABEL_TOKEN = r"[\"']?[A-Za-z][\w-]*[\"']?"
_LABEL_SEPARATOR = r"(?:\s*,\s*(?:(?:or|and)\b\s*)?|\s*/\s*|\s+\b(?:or|and)\b\s*)"
_LABEL_SEQUENCE = _LABEL_TOKEN + r"(?:" + _LABEL_SEPARATOR + _LABEL_TOKEN + r")+"
_LABEL_LIST_RE = re.compile(
    r"\b(?:as|into|among|one of|choose|select|between)\s+(?:either\s+)?(" + _LABEL_SEQUENCE + r")",
    re.IGNORECASE,
)
_CLASSIFY_RE = re.compile(
    r"\b(classify|classification|label|categorize|category|categories|entailment|contradiction|not mentioned|true or false|yes or no)\b",
    re.IGNORECASE,
)
_POLAR_START_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|will|would|should|has|have|had|am|may|might)\b",
    re.IGNORECASE,
)
_POLAR_RE = re.compile(r"\b(yes or no|true or false|whether)\b", re.IGNORECASE)
_ENUM_RE = re.compile(
    r"\b(list|enumerate|all of the|all the|each of the|every supported|name all|"
    r"what are the [\w-]+s|which [\w-]+ (?:are|were|items|values|entries|terms|clauses|documents|people|dates|amounts|numbers)|"
    r"including all|complete list)\b",
    re.IGNORECASE,
)
_QUANT_RE = re.compile(
    r"\b(total|sum|average|avg|mean|count|how many|percent\w*|ratio|proportion|fraction|"
    r"difference|increase|decrease|growth|rate of|change in|greater|larger|higher|lower|smaller|"
    r"fewer|more than|less than|times|calculate|compute|divided by|multiplied by|minus|plus|"
    r"combined|aggregate)\b",
    re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(
    r"\b(who|whom|whose|sender|recipient|author|email address|from header|to header|"
    r"document id|file name|filename|address|effective date|dated|speaker|quoted clause|clause text|"
    r"what does the (?:\w+\s+)?(?:document|record|report|filing|contract|agreement|policy|notice|letter|memo|clause)\s+(?:say|state|provide)|"
    r"quote|verbatim)\b",
    re.IGNORECASE,
)
_SUMMARY_RE = re.compile(
    r"\b(summarize|summary|overview|walk me through|what was covered|briefly describe|recap)\b",
    re.IGNORECASE,
)


_DEFINITIONAL_RE = re.compile(
    r"\b(?:how\s+(?:is|are|was|were|does|do|can|could|should|would)\s+.{0,100}?"
    r"\b(?:calculated|computed|defined|determined|measured|derived|priced)\b|"
    r"what\s+(?:is|are|was|were)\s+the\s+(?:definition|meaning|objective|purpose|goal)\s+of\b|"
    r"what\s+does\s+.{0,80}?\s+mean\b)",
    re.IGNORECASE,
)


def is_definitional_question(question: str) -> bool:
    return bool(_DEFINITIONAL_RE.search(str(question or "")))


_TOPIC_HINT_RE = re.compile(r"\(?\s*(?:meeting\s+)?topics?\s*:\s*([^)]+)\)?", re.IGNORECASE)


def extract_requested_topics(question: str) -> list[str]:
    match = _TOPIC_HINT_RE.search(str(question or ""))
    if not match:
        return []
    raw = match.group(1)
    parts = [part.strip(" .;") for part in re.split(r"\s*[;,]\s*", raw) if part.strip(" .;")]
    return parts[:6]


def is_summarization_question(question: str) -> bool:
    return bool(_SUMMARY_RE.search(str(question or "")))


def detect_question_shape(question: str) -> QuestionShape:
    q = str(question or "").strip()
    if not q:
        return "open"
    ql = q.lower()
    has_explicit_labels = bool(_LABEL_LIST_RE.search(q)) and bool(
        _CLASSIFY_RE.search(q) or re.search(r"\b(which|what|choose|select|pick)\b", ql)
    )
    if re.search(r"\b(classify|classification|categorize)\b", ql) or has_explicit_labels or re.search(r"\bentailment\b|\bnot mentioned\b", ql):
        return "classification"
    if _POLAR_START_RE.search(q) or _POLAR_RE.search(q):
        return "polar"
    if _ENUM_RE.search(q):
        return "enumeration"
    if _QUANT_RE.search(q):
        return "quantitative"
    if _ATTRIBUTION_RE.search(q):
        return "attribution"
    if _SUMMARY_RE.search(q):
        return "summarization"
    return "open"


def extract_constrained_labels(question: str) -> list[str]:
    q = str(question or "")
    labels: list[str] = []
    for m in re.finditer(
        r"\b(?:as|into|among|one of|choose|select|between)\s+(?:either\s+)?(" + _LABEL_SEQUENCE + r")",
        q,
        flags=re.IGNORECASE,
    ):
        chunk = m.group(1)
        for part in re.split(r"\s*(?:,|/|\b(?:or|and)\b)\s*", chunk, flags=re.IGNORECASE):
            label = part.strip().strip("\"'`").strip()
            if 1 <= len(label) <= 60 and label.lower() not in {"the", "and", "or"}:
                if label not in labels:
                    labels.append(label)
    return labels[:12]


_COMMON_POLICY = (
    "Answer rules for this question:\n"
    "- Answer format: start with one direct sentence that answers the exact question, then give brief supporting reasoning with inline citations, and end with a one-sentence conclusion only if it adds clarity. Never begin with filler such as 'Based on the provided evidence' and do not restate the question; do not repeat the reasoning in the conclusion.\n"
    "- Use only facts explicitly stated in the evidence. Do not substitute a different entity, date, period, position, direction, attribute, or related fact; if the requested detail is not explicitly stated, say so instead of answering a nearby fact.\n"
    "- Answer the exact question asked. If the question names a specific person, document, period, or relation, use the passage that addresses that exact thing, not a different statement by the same speaker or a nearby fact.\n"
    "- For relationship questions, keep the direction of the relation exactly as stated: do not swap subject and object or infer the inverse relation; if only the reversed relation is stated, say the requested relation is not stated.\n"
    "- Do not substitute a near-miss attribute or similar-sounding term for the exact one requested; if the evidence states a related but different attribute, say the requested detail is not explicitly stated.\n"
    "- Do not use outside knowledge or invent details, numbers, citations, or sources."
)

_SHAPE_POLICIES: dict[QuestionShape, str] = {
    "classification": (
        "- This is a classification question. Any category labels or definitions supplied in the question are the allowed set. "
        "Begin your answer with the exact chosen label from that set, then quote or cite the evidence that supports it; if none of the supplied labels fits, choose the label that denotes absence or uncertainty when one is provided, or say none of them is supported. "
        "Base the choice only on an explicit statement that matches the label; do not infer a broader category, prohibition, or obligation from general language."
    ),
    "polar": (
        "- This is a yes/no question. Begin your answer with a direct 'Yes' or 'No' (followed by a brief explanation and citation). "
        "Answer Yes only if the evidence explicitly asserts it and No only if the evidence explicitly denies it. "
        "If the evidence is mixed, inconclusive, hedged, or silent on the point (for example 'might', 'may', 'limited evidence', 'does not confirm'), say the evidence does not establish a yes or no answer: begin with 'Uncertain' or 'Inconclusive' instead of forcing a Yes or No."
    ),
    "enumeration": (
        "- This is an enumeration question. Include every matching item named in the evidence (including items with caveats; note the caveat briefly) and do not add unsupported items. "
        "Prefer the single most relevant source that directly discusses the asked topic; do not merge items from unrelated documents. "
        "Check the retrieved evidence for additional matching items before finalizing the list."
    ),
    "quantitative": (
        "- This is a quantitative question. Use exact values from the evidence or tabular results; never estimate. "
        "State the operands and the operation, compute carefully, and report the final result explicitly. "
        "For a total/sum over multiple periods or line items, add the values and state the combined total explicitly instead of only listing each individual value. "
        "If the evidence explicitly states the requested total/figure or a rounded equivalent, include that stated figure as well. "
        "When computing a rate or per-unit average from values that share a scale, report the result in its proper derived unit rather than repeating the input scale word."
    ),
    "attribution": (
        "- This is an attribution/identifier question. Copy exact identifiers, addresses, filenames, dates, speaker names, or quoted clauses from the evidence/metadata rather than paraphrasing them. "
        "For questions the contract/document says about a clause, quote the exact clause text verbatim before explaining. "
        "For email sender/recipient questions, include the full email address from the From/To header, not only the display name. "
        "If the evidence names both an individual and a company or role for who performed an action, include the individual's name and any title or credential shown in the evidence."
    ),
    "summarization": (
        "- This is a summarization question. First extract the key points from the evidence for the exact topic(s) requested, then write a compact summary covering every major point, decision, position, and outcome using only the source content. Focus on the asked topic(s) and speakers, attribute statements to the correct speaker/source, and do not add details absent from the source or drift into unrelated discussion."
    ),
    "open": (
        "- When the question asks whether a document contains a clause, term, or provision, state clearly when it is absent (for example, 'No such clause found') or answer Yes when present and quote the clause. Only answer Yes if the document itself actually contains the requested topic; do not substitute a related clause, notice type, or provision for the one requested. "
        "- For questions asking what a named person said or thought about a specific topic, use only a passage where that person addresses that exact topic; do not substitute a different statement by the same speaker or a nearby topic. If no such statement is present, say so."
    ),
}


def build_answer_policy(question: str) -> str:
    shape = detect_question_shape(question)
    parts = [_COMMON_POLICY]
    shape_rule = _SHAPE_POLICIES.get(shape, "")
    if shape_rule:
        parts.append(shape_rule)
    if shape == "classification":
        labels = extract_constrained_labels(question)
        if labels:
            parts.append("- Allowed labels from the question: " + "; ".join(labels) + ".")
    if shape == "summarization":
        topics = extract_requested_topics(question)
        if topics:
            parts.append("- Cover each requested topic: " + "; ".join(topics) + ".")
    return "\n".join(parts)
