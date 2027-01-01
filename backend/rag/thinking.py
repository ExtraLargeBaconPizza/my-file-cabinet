from __future__ import annotations

import re

THINKING_LEVELS = ("off", "brief", "full")

_COMPARE_CUE_RE = re.compile(
    r"\b(?:compare|comparison|contrast|difference|differences|versus|vs\.?|reconcile|contradict\w*|"
    r"discrepanc\w*|except|excluding|without|other than|instead of|rather than|neither|nor|not)\b",
    re.IGNORECASE,
)
_QUANT_CUE_RE = re.compile(
    r"\b(?:total|sum|average|avg|mean|percent\w*|ratio|proportion|rate|count|how many|how much|"
    r"change|increase|decrease|growth|greater|larger|higher|lower|smaller|fewer)\b",
    re.IGNORECASE,
)
_MULTIPART_CUE_RE = re.compile(r";|(?:\band\b[^?]{12,}\band\b)", re.IGNORECASE)
_MULTI_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'\u2019-]+(?:\s+[A-Z][a-zA-Z0-9'\u2019-]+)+\b")

_SHAPE_BASE = {
    "classification": "brief",
    "polar": "brief",
    "attribution": "brief",
    "quantitative": "brief",
    "open": "brief",
    "enumeration": "full",
    "summarization": "full",
}


def thinking_level_for_question(
    question: str,
    intent: str,
    *,
    shape: str | None = None,
    reason: str = "",
) -> str:
    """Pick a thinking level from the question's intent, shape and difficulty cues."""
    if intent in {"META", "TABULAR_ANALYTICS", "DIRECT_LOOKUP"}:
        return "off"
    if reason == "heuristic: non-question request (grounded lookup)":
        return "off"
    if intent == "MULTIHOP_REASONING":
        return "full"
    if shape is None:
        from backend.rag.answer_policy import detect_question_shape

        shape = detect_question_shape(question)
    base = _SHAPE_BASE.get(shape, "brief")
    if base == "full":
        return "full"
    text = str(question or "")
    cues = 0
    if len(re.findall(r"[A-Za-z0-9]+", text)) > 14:
        cues += 1
    if _COMPARE_CUE_RE.search(text):
        cues += 1
    if _QUANT_CUE_RE.search(text) and re.search(r"\d", text):
        cues += 1
    if _MULTIPART_CUE_RE.search(text):
        cues += 1
    if len(_MULTI_ENTITY_RE.findall(text)) >= 2:
        cues += 1
    return "full" if cues >= 2 else "brief"


def bump_thinking_level(
    level: str,
    *,
    best_rerank_score: float | None = None,
    threshold: float | None = None,
    distinct_files: int | None = None,
) -> str:
    """Raise the level after retrieval shows weak or scattered evidence."""
    level = level if level in THINKING_LEVELS else "off"
    if level in {"off", "full"}:
        return level
    if best_rerank_score is not None and threshold is not None and threshold > 0:
        if best_rerank_score < threshold * 3:
            return "full"
    if distinct_files is not None and distinct_files >= 5:
        return "full"
    return level


def level_enables_thinking(level: str) -> bool:
    return level in {"brief", "full"}


def max_tokens_for_level(level: str, *, standard: int = 1024) -> int:
    if level == "full":
        return max(standard, 2400)
    if level == "brief":
        return max(standard, 1600)
    return standard
