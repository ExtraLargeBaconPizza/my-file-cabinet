from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from backend.rag.answer_policy import detect_question_shape


@dataclass
class EvidenceGateResult:
    sufficient: bool
    decision: str
    stage: str
    reasons: list[str] = field(default_factory=list)
    missing: str = ""

    def telemetry(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "stage": self.stage,
            "sufficient": bool(self.sufficient),
            "reasons": self.reasons[:8],
            "missing": self.missing[:200],
        }


_IDENTIFIER_RE = re.compile(
    r"\b(?:"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|(?=[A-Za-z0-9_-]{5,}\b)(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+"
    r"|\d{5,}"
    r")\b"
)
_DATE_OR_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}(?:st|nd|rd|th)\s+century\b", re.IGNORECASE)
_QUALIFIER_RE = re.compile(
    r"\b(modern|contemporary|medieval|ancient|current|currently|recent|recently|future|past|present|historic|historical)\b",
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(r'"([^"]{2,160})"|\'([^\']{2,160})\'')
_DOC_NAME_RE = re.compile(r"\.(?:pdf|docx?|xlsx?|pptx?|txt|csv|tsv|jsonl?|geojson|eml|md)\b|_", re.IGNORECASE)
_CLASSIFICATION_SKIP = {"classification"}
_STOP = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "for", "to", "from", "by", "as",
    "is", "are", "was", "were", "be", "been", "being", "what", "which", "who", "whom",
    "whose", "where", "when", "why", "how", "does", "do", "did", "has", "have", "had",
    "will", "would", "should", "can", "could", "about", "there", "their", "them", "they",
    "this", "that", "these", "those", "with", "for", "please", "tell", "give", "provide",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _strip_quoted_spans(text: str) -> str:
    return _QUOTED_RE.sub(" ", str(text or ""))


def _is_containment_question(question: str) -> bool:
    q = str(question or "")
    return bool(re.search(
        r"\b(?:contain|contains|include|includes|mention|mentions|have|has)\b.{0,90}\b(?:clause|term|provision|section|reference|subject)\b",
        q,
        re.IGNORECASE,
    ))


def _extract_identifiers(question: str) -> list[str]:
    out: list[str] = []
    for match in _IDENTIFIER_RE.finditer(_strip_quoted_spans(str(question or ""))):
        value = match.group(0).strip()
        low = value.lower()
        if low in {"yyyy-mm-dd", "yyyy", "mm-dd"}:
            continue
        if value not in out:
            out.append(value)
    return out[:8]


def _extract_quoted_terms(question: str) -> list[str]:
    out: list[str] = []
    for match in _QUOTED_RE.finditer(str(question or "")):
        phrase = (match.group(1) or match.group(2) or "").strip()
        if len(phrase) < 3:
            continue
        if _DOC_NAME_RE.search(phrase):
            continue
        if len(phrase.split()) > 12:
            continue
        if phrase not in out:
            out.append(phrase)
    return out[:4]


def _question_content_tokens(question: str) -> set[str]:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", str(question or "").lower())
        if len(tok) >= 3 and tok not in _STOP
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def deterministic_gate(
    question: str,
    chunks: list[Any],
    *,
    best_rerank_score: float | None = None,
    threshold: float | None = None,
) -> EvidenceGateResult:
    if not chunks:
        return EvidenceGateResult(False, "refuse", "deterministic", ["no_evidence"])
    shape = detect_question_shape(question)
    if shape in _CLASSIFICATION_SKIP:
        return EvidenceGateResult(True, "pass", "skipped", ["classification_no_gate"])
    evidence_norm = _norm("\n".join(str(getattr(c, "text", "") or "") for c in chunks))
    evidence_compact = re.sub(r"\s+", "", evidence_norm)
    reasons: list[str] = []
    missing_parts: list[str] = []

    for ident in _extract_identifiers(question):
        needle = ident.lower()
        if needle not in evidence_norm and re.sub(r"\s+", "", needle) not in evidence_compact:
            reasons.append(f"missing_identifier:{ident}")
            missing_parts.append(ident)
    if reasons:
        return EvidenceGateResult(False, "refuse", "deterministic", reasons, "; ".join(missing_parts))

    quoted_terms = _extract_quoted_terms(question) if _is_containment_question(question) else []
    for phrase in quoted_terms:
        if phrase.lower() not in evidence_norm:
            reasons.append(f"missing_quoted_term:{phrase}")
            missing_parts.append(phrase)
    if reasons:
        return EvidenceGateResult(False, "refuse", "deterministic", reasons, "; ".join(missing_parts))

    q_tokens = _question_content_tokens(question)
    ev_tokens = {tok for tok in re.findall(r"[a-z0-9]+", evidence_norm) if len(tok) >= 3}
    overlap = len(q_tokens & ev_tokens) / max(1, len(q_tokens)) if q_tokens else 1.0
    uncertain_reasons: list[str] = []
    if overlap < 0.34:
        uncertain_reasons.append("low_topic_overlap")

    qualifiers: list[str] = []
    for match in _DATE_OR_YEAR_RE.finditer(str(question or "")):
        token = match.group(0).lower()
        if token and token not in qualifiers:
            qualifiers.append(token)
    for match in _QUALIFIER_RE.finditer(str(question or "")):
        token = match.group(1).lower()
        if token and token not in qualifiers:
            qualifiers.append(token)
    for qualifier in qualifiers:
        if qualifier not in evidence_norm:
            uncertain_reasons.append(f"missing_qualifier:{qualifier}")

    if shape == "polar":
        uncertain_reasons.append("polar_requires_evidence_check")
    if shape in {"attribution", "enumeration"}:
        uncertain_reasons.append("attribution_or_list_check")
    if shape == "open" and re.search(r"\b(of|from|to|by|for|about)\b", str(question or ""), re.IGNORECASE):
        uncertain_reasons.append("relation_check")

    return EvidenceGateResult(
        True,
        "pass",
        "deterministic",
        reasons=uncertain_reasons,
        missing="",
    )


async def llm_sufficiency_check(
    question: str,
    chunks: list[Any],
    llm: Any,
    *,
    timeout: float = 20.0,
    max_evidence_chars: int = 3200,
) -> tuple[bool | None, str]:
    if llm is None or not getattr(llm, "enabled", False) or not hasattr(llm, "chat_completion"):
        return None, "llm_unavailable"
    snippets: list[str] = []
    remaining = max_evidence_chars
    for chunk in chunks[:6]:
        text = re.sub(r"\s+", " ", str(getattr(chunk, "text", "") or "")).strip()
        if not text:
            continue
        take = min(len(text), max(200, remaining // max(1, 6 - len(snippets))))
        snippets.append(f"- {text[:take]}")
        remaining -= min(len(text), take)
        if remaining <= 0:
            break
    if not snippets:
        return False, "no_evidence_text"
    system = (
        "You are a strict evidence-sufficiency checker for a local document assistant. "
        "Do NOT answer the question and do not use outside knowledge. "
        "Decide whether the EVIDENCE explicitly contains the facts needed to answer the QUESTION "
        "without guessing or substituting a nearby fact. "
        "Return sufficient=true only if the requested relationship, value, attribute, period, and entity are explicitly supported "
        "by the evidence (paraphrases and direct arithmetic derivations are allowed). "
        "Return sufficient=false when the evidence only discusses the topic generally, reverses the requested relationship, "
        "gives a different period/entity/attribute, or is hedged/inconclusive; for yes/no questions the evidence must explicitly "
        "support yes or no. Multi-part question missing any requested part => false. "
        "Return JSON only with keys: sufficient (true|false), missing (short string)."
    )
    user = (
        f"QUESTION:\n{question}\n\nEVIDENCE:\n" + "\n".join(snippets) +
        "\n\nReturn JSON only."
    )
    try:
        import asyncio

        resp = await asyncio.wait_for(
            llm.chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=80,
                enable_thinking=False,
            ),
            timeout=float(timeout or 20.0),
        )
    except Exception as exc:
        return None, f"llm_error:{type(exc).__name__}"
    obj = _extract_json_object(getattr(resp, "content", "") or "")
    if not obj or "sufficient" not in obj:
        return None, "unparsed_response"
    raw = obj.get("sufficient")
    if isinstance(raw, bool):
        sufficient = raw
    elif isinstance(raw, str):
        sufficient = raw.strip().lower() in {"true", "yes", "sufficient"}
    else:
        return None, "invalid_sufficient"
    return sufficient, str(obj.get("missing") or "")[:200]


async def evaluate_evidence_gate(
    *,
    question: str,
    chunks: list[Any],
    llm: Any = None,
    best_rerank_score: float | None = None,
    threshold: float | None = None,
    llm_timeout: float = 20.0,
    use_llm: bool | None = None,
) -> EvidenceGateResult:
    det = deterministic_gate(
        question,
        chunks,
        best_rerank_score=best_rerank_score,
        threshold=threshold,
    )
    if not det.sufficient:
        return det
    if "classification_no_gate" in det.reasons:
        return det
    if use_llm is None:
        use_llm = os.environ.get("BRIEFCASE_EVIDENCE_GATE_LLM", "0").strip().lower() in {"1", "true", "yes", "on"}
    if not use_llm:
        return det
    if not det.reasons:
        return det
    llm_callable = getattr(llm, "enabled", False) and callable(getattr(llm, "chat_completion", None))
    if not llm_callable:
        return det
    sufficient, missing = await llm_sufficiency_check(
        question,
        chunks,
        llm,
        timeout=llm_timeout,
        max_evidence_chars=3200,
    )
    if sufficient is False:
        reasons = list(det.reasons)
        reasons.append("llm_insufficient")
        if missing:
            reasons.append(f"llm_missing:{missing}")
        return EvidenceGateResult(False, "refuse", "llm", reasons, missing)
    reasons = list(det.reasons)
    if sufficient is True:
        reasons.append("llm_sufficient")
        return EvidenceGateResult(True, "pass", "llm", reasons, "")
    reasons.append(f"llm_{missing or 'unavailable'}")
    return EvidenceGateResult(True, "pass", "llm_fallback", reasons, "")
