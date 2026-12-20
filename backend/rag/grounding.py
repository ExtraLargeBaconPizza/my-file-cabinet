from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from backend.rag.answer_policy import detect_question_shape, extract_constrained_labels
from backend.rag.prompts import grounded_refusal

CITE_TAG_RE = re.compile(r"\[\[cite:([^:\]\s]+):([^:\]\s]+):([^\]]+)\]\]")

UNCERTAINTY_CAVEAT = "Note: Some details could not be fully verified against the connected sources."

_STRONG_REFUSAL_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bi don'?t know\b",
        r"\bcannot answer\b",
        r"\bcan'?t answer\b",
        r"\bnot provided\b",
        r"\bnot available\b",
        r"\bnot enough information\b",
        r"\binsufficient (?:information|evidence|data)\b",
        r"\bno reliable information\b",
        r"\bcould not find\b",
        r"\bcouldn'?t find\b",
        r"\bunable to (?:answer|determine|find)\b",
        r"\bno information\b",
        r"\bno evidence\b",
        r"\bcould not be found\b",
        r"\bnot found in the (?:provided )?evidence\b",
    )
]

_WEAK_REFUSAL_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bnot mentioned\b",
        r"\bno such clause\b",
        r"\bdoes not (?:(?:directly|explicitly|specifically|expressly)\s+)*(?:contain|mention|state|specify|address|provide|include)\b",
        r"\bnot (?:(?:directly|explicitly|specifically|expressly)\s+)*(?:addressed|discussed|stated|specified|mentioned)\b",
        r"\bevidence (?:does not|doesn'?t) (?:establish|support|mention|state|provide)\b",
        r"\bdoes not provide information\b",
    )
]

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on",
    "for", "from", "by", "with", "and", "or", "but", "if", "then", "than", "that", "this", "these",
    "those", "it", "its", "as", "at", "into", "about", "over", "under", "between", "across", "per",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "did", "does", "do",
    "was", "were", "has", "have", "had", "will", "would", "should", "can", "could", "may", "might",
    "not", "no", "yes", "also", "there", "their", "they", "them", "he", "she", "his", "her", "we",
    "our", "you", "your", "i", "me", "my", "based", "according", "evidence", "documents",
    "document", "provided", "states", "state", "stated", "says", "said", "source", "sources",
}

_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}

_MONEY_RE = re.compile(
    r"\$\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s*(?P<scale>thousand|million|billion|trillion)\b)?",
    re.IGNORECASE,
)
_SCALED_RE = re.compile(
    r"(?<![\w.])(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<scale>thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(
    r"(?<![\w.])(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|percent)\b",
    re.IGNORECASE,
)
_PLAIN_NUM_RE = re.compile(
    r"(?<![\w.-])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])"
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_MONTH_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})\b",
    re.IGNORECASE,
)
_DAY_MONTH_DATE_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*,?\s*(\d{4})\b",
    re.IGNORECASE,
)
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ID_RE = re.compile(
    r"\b(?i:Case|Policy|Invoice|Permit|Claim|Acct|Account|ID|PO|Ref)[\s#:.-]*[A-Z0-9-]{3,}\b"
)
_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3})\b")
_ENTITY_LEAD_WORDS = {
    "the", "this", "that", "these", "those", "if", "in", "for", "according", "yes", "no",
    "note", "answer", "however", "therefore", "based", "here", "there", "it", "we", "you",
}
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+")

_SUPPORT_THRESHOLD = 0.22


@dataclass
class VerificationResult:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    supporting_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "unsupported": list(self.unsupported),
            "supporting_chunk_ids": list(self.supporting_chunk_ids),
        }


@dataclass
class LLMVerificationResult:
    verdict: str
    corrected_answer: str = ""
    reason: str = ""


@dataclass
class VerificationOutcome:
    original_answer: str
    final_answer: str
    revised: bool
    mode: str
    stage: str
    deterministic: VerificationResult | None = None
    llm_verdict: str = ""
    llm_reason: str = ""
    reasons: list[str] = field(default_factory=list)
    escalated: bool = False

    def telemetry(self) -> dict[str, Any]:
        det = self.deterministic
        return {
            "mode": self.mode,
            "stage": self.stage,
            "verdict": det.verdict if det else "",
            "escalated": self.escalated,
            "revised": self.revised,
            "reasons": list(self.reasons),
            "llm_verdict": self.llm_verdict,
            "llm_reason": self.llm_reason,
            "supporting_chunk_ids": list(det.supporting_chunk_ids) if det else [],
        }


def _get(obj: Any, key: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _chunk_id(chunk: Any) -> str:
    return str(_get(chunk, "chunk_id", "") or "")


def _chunk_text(chunk: Any) -> str:
    text = _get(chunk, "text", "")
    if not text and isinstance(chunk, dict):
        text = chunk.get("chunk_text") or chunk.get("snippet") or ""
    return str(text or "")


def strip_citation_tags(text: str) -> str:
    return CITE_TAG_RE.sub(" ", str(text or ""))


def _canonical_answer_text(text: str) -> str:
    clean = strip_citation_tags(text or "")
    clean = clean.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    clean = re.sub(r"[*_`#>]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip().lower()
    return clean


def extract_citation_chunk_ids(text: str) -> list[str]:
    out: list[str] = []
    for m in CITE_TAG_RE.finditer(str(text or "")):
        cid = m.group(3).strip()
        if cid and cid not in out:
            out.append(cid)
    return out


def is_refusal_answer(text: str, question: str = "") -> bool:
    clean = strip_citation_tags(text).strip()
    if not clean:
        return False
    lowered = clean.lower()
    refusal_phrase = grounded_refusal().lower()
    sentences = _split_sentences(clean)
    if not sentences:
        return False
    leading_sentence = sentences[0].strip().lower()
    for sentence in sentences[:3]:
        candidate = sentence.strip().lower()
        if not candidate:
            continue
        if re.fullmatch(
            r"(?:based on|according to|from)\s+(?:the\s+)?(?:provided\s+|available\s+|connected\s+)?"
            r"(?:evidence|documents?|sources?)[.:]?",
            candidate,
        ):
            continue
        leading_sentence = candidate
        break
    if refusal_phrase in lowered:
        if refusal_phrase in leading_sentence or len(lowered) <= len(refusal_phrase) + 60:
            return True
    if any(pattern.search(leading_sentence) for pattern in _STRONG_REFUSAL_PATTERNS):
        return True
    shape = detect_question_shape(question) if question else "open"
    substantive_direct_answer = bool(re.match(r"^(?:yes|no)\s*[,:;!\u2014\u2013-]\s+\S", leading_sentence))
    if shape == "polar" and re.match(r"^(?:yes|no)\b", leading_sentence):
        substantive_direct_answer = True
    if shape == "classification" and question:
        labels = extract_constrained_labels(question)
        if any(leading_sentence.startswith(label.lower()) for label in labels):
            substantive_direct_answer = True
    if substantive_direct_answer:
        return False
    if any(pattern.search(leading_sentence) for pattern in _WEAK_REFUSAL_PATTERNS):
        return True
    return False


def _clean_claim_text(text: str) -> str:
    clean = strip_citation_tags(text)
    clean = _LIST_PREFIX_RE.sub("", clean)
    return clean.strip()


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in re.findall(r"[a-z0-9]+", str(text or "").lower()):
        if len(raw) < 3 or raw in _STOPWORDS or raw.isdigit():
            continue
        tokens.add(raw)
        if len(raw) > 4 and raw.endswith("ies"):
            tokens.add(raw[:-3] + "y")
        elif len(raw) > 3 and raw.endswith("s"):
            tokens.add(raw[:-1])
    return tokens


def _all_tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(tok) >= 2}


@dataclass(frozen=True)
class NumberMention:
    base: float
    value: float
    scale: str = ""


def _extract_number_mentions(text: str) -> list[NumberMention]:
    mentions: list[NumberMention] = []
    spans: list[tuple[int, int]] = []

    def add(pattern: re.Pattern[str]) -> None:
        for m in pattern.finditer(text):
            start, end = m.span()
            if any(start < pe and end > ps for ps, pe in spans):
                continue
            raw_num = m.group("num").replace(",", "")
            try:
                base = float(raw_num)
            except Exception:
                continue
            groupdict = m.groupdict()
            raw_scale = str(groupdict.get("scale") or "").strip().lower()
            scale = raw_scale.rstrip("s") if raw_scale else ""
            factor = _SCALE.get(scale, 1.0)
            spans.append((start, end))
            mentions.append(NumberMention(base=base, value=base * factor, scale=scale))

    add(_MONEY_RE)
    add(_PERCENT_RE)
    add(_SCALED_RE)
    add(_PLAIN_NUM_RE)
    return mentions


def _extract_numbers(text: str) -> list[float]:
    return [mention.value for mention in _extract_number_mentions(text)]


_SCALE_HINT_RE = re.compile(r"\b(thousand|million|billion|trillion)s?\b", re.IGNORECASE)


def _extract_scale_hints(text: str) -> set[str]:
    hints: set[str] = set()
    for m in _SCALE_HINT_RE.finditer(text):
        scale = m.group(1).lower()
        if scale in _SCALE:
            hints.add(scale)
    return hints


def _year_span_numbers(values: list[float]) -> list[float]:
    years = sorted({
        int(round(value))
        for value in values
        if abs(value - round(value)) < 1e-9 and 1900 <= value <= 2100
    })
    spans: list[float] = []
    for i in range(len(years)):
        for j in range(i + 1, len(years)):
            span = years[j] - years[i]
            spans.extend([float(span), float(span + 1)])
    return spans


def _derived_numbers(values: list[float]) -> list[float]:
    uniq: list[float] = []
    for value in values:
        if not any(_num_close(value, existing) for existing in uniq):
            uniq.append(value)
        if len(uniq) >= 40:
            break
    derived: list[float] = []
    for i in range(len(uniq)):
        a = uniq[i]
        for j in range(i + 1, len(uniq)):
            b = uniq[j]
            derived.extend([a + b, abs(a - b), a * b, (a + b) / 2.0])
            if abs(b) > 1e-12:
                derived.extend([a / b, (a / b) * 100.0])
            if abs(a) > 1e-12:
                derived.extend([b / a, (b / a) * 100.0])
    return derived


def _num_close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-3, abs_tol=1e-6)


def _is_year_like(value: float) -> bool:
    return abs(value - round(value)) < 1e-9 and 1900 <= round(value) <= 2100


def _overlapping_values(evidence_values: list[float], operands: list[float]) -> list[float]:
    pool: list[float] = []
    for operand in operands:
        if _is_year_like(operand):
            continue
        if not any(_num_close(operand, value) for value in evidence_values):
            continue
        if not any(_num_close(operand, existing) for existing in pool):
            pool.append(float(operand))
    return pool


def _subset_sums(values: list[float], *, max_operands: int = 14) -> list[float]:
    if len(values) < 2:
        return []
    totals = [0.0]
    for value in values[:max_operands]:
        totals += [total + value for total in list(totals)]
    return totals[1:]


def _num_supported(value: float, allowed: list[float]) -> bool:
    return any(_num_close(value, candidate) for candidate in allowed)


def _apply_scale_factors(values: list[float], factors: set[float]) -> list[float]:
    scaled = list(values)
    if not factors:
        return scaled
    for value in values:
        for factor in factors:
            scaled.append(value * factor)
    return scaled


def _fmt_num(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def _extract_dates(text: str) -> list[tuple[int, int, int]]:
    found: list[tuple[int, int, int]] = []
    for m in _ISO_DATE_RE.finditer(text):
        try:
            found.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except Exception:
            pass
    for m in _SLASH_DATE_RE.finditer(text):
        try:
            year = int(m.group(3))
            if year < 100:
                year += 2000 if year < 70 else 1900
            found.append((year, int(m.group(1)), int(m.group(2))))
        except Exception:
            pass
    for m in _MONTH_DATE_RE.finditer(text):
        month = _MONTHS.get(m.group(1).lower().rstrip("."))
        if month:
            try:
                found.append((int(m.group(3)), month, int(m.group(2))))
            except Exception:
                pass
    for m in _DAY_MONTH_DATE_RE.finditer(text):
        month = _MONTHS.get(m.group(2).lower().rstrip("."))
        if month:
            try:
                found.append((int(m.group(3)), month, int(m.group(1))))
            except Exception:
                pass
    uniq: list[tuple[int, int, int]] = []
    for item in found:
        if item not in uniq:
            uniq.append(item)
    return uniq


def _extract_emails(text: str) -> list[str]:
    return [m.group(0).lower() for m in _EMAIL_RE.finditer(text)]


def _extract_ids(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", m.group(0)).strip().lower() for m in _ID_RE.finditer(text)]


def _extract_named_entities(text: str) -> list[str]:
    out: list[str] = []
    for m in _ENTITY_RE.finditer(text):
        phrase = m.group(1).strip()
        words = phrase.split()
        while words and words[0].lower() in _ENTITY_LEAD_WORDS:
            words = words[1:]
        if len(words) < 2:
            continue
        candidate = " ".join(words)
        if candidate not in out:
            out.append(candidate)
    return out


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


_PERIOD_RE = re.compile(
    r"\b(?P<year>\d{3,4})(?:'s|s)\b|\b(?P<century>\d{1,2})(?:st|nd|rd|th)\s+centur(?:y|ies)\b",
    re.IGNORECASE,
)


def _period_centuries(text: str) -> set[int]:
    out: set[int] = set()
    for m in _PERIOD_RE.finditer(str(text or "")):
        if m.group("century"):
            try:
                out.add(int(m.group("century")))
            except Exception:
                pass
        else:
            try:
                year = int(m.group("year"))
                out.add(year // 100 + 1 if year % 100 == 0 else (year - 1) // 100 + 1)
            except Exception:
                pass
    return out


def _question_fidelity_failures(question: str, answer: str, evidence_text: str, shape: str) -> list[str]:
    """Detect period substitutions using general year/century extraction.

    Richer near-miss contradictions are left to claim-level evidence checks and
    the verifier so the rule does not depend on a specific document collection.
    """
    q = strip_citation_tags(question or "")
    a = strip_citation_tags(answer or "")
    failures: list[str] = []
    q_periods = _period_centuries(q)
    a_periods = _period_centuries(a)
    if q_periods and a_periods and q_periods != a_periods:
        failures.append("period_mismatch")
    return failures


def _split_claim_segments(answer: str) -> list[str]:
    """Split an answer into sentence claims, attaching citation tags to the prior sentence."""
    segments: list[str] = []
    leading_tags_re = re.compile(r"^((?:\[\[cite:[^\]]+\]\]\s*)+)(.*)$", re.DOTALL)
    for part in _split_sentences(str(answer or "")):
        rest = part.strip()
        if not rest:
            continue
        match = leading_tags_re.match(rest)
        if match and segments:
            tags = match.group(1).strip()
            if tags:
                segments[-1] = segments[-1].rstrip() + " " + tags
            rest = match.group(2).strip()
            if not rest:
                continue
        segments.append(rest)
    return segments


def _segment_citation_failures(
    *,
    segment: str,
    segment_index: int,
    chunk_map: dict[str, Any],
    clean_question: str,
    question_bases: list[float],
    shape: str,
) -> tuple[list[str], list[str]]:
    """Return (hard_failures, escalations) for one cited claim."""
    clean_segment = strip_citation_tags(segment)
    cited_ids = extract_citation_chunk_ids(segment)
    cited_chunks = [chunk_map[cid] for cid in cited_ids if cid in chunk_map]
    if not cited_chunks:
        return [], []
    segment_evidence = "\n".join(_chunk_text(c) for c in cited_chunks)
    evidence_with_question = segment_evidence + "\n" + clean_question
    hard: list[str] = []
    soft: list[str] = []

    seg_mentions = _extract_number_mentions(segment_evidence)
    seg_numbers = [m.base for m in seg_mentions]
    seg_scales = _extract_scale_hints(segment_evidence)
    seg_allowed_all = _apply_scale_factors(seg_numbers, {_SCALE[s] for s in seg_scales if s in _SCALE})
    arithmetic = shape == "quantitative" or bool(
        re.search(
            r"\b(times|multipl\w*|divid\w*|percent\w*|ratio|average|mean|sum|total|add\w*|subtract\w*|minus|plus|difference)\b",
            clean_question + " " + clean_segment,
            re.IGNORECASE,
        )
    )
    seg_answer_bases = [m.base for m in _extract_number_mentions(clean_segment)]
    allowed_base = seg_numbers + _derived_numbers(seg_numbers) + _year_span_numbers(seg_numbers + question_bases)
    allowed_base.extend(_subset_sums(_overlapping_values(seg_numbers, seg_answer_bases)))
    if arithmetic:
        allowed_base.extend([0.0, 1.0, 2.0, 100.0])
    for mention in _extract_number_mentions(clean_segment):
        if mention.scale:
            scaled_match = _num_supported(mention.value, seg_allowed_all + question_bases)
            base_match = _num_supported(mention.base, allowed_base + question_bases)
            supported = scaled_match or (base_match and mention.scale in seg_scales)
        else:
            supported = _num_supported(mention.value, allowed_base + question_bases)
        if not supported:
            hard.append(f"claim_citation_mismatch:unsupported_number:{_fmt_num(mention.value)}")

    seg_dates = _extract_dates(evidence_with_question)
    for d in _extract_dates(clean_segment):
        if d not in seg_dates:
            hard.append(f"claim_citation_mismatch:unsupported_date:{d[0]:04d}-{d[1]:02d}-{d[2]:02d}")
    seg_lower = evidence_with_question.lower()
    for email in _extract_emails(clean_segment):
        if email not in seg_lower:
            hard.append(f"claim_citation_mismatch:unsupported_email:{email}")
    for identifier in _extract_ids(clean_segment):
        if identifier not in re.sub(r"\s+", " ", seg_lower):
            hard.append(f"claim_citation_mismatch:unsupported_id:{identifier}")
    return hard, soft


def _select_support_chunks(answer: str, chunks: list[Any]) -> tuple[list[Any], list[str]]:
    cited_ids = extract_citation_chunk_ids(answer)
    chunk_map = {_chunk_id(c): c for c in chunks if _chunk_id(c)}
    if cited_ids:
        issues: list[str] = []
        selected: list[Any] = []
        seen: set[str] = set()
        for cid in cited_ids:
            if cid in chunk_map:
                chunk = chunk_map[cid]
                if _chunk_id(chunk) not in seen:
                    seen.add(_chunk_id(chunk))
                    selected.append(chunk)
            else:
                issues.append(f"cited_chunk_not_found:{cid}"[:120])
        if issues:
            combined: list[Any] = list(selected)
            for chunk in chunks:
                cid = _chunk_id(chunk)
                if cid and cid not in seen:
                    seen.add(cid)
                    combined.append(chunk)
            return combined, issues
        return selected, []
    return list(chunks), []


def _llm_evidence_chunks(question: str, answer: str, chunks: list[Any]) -> list[Any]:
    """Select evidence for the LLM verifier.

    Cited chunks come first (the model's own sources). Additional retrieved
    chunks are ranked by overlap with the answer/question so a wrong or
    malformed citation tag does not hide the chunk that actually supports the
    answer. This avoids the previous behavior of giving the verifier only the
    first N characters of retrieval-ordered hits.
    """
    cited_ids = extract_citation_chunk_ids(answer)
    chunk_map = {_chunk_id(c): c for c in chunks if _chunk_id(c)}
    selected: list[Any] = []
    seen: set[str] = set()
    for cid in cited_ids:
        chunk = chunk_map.get(cid)
        if chunk is not None and cid not in seen:
            seen.add(cid)
            selected.append(chunk)
    answer_clean = strip_citation_tags(answer)
    answer_tokens = _content_tokens(answer_clean)
    question_tokens = _content_tokens(strip_citation_tags(question))
    answer_numbers = [m.base for m in _extract_number_mentions(answer_clean)]
    scored: list[tuple[float, int, Any]] = []
    for idx, chunk in enumerate(chunks):
        cid = _chunk_id(chunk)
        if not cid or cid in seen:
            continue
        text = _chunk_text(chunk)
        ctokens = _content_tokens(text)
        overlap = len(answer_tokens & ctokens) / max(1, len(answer_tokens)) if answer_tokens else 0.0
        q_overlap = len(question_tokens & ctokens) / max(1, len(question_tokens)) if question_tokens else 0.0
        score = overlap + 0.35 * q_overlap
        if answer_numbers:
            cite_numbers = [m.base for m in _extract_number_mentions(text)]
            if any(_num_close(a, b) for a in answer_numbers for b in cite_numbers):
                score += 0.75
        if score > 0:
            scored.append((score, idx, chunk))
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    # Cited chunks + up to 4 strongly overlapping retrieved chunks.
    for _, _, chunk in scored[:4]:
        cid = _chunk_id(chunk)
        if cid not in seen:
            seen.add(cid)
            selected.append(chunk)
    if selected:
        return selected
    return list(chunks[:8])


def _list_items(text: str, *, enumeration: bool) -> list[str]:
    items: list[str] = []
    for line in str(text or "").splitlines():
        m = re.match(r"^\s*(?:[-*•]|\d+[.)])\s+(.+)$", line)
        if m:
            items.append(m.group(1).strip())
    if len(items) < 2 and enumeration and ";" in text:
        items = [part.strip() for part in text.split(";") if len(part.strip()) >= 2]
    return [item for item in items if item]


def _evidence_list_segments(chunks: list[Any]) -> list[str]:
    segments: list[str] = []
    for chunk in chunks:
        text = _chunk_text(chunk)
        local: list[str] = []
        for line in text.splitlines():
            m = re.match(r"^\s*(?:[-*•]|\d+[.)])\s+(.+)$", line)
            if m:
                local.append(m.group(1).strip())
        if len(local) < 2 and ";" in text:
            local = [part.strip() for part in text.split(";") if len(part.strip()) >= 2]
        if len(local) >= 2:
            segments.extend(local)
    return segments


def verify_deterministic(question: str, answer: str, chunks: list[Any]) -> VerificationResult:
    if not str(answer or "").strip():
        return VerificationResult(
            verdict="fail",
            reasons=["empty_answer"],
            unsupported=["empty_answer"],
            supporting_chunk_ids=[_chunk_id(c) for c in chunks],
        )
    if is_refusal_answer(answer, question=question):
        return VerificationResult(verdict="pass", reasons=["refusal"], supporting_chunk_ids=[_chunk_id(c) for c in chunks])

    support_chunks, citation_issues = _select_support_chunks(answer, chunks)
    if not support_chunks:
        return VerificationResult(verdict="fail", reasons=["no_supporting_chunks"], unsupported=["no_supporting_chunks"])

    clean_answer = _clean_claim_text(answer)
    clean_question = strip_citation_tags(question)
    shape = detect_question_shape(clean_question)
    evidence_text = "\n".join(_chunk_text(c) for c in support_chunks)
    evidence_question_text = evidence_text + "\n" + clean_question

    evidence_mentions = _extract_number_mentions(evidence_text)
    evidence_numbers = [mention.base for mention in evidence_mentions]
    evidence_scale_hints = _extract_scale_hints(evidence_text)
    evidence_scale_factors = {_SCALE[scale] for scale in evidence_scale_hints if scale in _SCALE}
    evidence_allowed_all = _apply_scale_factors(evidence_numbers, evidence_scale_factors)

    question_mentions = _extract_number_mentions(clean_question)
    question_bases = [mention.base for mention in question_mentions]
    question_scale_hints = _extract_scale_hints(clean_question)
    question_scale_factors = {_SCALE[scale] for scale in question_scale_hints if scale in _SCALE}
    question_allowed_all = _apply_scale_factors(question_bases, question_scale_factors)
    question_allowed_all.extend(mention.value for mention in question_mentions)

    derived_numbers = _derived_numbers(evidence_numbers)
    derived_numbers.extend(_year_span_numbers(evidence_numbers + question_bases))
    answer_bases = [mention.base for mention in _extract_number_mentions(clean_answer)]
    derived_numbers.extend(_subset_sums(_overlapping_values(evidence_numbers, answer_bases)))
    arithmetic_context = shape == "quantitative" or bool(
        re.search(
            r"\b(times|multipl\w*|divid\w*|percent\w*|ratio|average|mean|sum|total|add\w*|subtract\w*|minus|plus|difference)\b",
            clean_question + " " + clean_answer,
            re.IGNORECASE,
        )
    )
    if arithmetic_context:
        derived_numbers.extend([0.0, 1.0, 2.0, 100.0])
    allowed_base = evidence_numbers + derived_numbers

    fail_reasons: list[str] = []
    escalate_reasons: list[str] = list(citation_issues)
    unsupported: list[str] = []

    for mention in _extract_number_mentions(clean_answer):
        if mention.scale:
            scaled_match = _num_supported(mention.value, evidence_allowed_all + question_allowed_all)
            base_match = _num_supported(mention.base, allowed_base + question_bases)
            base_with_known_unit = base_match and mention.scale in evidence_scale_hints
            supported = scaled_match or base_with_known_unit
        else:
            supported = _num_supported(mention.value, allowed_base + question_bases)
        if not supported:
            reason = f"unsupported_number:{_fmt_num(mention.value)}"
            fail_reasons.append(reason)
            unsupported.append(_fmt_num(mention.value))

    evidence_dates = _extract_dates(evidence_question_text)
    for d in _extract_dates(clean_answer):
        if d not in evidence_dates:
            reason = f"unsupported_date:{d[0]:04d}-{d[1]:02d}-{d[2]:02d}"
            fail_reasons.append(reason)
            unsupported.append(reason)

    evidence_lower = evidence_question_text.lower()
    for email in _extract_emails(clean_answer):
        if email not in evidence_lower:
            reason = f"unsupported_email:{email}"
            fail_reasons.append(reason)
            unsupported.append(email)

    for identifier in _extract_ids(clean_answer):
        if identifier not in re.sub(r"\s+", " ", evidence_lower):
            reason = f"unsupported_id:{identifier}"
            fail_reasons.append(reason)
            unsupported.append(identifier)

    evidence_tokens = _all_tokens(evidence_question_text)
    for entity in _extract_named_entities(clean_answer):
        entity_norm = re.sub(r"['’]s\b", "", entity.lower())
        entity_tokens = [
            tok for tok in re.findall(r"[a-z0-9]+", entity_norm)
            if len(tok) >= 2 and tok not in _STOPWORDS
        ]
        missing_tokens = [tok for tok in entity_tokens if tok not in evidence_tokens]
        if entity_tokens and missing_tokens:
            escalate_reasons.append(f"entity_not_in_evidence:{entity[:80]}")

    for fidelity_issue in _question_fidelity_failures(clean_question, clean_answer, evidence_text, shape):
        if fidelity_issue not in fail_reasons:
            fail_reasons.append(fidelity_issue)
            unsupported.append(fidelity_issue)

    # If the answer uses citation tags, hard facts in a cited sentence must be
    # supported by the source(s) that sentence actually cites, not merely by
    # some other retrieved chunk. Uncited paraphrase sentences are left to the
    # prompt/LLM verifier so a trailing citation for a paragraph is not punished.
    if extract_citation_chunk_ids(answer):
        all_chunks_by_id = {_chunk_id(c): c for c in chunks if _chunk_id(c)}
        for claim_index, claim in enumerate(_split_claim_segments(answer)):
            if not strip_citation_tags(claim).strip() or not extract_citation_chunk_ids(claim):
                continue
            hard_claim_reasons, _soft_claim_reasons = _segment_citation_failures(
                segment=claim,
                segment_index=claim_index,
                chunk_map=all_chunks_by_id,
                clean_question=clean_question,
                question_bases=question_bases,
                shape=shape,
            )
            for reason in hard_claim_reasons:
                if reason not in fail_reasons:
                    fail_reasons.append(reason)
                    unsupported.append(reason)

    support_tokens = _content_tokens(evidence_text)
    if shape == "polar":
        first = clean_answer.strip().split(None, 1)[0].strip(".,:;!?").lower() if clean_answer.strip() else ""
        if first in {"yes", "no"}:
            q_tokens = _content_tokens(clean_question)
            if len(q_tokens) >= 2:
                overlap = len(q_tokens & support_tokens) / max(1, len(q_tokens))
                if overlap < 0.4:
                    escalate_reasons.append("polar_evidence_mismatch")

    for idx, sentence in enumerate(_split_sentences(clean_answer)):
        if re.search(r"\d", sentence) and re.search(
            r"\b(calculat\w*|comput\w*|divid\w*|multipl\w*|times|percent\w*|ratio|formula|operand|average|mean|sum|total)\b",
            sentence,
            re.IGNORECASE,
        ):
            continue
        tokens = _content_tokens(sentence)
        if len(tokens) < 4:
            continue
        overlap_ratio = len(tokens & support_tokens) / max(1, len(tokens))
        if overlap_ratio < _SUPPORT_THRESHOLD:
            escalate_reasons.append(f"low_evidence_support:sentence{idx + 1}")

    answer_tokens = _content_tokens(clean_answer)
    for item in _list_items(strip_citation_tags(answer), enumeration=(shape == "enumeration")):
        item_tokens = _content_tokens(item)
        if len(item_tokens) >= 2:
            if len(item_tokens & support_tokens) / max(1, len(item_tokens)) < 0.25:
                escalate_reasons.append(f"unsupported_list_item:{item[:60]}")

    if shape == "enumeration":
        q_tokens = _content_tokens(clean_question)
        for segment in _evidence_list_segments(support_chunks):
            seg_tokens = _content_tokens(segment)
            if len(seg_tokens) < 2:
                continue
            if q_tokens and not (seg_tokens & q_tokens):
                continue
            if len(seg_tokens & answer_tokens) / max(1, len(seg_tokens)) < 0.4:
                escalate_reasons.append(f"possible_missing_item:{segment[:60]}")

    def _uniq(items: list[str], limit: int = 6) -> list[str]:
        out: list[str] = []
        for item in items:
            if item not in out:
                out.append(item)
            if len(out) >= limit:
                break
        return out

    support_ids = [_chunk_id(c) for c in support_chunks]
    if shape == "summarization" and fail_reasons:
        # Summaries paraphrase and round values from long sources; let the
        # LLM verifier decide instead of hard-failing on a numeric/entity
        # string mismatch.
        escalate_reasons.extend(fail_reasons)
        fail_reasons = []
        unsupported = []
    if fail_reasons:
        reasons = _uniq(fail_reasons + escalate_reasons)
        return VerificationResult(
            verdict="fail",
            reasons=reasons,
            unsupported=_uniq(unsupported or fail_reasons),
            supporting_chunk_ids=support_ids,
        )
    if escalate_reasons:
        return VerificationResult(
            verdict="escalate",
            reasons=_uniq(escalate_reasons),
            unsupported=[],
            supporting_chunk_ids=support_ids,
        )
    return VerificationResult(verdict="pass", reasons=[], unsupported=[], supporting_chunk_ids=support_ids)


def _citation_support_score(
    citation: dict[str, Any],
    answer_tokens: set[str],
    answer_numbers: list[float],
) -> int:
    ctext = str(citation.get("chunk_text") or citation.get("snippet") or "")
    ctokens = _content_tokens(ctext)
    overlap = len(answer_tokens & ctokens)
    score = overlap
    if answer_numbers:
        cite_numbers = [m.base for m in _extract_number_mentions(ctext)]
        if any(_num_close(a, b) for a in answer_numbers for b in cite_numbers):
            score += 2
    return score


def trim_citations(
    answer: str,
    citations: list[dict[str, Any]],
    chunks: list[Any],
    question: str = "",
) -> list[dict[str, Any]]:
    if not citations:
        return []
    cited_ids = extract_citation_chunk_ids(answer)
    cited_set = set(cited_ids)
    kept = [c for c in citations if str(c.get("chunk_id") or "") in cited_set] if cited_ids else []
    if is_refusal_answer(answer, question=question):
        if kept:
            return kept[:2]
        return citations[:2]
    answer_clean = strip_citation_tags(answer)
    answer_tokens = _content_tokens(answer_clean)
    answer_numbers = [m.base for m in _extract_number_mentions(answer_clean)]
    if kept:
        selected = list(kept)
        selected_ids = {id(c) for c in selected}
        extras: list[tuple[int, int, dict[str, Any]]] = []
        for idx, citation in enumerate(citations):
            if id(citation) in selected_ids:
                continue
            score = _citation_support_score(citation, answer_tokens, answer_numbers)
            if score >= 2:
                extras.append((score, -idx, citation))
        extras.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, citation in extras[:2]:
            if id(citation) not in selected_ids:
                selected.append(citation)
                selected_ids.add(id(citation))
        return selected[:4]
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, citation in enumerate(citations):
        score = _citation_support_score(citation, answer_tokens, answer_numbers)
        if score >= 2:
            scored.append((score, -idx, citation))
    if scored:
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = {id(c) for _, _, c in scored[:4]}
        return [c for c in citations if id(c) in chosen]
    return citations[:2]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_evidence_block(chunks: list[Any], max_evidence_chars: int) -> str:
    """Build an evidence block that gives every selected chunk a fair share.

    Previously the block took chunks in order and stopped at the character
    limit, so later cited chunks could be dropped entirely. Now remaining
    budget is divided across the remaining chunks (short chunks leave extra
    budget for later ones).
    """
    parts: list[str] = []
    used = 0
    usable = [c for c in chunks if _chunk_text(c).strip()]
    for idx, chunk in enumerate(usable):
        text = _chunk_text(chunk).strip()
        header = f"[{idx + 1}] chunk_id={_chunk_id(chunk)} file={_get(chunk, 'file_path', '')} page={_get(chunk, 'page_number', '')}\n"
        remaining_chars = max_evidence_chars - used
        remaining_chunks = len(usable) - idx
        if remaining_chars <= len(header) + 40:
            break
        share = max(len(header) + 80, remaining_chars // max(1, remaining_chunks))
        share = min(share, remaining_chars)
        body_budget = max(0, share - len(header))
        body = text
        if len(body) > body_budget:
            body = body[:body_budget].rstrip() + "\n[...truncated...]"
        piece = header + body
        parts.append(piece)
        used += len(piece)
        if used >= max_evidence_chars:
            break
    return "\n\n".join(parts)


async def verify_with_llm(
    question: str,
    answer: str,
    chunks: list[Any],
    llm_client: Any,
    *,
    timeout: float = 20.0,
    max_evidence_chars: int = 8000,
) -> LLMVerificationResult:
    if llm_client is None or not getattr(llm_client, "enabled", False):
        return LLMVerificationResult(verdict="error", reason="llm_unavailable")
    evidence = _build_evidence_block(chunks, max_evidence_chars=max_evidence_chars)
    system = (
        "You are a strict evidence verification checker for a local document assistant. "
        "Compare the ANSWER with the EVIDENCE and return JSON only with keys: "
        "verdict (supported|unsupported|uncertain), corrected_answer (string or null), reason (short string). "
        "supported means every factual claim in the answer is explicitly supported by the evidence or is a correct arithmetic derivation from evidence values, "
        "with no invented entities, numbers, dates, identifiers, or attributes. "
        "unsupported means at least one claim is contradicted by or absent from the evidence, or the answer states a nearby fact instead of the requested one. "
        "uncertain means the evidence is ambiguous or insufficient to decide without guessing. "
        "A difference only in scale/unit wording, formatting, quote style, or inline citation tags is not itself unsupported if the underlying numeric value or factual content matches the evidence; treat that as supported, or return a corrected_answer with the fix. "
        "Missing or malformed inline citation tags are not a factual error; judge the answer's claims against the EVIDENCE. "
        "If the answer is substantively correct and only has wording, formatting, unit, or citation-tag issues, return supported or a corrected_answer, never unsupported. "
        "Return unsupported only when a specific claim is contradicted by the evidence or absent from it and cannot be derived from it, and name that conflicting or missing evidence span in the reason. "
        "A refusal that says the evidence does not support an answer is supported, not unsupported. "
        "For classification questions, when the supplied label set includes a label meaning absent or not mentioned and the evidence does not address the tested claim, treat that classification as supported by the evidence. "
        "If the question asks for a specific period/qualifier/relation/attribute and the answer addresses a nearby period, qualifier, reversed relation, or different attribute, return unsupported. "
        "If a yes/no question is about evidence that only says something might/may be true, is limited, or does not confirm it, a definitive Yes/No is unsupported. "
        "If corrected_answer is provided it must use only facts from the evidence and answer the question directly; otherwise return null."
    )
    user = (
        f"QUESTION:\n{question}\n\n"
        f"ANSWER:\n{answer}\n\n"
        f"EVIDENCE:\n{evidence}\n\nJSON:"
    )
    try:
        resp = await asyncio.wait_for(
            llm_client.chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=300,
                enable_thinking=False,
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        return LLMVerificationResult(verdict="error", reason="timeout")
    except Exception as exc:  # noqa: BLE001
        return LLMVerificationResult(verdict="error", reason=f"{type(exc).__name__}")
    obj = _extract_json_object(getattr(resp, "content", "") or "")
    if not obj:
        return LLMVerificationResult(verdict="error", reason="unparsed_response")
    raw_verdict = str(obj.get("verdict") or "").strip().lower()
    if raw_verdict not in {"supported", "unsupported", "uncertain"}:
        return LLMVerificationResult(verdict="error", reason="invalid_verdict")
    corrected = obj.get("corrected_answer")
    corrected_text = str(corrected).strip() if isinstance(corrected, str) else ""
    if corrected_text.lower() in {"null", "none", ""}:
        corrected_text = ""
    reason = str(obj.get("reason") or "").strip()[:300]
    return LLMVerificationResult(verdict=raw_verdict, corrected_answer=corrected_text[:4000], reason=reason)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def compute_answer_confidence(
    *,
    route: str = "document",
    outcome: VerificationOutcome | None = None,
    best_rerank_score: float | None = None,
    rerank_threshold: float | None = None,
    supporting_citations: int = 0,
    total_citations: int = 0,
    answer: str = "",
    revised: bool = False,
    refused: bool = False,
    sql_rows: int | None = None,
    question: str = "",
) -> dict[str, Any]:
    supporting = max(0, int(supporting_citations or 0))
    total = max(0, int(total_citations or 0))
    mode = outcome.mode if outcome is not None else ""
    reasons: list[str] = list(outcome.reasons) if outcome is not None else []
    llm_reason = outcome.llm_reason if outcome is not None else ""
    if llm_reason and llm_reason not in reasons:
        reasons.append(llm_reason)

    verifier_component: float | None = None
    verifier_label = "not_run"
    if route == "sql":
        verifier_label = "deterministic_sql"
        # SQL execution is exact, but a non-empty result is not by itself a
        # calibrated confidence signal; keep it medium until evidence checks run.
        if sql_rows is None:
            score = 50
        elif sql_rows > 0:
            score = 62
        else:
            score = 25
    else:
        if outcome is not None:
            if outcome.llm_verdict:
                verdict = outcome.llm_verdict.lower()
                if verdict == "supported":
                    verifier_component = 0.9
                    verifier_label = "llm_supported"
                elif verdict == "uncertain":
                    verifier_component = 0.45
                    verifier_label = "llm_uncertain"
                elif verdict == "unsupported":
                    verifier_component = 0.15
                    verifier_label = "llm_unsupported"
                else:
                    verifier_label = "llm_error"
                    if outcome.deterministic is not None:
                        if outcome.deterministic.verdict == "pass":
                            verifier_component = 0.85
                        elif outcome.deterministic.verdict == "escalate":
                            verifier_component = 0.5
                        else:
                            verifier_component = 0.2
            elif outcome.stage == "skipped":
                verifier_label = "disabled"
            elif outcome.deterministic is not None:
                verdict = outcome.deterministic.verdict
                if verdict == "pass":
                    verifier_component = 1.0
                    verifier_label = "pass"
                elif verdict == "escalate":
                    verifier_component = 0.55
                    verifier_label = "escalated"
                else:
                    verifier_component = 0.2
                    verifier_label = "fail"

        abstained = bool(refused or is_refusal_answer(answer, question=question))
        components: list[tuple[float, float]] = []
        if best_rerank_score is not None:
            best = float(best_rerank_score)
            threshold = float(rerank_threshold if rerank_threshold is not None else 0.0)
            if rerank_threshold is not None and threshold > 0:
                rerank_norm = _clamp01((best - threshold) / 0.5)
            else:
                rerank_norm = _clamp01(best)
            components.append((rerank_norm, 0.4))
        if verifier_component is not None:
            components.append((verifier_component, 0.45))
        citation_norm = 0.0 if supporting == 0 else (0.8 if supporting == 1 else 1.0)
        if total > 0 or supporting > 0:
            components.append((citation_norm, 0.15))
        raw = sum(value * weight for value, weight in components) / sum(weight for _, weight in components) if components else 0.5
        if outcome is not None and outcome.escalated and (not outcome.llm_verdict or outcome.llm_verdict.lower() != "supported"):
            raw = min(raw, 0.70)
        if revised and not abstained:
            raw = min(raw, 0.70)
        if abstained:
            raw = min(raw * 0.25, 0.20)
        score = int(round(_clamp01(raw) * 100))

    if route == "sql":
        abstained = bool(refused or sql_rows == 0)
        if abstained:
            score = min(score, 30)
    else:
        abstained = bool(refused or is_refusal_answer(answer, question=question))
    score = max(0, min(100, int(score)))
    if score >= 75:
        level = "high"
    elif score >= 45:
        level = "medium"
    else:
        level = "low"

    signals: dict[str, Any] = {
        "route": route,
        "supporting_citations": supporting,
        "total_citations": total,
        "verification": verifier_label,
        "verification_mode": mode,
        "revised": bool(revised),
        "abstained": abstained,
        "reasons": reasons[:6],
    }
    if best_rerank_score is not None:
        signals["rerank_score"] = round(float(best_rerank_score), 4)
    if rerank_threshold is not None:
        signals["rerank_threshold"] = round(float(rerank_threshold), 4)
    if sql_rows is not None:
        signals["sql_rows"] = int(sql_rows)
    return {
        "level": level,
        "score": score,
        "abstained": abstained,
        "signals": signals,
    }


class AnswerVerifier:
    def __init__(
        self,
        llm_client: Any = None,
        *,
        mode: str = "enforce",
        llm_timeout_s: float = 20.0,
        max_evidence_chars: int = 8000,
    ):
        normalized = str(mode or "enforce").strip().lower()
        self.mode = normalized if normalized in {"off", "shadow", "enforce"} else "enforce"
        self.llm = llm_client
        self.llm_timeout_s = max(0.5, float(llm_timeout_s or 20.0))
        self.max_evidence_chars = max(500, int(max_evidence_chars or 8000))

    @classmethod
    def from_config(cls, llm_client: Any = None, *, mode: str | None = None) -> "AnswerVerifier":
        try:
            from backend.config import effective_config

            cfg = effective_config()
        except Exception:
            cfg = {}
        chosen_mode = mode if mode is not None else cfg.get("verification_mode", "enforce")
        try:
            timeout = float(cfg.get("verification_llm_timeout_s", 20.0))
        except Exception:
            timeout = 20.0
        try:
            max_chars = int(cfg.get("verification_max_evidence_chars", 8000))
        except Exception:
            max_chars = 8000
        return cls(llm_client, mode=str(chosen_mode), llm_timeout_s=timeout, max_evidence_chars=max_chars)

    @property
    def is_off(self) -> bool:
        return self.mode == "off"

    async def verify(
        self,
        *,
        question: str,
        answer: str,
        chunks: list[Any],
        citations: list[dict[str, Any]] | None = None,
    ) -> VerificationOutcome:
        original = str(answer or "").strip()
        if self.mode == "off":
            return VerificationOutcome(
                original_answer=original,
                final_answer=original,
                revised=False,
                mode="off",
                stage="skipped",
                deterministic=None,
                reasons=["verification_off"],
            )
        if not original:
            empty_det = VerificationResult(verdict="fail", reasons=["empty_answer"], unsupported=["empty_answer"])
            final = grounded_refusal()
            return VerificationOutcome(
                original_answer=original,
                final_answer=final,
                revised=True,
                mode=self.mode,
                stage="deterministic",
                deterministic=empty_det,
                escalated=False,
                reasons=["empty_answer"],
            )
        det = verify_deterministic(question, original, chunks)
        if det.verdict == "pass":
            return VerificationOutcome(
                original_answer=original,
                final_answer=original,
                revised=False,
                mode=self.mode,
                stage="deterministic",
                deterministic=det,
                escalated=False,
            )
        if self.mode == "shadow":
            return VerificationOutcome(
                original_answer=original,
                final_answer=original,
                revised=False,
                mode="shadow",
                stage="deterministic",
                deterministic=det,
                escalated=True,
                reasons=list(det.reasons),
            )
        llm_chunks = _llm_evidence_chunks(question, original, chunks)
        llm_result = await verify_with_llm(
            question,
            original,
            llm_chunks,
            self.llm,
            timeout=self.llm_timeout_s,
            max_evidence_chars=self.max_evidence_chars,
        )
        final = original
        revised = False
        fidelity_prefixes = ("period_mismatch",)
        has_fidelity_issue = any(str(reason).startswith(fidelity_prefixes) for reason in det.reasons)
        if llm_result.verdict == "supported":
            if has_fidelity_issue:
                corrected = llm_result.corrected_answer.strip()
                if corrected and verify_deterministic(question, corrected, chunks).verdict != "fail":
                    final = corrected
                else:
                    final = grounded_refusal()
                revised = final != original
            elif det.verdict == "fail":
                # A same-model verifier must not overrule a hard deterministic
                # failure (invented number/date/identifier). Refuse instead.
                final = grounded_refusal()
                revised = True
            else:
                final = original
        elif llm_result.verdict == "unsupported":
            corrected = llm_result.corrected_answer.strip()
            if corrected and _canonical_answer_text(corrected) == _canonical_answer_text(original):
                final = original
            elif corrected and det.verdict == "fail" and verify_deterministic(question, corrected, chunks).verdict != "fail":
                # Only replace a hard-failing answer with a verified correction.
                # Soft escalations keep the original and add a caveat to avoid
                # false corrections from same-model verifier disagreements.
                final = corrected
            elif det.verdict == "fail":
                final = grounded_refusal()
            else:
                # Soft escalation only (e.g., wording/entity heuristics or
                # long-form classification): keep the answer rather than
                # replacing it with a generic refusal.
                final = original + "\n\n" + UNCERTAINTY_CAVEAT
            revised = final != original
        elif llm_result.verdict == "uncertain":
            if det.verdict == "fail":
                final = grounded_refusal()
            else:
                final = original + "\n\n" + UNCERTAINTY_CAVEAT
            revised = final != original
        else:
            if det.verdict == "fail":
                final = grounded_refusal()
                revised = final != original
            else:
                final = original + "\n\n" + UNCERTAINTY_CAVEAT
                revised = final != original
        return VerificationOutcome(
            original_answer=original,
            final_answer=final,
            revised=revised,
            mode=self.mode,
            stage="llm" if llm_result.verdict != "error" else "deterministic_fallback",
            deterministic=det,
            llm_verdict=llm_result.verdict,
            llm_reason=llm_result.reason,
            escalated=True,
            reasons=list(det.reasons),
        )
