from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from backend.rag.answer_policy import detect_question_shape, is_definitional_question
from backend.rag.llm_client import LlamaCppClient
from backend.rag.thinking import thinking_level_for_question


@dataclass
class RouteDecision:
    intent: str
    thinking_enabled: bool
    filters: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    subqueries: list[str] = field(default_factory=list)
    domain_hint: str = "general_business"
    meta_kind: str = ""
    thinking_level: str = ""
    route_source: str = "heuristic"

    def __post_init__(self) -> None:
        if not self.thinking_level:
            self.thinking_level = "brief" if self.thinking_enabled else "off"
        self.thinking_enabled = self.thinking_level != "off"


def _with_thinking_level(decision: RouteDecision, query: str) -> RouteDecision:
    decision.thinking_level = thinking_level_for_question(query, decision.intent, reason=decision.reason)
    decision.thinking_enabled = decision.thinking_level != "off"
    return decision


INTENTS = {"META", "DIRECT_LOOKUP", "MULTIHOP_REASONING", "TABULAR_ANALYTICS"}

_SOCIAL_ONLY_RE = re.compile(
    r"^(?:(?:hi|hello|hey|yo|good morning|good afternoon|good evening|good night)(?: there)?|"
    r"(?:thanks|thank you)(?: (?:so much|a lot|very much))?|"
    r"(?:ok|okay|cool|great|nice|perfect|awesome|got it|makes sense|understood|bye|goodbye)|"
    r"test|testing|ping|you there|are you there|how are you(?: doing)?|how's it going|what's up)"
    r"[\s!.,?]*$",
    re.IGNORECASE,
)
_META_APP_RE = re.compile(
    r"\b(?:what can you do|what do you do|who are you|what are you|how do you work|your capabilities|"
    r"how (?:do|does) (?:the )?citations? work|how (?:do|does) this (?:app|assistant) work|"
    r"where are my files (?:stored|kept)|are you offline|do you use the internet)\b"
    r"|\b(?:what|which|list|show)\b[^?]{0,80}\b(?:folders?|files?|documents?|sources?)\b[^?]{0,80}\b"
    r"(?:connected|indexed|watched|you have access to|do you have access to)\b"
    r"|\b(?:connected|indexed|watched)\s+(?:folders?|files?|documents?|sources?)\b"
    r"|\b(?:what|which)\s+(?:folders?|files?|documents?|sources?)\s+"
    r"(?:do you have|are connected|are indexed|are watched)\s*\??$",
    re.IGNORECASE,
)


def _meta_kind(query: str) -> str | None:
    q = (query or "").strip()
    ql = q.lower()
    if _SOCIAL_ONLY_RE.fullmatch(ql):
        if re.match(r"^(?:hi|hello|hey|yo|good (?:morning|afternoon|evening|night))", ql):
            return "greeting"
        if re.match(r"^(?:thanks|thank you)", ql):
            return "thanks"
        if re.match(r"^(?:bye|goodbye)", ql):
            return "farewell"
        if re.match(r"^(?:ok|okay|cool|great|nice|perfect|awesome|got it|makes sense|understood)", ql):
            return "ack"
        return "social"
    if _META_APP_RE.search(ql):
        if re.search(r"\b(?:connected|indexed|watched)\b", ql) or re.search(
            r"\b(?:what|which|list|show)\b.*\b(?:folders?|files?|documents?|sources?)\b", ql
        ):
            return "connected_sources"
        return "app_help"
    return None

DOMAIN_HINTS = {
    "legal_compliance",
    "healthcare",
    "government_compliance",
    "accounting_finance",
    "real_estate_trades",
    "general_business",
}

_DOMAIN_HINT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("healthcare", re.compile(r"\b(patient|medical|clinical|clinic|copay|diagnos[ie]s?|dosage|dose|medication|prescription|physician|provider|hospital|treatment|hipaa|lab results?|symptom)\b")),
    ("real_estate_trades", re.compile(r"\b(property|properties|lease|tenant|landlord|inspection|permit|appraisal|deed|mortgage|contractor|renovation|job site|real estate)\b")),
    ("government_compliance", re.compile(r"\b(government|regulation|regulatory|statute|ordinance|compliance|agency|public policy|policy number|obligations?)\b")),
    ("legal_compliance", re.compile(r"\b(contract|clause|indemnif\w*|liability|lawsuit|attorney|legal|nda|non-disclosure|terms and conditions|termination|discrepanc\w*)\b")),
    ("accounting_finance", re.compile(r"\b(invoice|ledger|revenue|expense|budget|payroll|accounting|finance|financial|tax return|balance sheet|profit|spreadsheet|workbook|vendor|amount|total|subtotal)\b")),
]


def _heuristic_domain_hint(query: str) -> str:
    ql = (query or "").lower()
    for key, pattern in _DOMAIN_HINT_PATTERNS:
        if pattern.search(ql):
            return key
    return "general_business"


_BRIDGE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:spouse|partner|wife|husband|child|children|mother|father|parent|sibling|grandmother|grandfather|grandparent|paternal|maternal)\s+of\b",
        r"\b(?:owner|founder|co-founder|employer|employee|manager|director|president|ceo|head|leader|manufacturer|distributor|supplier|vendor|successor|predecessor|author|creator|producer|composer|inventor|developer|publisher|operator|builder|architect|designer|representative|agent|member|partner)\s+of\b",
        r"\bsucceeded\s+(?:the\s+)?(?:owner|founder|company|president|ceo|director|manager|leader|head)\b",
        r"\b(?:owned|operated|managed|founded|formed|led|headed|produced|directed|written|composed|invented|designed|distributed|published|manufactured|built|created|developed|run|supported|funded|backed|sponsored|represented|employed)\s+by\b",
        r"\b(?:company|organi[sz]ation|group|business|institution|agency|entity|person|individual|team|club|band|artist|work|title|show|film|movie|album|song|book|novel|series|game|event|tournament|competition|award|prize|product|service|project|program|publication|position|role|office|job|venue|arena|stadium|place|location|facility|building|site|room|hall|theater|theatre|center|centre)\s+(?:that|who|where|which)\b",
        r"\b(?:member|part|subsidiary|division|department|branch)\s+of\b",
        r"\bsame\s+(?:nationality|citizenship|country|city|state|province|region|neighborhood|school|university|team|organi[sz]ation|company|employer|industry|profession)\b",
        r"\bwhich\s+(?:one\s+)?(?:is|was|comes?|came)\s+(?:first|earlier|later|older|younger|larger|smaller|bigger|higher|lower|newer)\b",
        r"\b(?:position|role|office|title)\s+(?:was\s+)?held\s+by\b",
        r"\b(?:who|what|which)\s+(?:company|organi[sz]ation|entity|person)\s+owns\b|\bwho\s+owns\s+(?:the\s+)?\b",
        r"\b\w+'s\s+(?:paternal\s+|maternal\s+)?(?:[a-z][a-z'-]*\s+){0,2}(?:grandfather|grandmother|father|mother|spouse|child|children|wife|husband|partner|employer|sibling|manager|director|president|ceo|owner|founder|company|business|organi[sz]ation|successor|predecessor|supplier|vendor|client|customer|subsidiary|headquarters|location|country|city|birthplace)\b",
        r"\b(?:parent|subsidiary|affiliate)\s+(?:company|organi[sz]ation|entity)?\b",
        r"\b(?:can|does|did|will|would|holds?|seats?)\s+(?:seat|hold|accommodate|house|fit)\s+(?:how many|what|which)\b|\b(?:seats?|holds?|capacity)\s+(?:how many|what)\b",
    )
]


def _looks_like_bridge_question(query: str) -> bool:
    return any(pattern.search(query or "") for pattern in _BRIDGE_PATTERNS)


_AGGREGATE_RE = re.compile(
    r"\b(total|sum|average|avg|mean|counts?|how many|top\s+\d+|group by|max(?:imum)?|min(?:imum)?|trend|monthly|quarterly|"
    r"most\s+(?:common|frequent(?:ly)?)|highest|lowest|largest|smallest|percent(?:age)?|ratio|proportion|distribution|"
    r"breakdown|year-over-year|most\s+recent|latest|earliest|change|increase|decrease|compare|comparison|difference)\b",
    re.IGNORECASE,
)
_TABULAR_TERM_RE = re.compile(
    r"\b(sheet|spreadsheet|xlsx|csv|jsonl|record|records|dataset|ledger|invoice|table|rows?|columns?|entries|"
    r"patients?|encounters?|conditions?|medications?|prescriptions?|observations?|procedures?|allergies|careplans?|"
    r"immunizations?|diagnos(?:is|es)|labs?|vitals?|visits?)\b",
    re.IGNORECASE,
)
_BY_PER_AGGREGATE_RE = re.compile(r"\b(total|sum|average|avg|mean|count|how many)\b.*\b(by|per)\b")


def _heuristic_route(query: str) -> RouteDecision | None:
    q = query.strip()
    ql = q.lower()
    filters: dict[str, Any] = {}
    domain_hint = _heuristic_domain_hint(q)
    mtype = re.search(r"\b(pdf|docx|xlsx|csv|jsonl|json|email|eml|msg|image|png|jpg)\b", ql)
    if mtype:
        t = mtype.group(1)
        filters["file_type"] = {"image": "png", "email": "eml"}.get(t, t)
    mfolder = re.search(r"\b(?:in|from)\s+([A-Za-z0-9_\-\\/: ]{3,60})\s+folder\b", q)
    if mfolder:
        filters["folder"] = mfolder.group(1).strip().strip('"\'')

    meta_kind = _meta_kind(q)
    if meta_kind:
        return RouteDecision(
            intent="META",
            thinking_enabled=False,
            filters={},
            domain_hint=domain_hint,
            reason=f"heuristic: meta ({meta_kind})",
            meta_kind=meta_kind,
        )

    looks_like_request = bool(
        "?" in q
        or re.match(
            r"^(what|what's|who|when|where|why|how|which|can|could|would|should|do|does|did|is|are|was|were|will|have|has|had|tell|explain|describe|summarize|summary|find|show|look|list|name|classify|determine|identify|extract|provide|state|define|calculate|compute|report|select|choose|order|sort|rank|convert|translate|give|compare|contrast|check|locate|search|walk|please|total|sum|average|avg|count|top|group|max|min|trend|monthly|quarterly)\b",
            ql,
        )
        or (
            re.match(r"^(?:in|for|on|during|by|from|between|across)\b", ql)
            and re.search(r"\b(?:what|which|who|when|where|why|how)\b", ql)
        )
    )
    if not looks_like_request:
        return RouteDecision(
            intent="DIRECT_LOOKUP",
            thinking_enabled=False,
            filters=filters,
            domain_hint=domain_hint,
            reason="heuristic: non-question request (grounded lookup)",
            route_source="heuristic",
        )

    explicit_table_cue = bool(re.search(r"\b(?:spreadsheet|xlsx|csv|tsv|sheet|table|column|row|dataset)\b", ql))
    if is_definitional_question(q) and not explicit_table_cue:
        return RouteDecision(
            intent="DIRECT_LOOKUP",
            thinking_enabled=False,
            filters=filters,
            domain_hint=domain_hint,
            reason="heuristic: definitional question",
            route_source="definitional_rule",
        )

    if _looks_like_bridge_question(q):
        return RouteDecision(intent="MULTIHOP_REASONING", thinking_enabled=True, filters=filters, domain_hint=domain_hint, reason="heuristic: multihop bridge")

    if re.search(r"\b(tell me about|explain|describe|summarize|summary of|overview of|walk me through|what does .* say|what was covered|covered in)\b", ql):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters=filters, domain_hint=domain_hint, reason="heuristic: direct lookup")

    shape = detect_question_shape(q)
    quantitative_tabular = bool(
        shape == "quantitative"
        and re.search(r"\d", ql)
        and re.search(
            r"\b(percent\w*|ratio|proportion|average|avg|mean|total|sum|count|how many|fraction|rate|per)\b",
            ql,
        )
    )
    tabular = (
        (_AGGREGATE_RE.search(ql) and _TABULAR_TERM_RE.search(ql))
        or _BY_PER_AGGREGATE_RE.search(ql)
        or quantitative_tabular
    )
    if tabular:
        return RouteDecision(intent="TABULAR_ANALYTICS", thinking_enabled=True, filters=filters, domain_hint=domain_hint, reason="heuristic: tabular analytics")

    if re.search(r"\b(compare|contrast|difference|differences|discrepanc|contradict|timeline|across|between .* and .*|reconcile|which .* but .*|summarize .* across)\b", ql):
        return RouteDecision(intent="MULTIHOP_REASONING", thinking_enabled=True, filters=filters, domain_hint=domain_hint, reason="heuristic: multihop reasoning")

    if re.search(r"\b(what is|what's|when is|when did|who is|where is|find|show me|look up|policy for|amount for|date of)\b", ql):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters=filters, domain_hint=domain_hint, reason="heuristic: direct lookup")
    if len(ql.split()) <= 14:
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters=filters, domain_hint=domain_hint, reason="heuristic: short lookup")
    return None


def _coerce_subqueries(items: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(items, list):
        return out
    for item in items:
        value = ""
        if isinstance(item, str):
            value = item
        elif isinstance(item, dict):
            for key in ("subquery", "query", "question", "text"):
                if item.get(key):
                    value = str(item.get(key))
                    break
        value = value.strip()
        if value and value not in out:
            out.append(value)
    return out


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


_DECISIVE_HEURISTIC_REASONS = frozenset({
    "heuristic: tabular analytics",
    "heuristic: non-question request (grounded lookup)",
    "heuristic: definitional question",
})


def _heuristic_is_decisive(decision: RouteDecision) -> bool:
    """Return True when the heuristic decision does not need model confirmation."""
    return decision.reason in _DECISIVE_HEURISTIC_REASONS


class IntentRouter:
    def __init__(self, llm_client: LlamaCppClient | None = None):
        self.llm = llm_client

    async def route(self, query: str, *, use_llm: bool = True) -> RouteDecision:
        heur = _heuristic_route(query)
        if heur is not None:
            _with_thinking_level(heur, query)
        if heur and (heur.intent == "META" or _heuristic_is_decisive(heur) or not use_llm or self.llm is None):
            return heur
        if not use_llm or self.llm is None:
            return heur or _with_thinking_level(RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, reason="default fallback", route_source="fallback"), query)

        prompt = {
            "role": "system",
            "content": (
                "Classify the user query for a local source-grounded document assistant. Return JSON only with keys: "
                "intent (META|DIRECT_LOOKUP|MULTIHOP_REASONING|TABULAR_ANALYTICS), "
                "domain (legal_compliance|healthcare|government_compliance|accounting_finance|real_estate_trades|general_business), "
                "filters (object with optional folder,date_range,file_type,entity_names), "
                "subqueries (array of plain strings, never objects), reason (short). "
                "Use date_range only when the user explicitly asks to filter files by file metadata date (such as modified or updated in a year); do not create date_range for years mentioned inside document content. "
                "When providing subqueries for a bridge or kinship question, include one retrieval query per hop "
                "(for example the intermediate entity relation and the final relation); for kinship questions consider both parental lines. "
                "Use META only for pure greetings, thanks, acknowledgements, or explicit questions about the app itself or which folders are connected. "
                "Never use META for a request about document content, facts, drafting, summarizing, analysis, or anything that should be answered from documents. "
                "Every non-META request must be answered only from local document evidence or refused; there is no general-knowledge answer path. "
                "Use DIRECT_LOOKUP for questions or requests that should be searched in the connected files, including drafting or summarizing requests that need source evidence. "
                "Use TABULAR_ANALYTICS for totals, counts, averages, percentages, ratios, comparisons, filters, or any calculation over spreadsheets/jsonl/tables, especially when numbers are present. "
                "Use MULTIHOP_REASONING for comparisons, contradiction checks, timelines, cross-doc synthesis, and bridge questions that require resolving an intermediate entity or relationship across two or more documents (for example, 'Which organization operates the facility owned by X?', 'Which company owns the supplier of Y?', 'Who is the advisor to the director of Z?'). "
                "Set domain to the subject area of the question and its likely source documents: "
                "legal_compliance for contracts, clauses, policies, liability, and legal terms; "
                "healthcare for medical records, clinical notes, medications, diagnoses, and providers; "
                "government_compliance for regulations, statutes, permits with policy obligations, and government rules; "
                "accounting_finance for invoices, ledgers, budgets, revenue, expenses, and spreadsheet totals; "
                "real_estate_trades for leases, properties, inspections, permits, and job costs; "
                "general_business for emails, general business documents, or when the subject is unclear."
            ),
        }
        user = {"role": "user", "content": f"Query: {query}\nJSON:"}
        try:
            resp = await self.llm.chat_completion(messages=[prompt, user], temperature=0.0, max_tokens=260, enable_thinking=False)
            obj = _extract_json_object(resp.content) or {}
            raw_intent = str(obj.get("intent", "")).upper().strip()
            # Legacy labels must never re-open a general-answer path.
            if raw_intent == "CONVERSATIONAL":
                raw_intent = "DIRECT_LOOKUP"
            intent = raw_intent
            if intent not in INTENTS:
                raise ValueError("bad intent")
            raw_domain = str(obj.get("domain") or "").strip().lower()
            if raw_domain == "other":
                raw_domain = "general_business"
            domain_hint = raw_domain if raw_domain in DOMAIN_HINTS else (heur.domain_hint if heur else "general_business")
            filters = obj.get("filters") if isinstance(obj.get("filters"), dict) else {}
            folder_filter = filters.get("folder")
            if isinstance(folder_filter, str) and folder_filter.strip().lower() in {"", "all", "any", "every", "*"}:
                filters.pop("folder", None)
            if "date_range" in filters and not isinstance(filters.get("date_range"), dict):
                from backend.rag.retriever import parse_date_range

                start, end = parse_date_range(filters.get("date_range"))
                if start or end:
                    filters["date_range"] = {k: v for k, v in (("start", start), ("end", end)) if v}
                else:
                    filters.pop("date_range", None)
            file_type_filter = filters.get("file_type")
            if file_type_filter is not None:
                from backend.ingestion.filters import ALLOWED_EXTENSIONS

                allowed_types = {str(ext).lower().lstrip(".") for ext in ALLOWED_EXTENSIONS} | {"jsonl", "ndjson"}
                normalized_type = str(file_type_filter).strip().lower().lstrip(".")
                if normalized_type in allowed_types:
                    filters["file_type"] = normalized_type
                else:
                    filters.pop("file_type", None)
            subqueries = _coerce_subqueries(obj.get("subqueries"))[:4]
            decision = _with_thinking_level(RouteDecision(
                intent=intent,
                thinking_enabled=False,
                filters=filters,
                reason=str(obj.get("reason") or "llm classification"),
                subqueries=subqueries,
                domain_hint=domain_hint,
                meta_kind=(heur.meta_kind if heur and intent == "META" else ""),
                route_source="llm",
            ), query)
            explicit_table_cue = bool(re.search(r"\b(?:spreadsheet|xlsx|csv|tsv|sheet|table|column|row|dataset)\b", query.lower()))
            if is_definitional_question(query) and not explicit_table_cue and intent == "TABULAR_ANALYTICS":
                decision.intent = "DIRECT_LOOKUP"
                decision.reason = "definitional question override"
                decision.route_source = "definitional_rule"
                decision = _with_thinking_level(decision, query)
            if heur is not None:
                heur.domain_hint = domain_hint
            if heur and heur.intent == "META":
                return heur
            if intent == "META":
                return heur or _with_thinking_level(RouteDecision(
                    intent="DIRECT_LOOKUP",
                    thinking_enabled=False,
                    filters=filters,
                    reason="llm meta rejected; grounded lookup fallback",
                    domain_hint=domain_hint,
                    route_source="llm",
                ), query)
            if heur and heur.intent == "MULTIHOP_REASONING" and heur.reason == "heuristic: multihop bridge" and intent != "MULTIHOP_REASONING":
                return heur
            if heur and heur.intent == "TABULAR_ANALYTICS" and intent != "TABULAR_ANALYTICS":
                return heur
            if heur and heur.intent == "DIRECT_LOOKUP" and intent == "TABULAR_ANALYTICS":
                ql = query.lower()
                if not re.search(r"\b(total|sum|average|avg|count|how many|top\s+\d+|group by|max|min|trend|monthly|quarterly|percent\w*|ratio|proportion|fraction|rate|spreadsheet|xlsx|csv|jsonl|sheet|table|sql)\b", ql):
                    return heur
            return decision
        except Exception:
            return heur or _with_thinking_level(RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, reason="fallback after llm error", route_source="fallback"), query)
