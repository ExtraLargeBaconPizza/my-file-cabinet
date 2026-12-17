from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from backend.rag.llm_client import LlamaCppClient


@dataclass
class RouteDecision:
    intent: str
    thinking_enabled: bool
    filters: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    subqueries: list[str] = field(default_factory=list)


INTENTS = {"CONVERSATIONAL", "DIRECT_LOOKUP", "MULTIHOP_REASONING", "TABULAR_ANALYTICS"}


def _heuristic_route(query: str) -> RouteDecision | None:
    q = query.strip()
    ql = q.lower()
    filters: dict[str, Any] = {}
    mtype = re.search(r"\b(pdf|docx|xlsx|csv|jsonl|json|email|eml|msg|image|png|jpg)\b", ql)
    if mtype:
        t = mtype.group(1)
        filters["file_type"] = {"image": "png", "email": "eml"}.get(t, t)
    mfolder = re.search(r"\b(?:in|from)\s+([A-Za-z0-9_\-\\/: ]{3,60})\s+folder\b", q)
    if mfolder:
        filters["folder"] = mfolder.group(1).strip().strip('"\'')
    myear = re.search(r"\b(20\d{2})\b", ql)
    if myear:
        y = int(myear.group(1))
        filters["date_range"] = {"start": f"{y}-01-01", "end": f"{y}-12-31"}

    if re.match(r"^(hi|hello|hey|thanks|thank you|ok|okay|cool|great|ping|yo)\b", ql) or                re.fullmatch(r"(hi|hello|hey|thanks|thank you|ok|okay|cool|great|test|testing|ping|yo|you there|are you there|how are you( doing)?|how's it going|what's up|good morning|good afternoon|good evening|good night|nice|perfect|awesome|got it|makes sense|understood|bye|goodbye)[\s!.,?]*", ql) or                (re.search(r"\b(summarize that|rewrite that|make it shorter|bullet points)\b", ql) and len(ql.split()) < 10):
        return RouteDecision(intent="CONVERSATIONAL", thinking_enabled=False, filters=filters, reason="heuristic: conversational")

    if re.search(r"\b(folders?|files?|documents?|sources?)\b.*\b(access|have|connected|indexed|watched|available|searching|searchable)\b", ql) or                re.search(r"\b(what can you do|who are you|what are you|how do you work|what folders|what files|what documents|connected folders|watched folders|your capabilities)\b", ql):
        return RouteDecision(intent="CONVERSATIONAL", thinking_enabled=False, filters={}, reason="heuristic: app/meta question")

    looks_like_request = bool(
        "?" in q
        or re.match(
            r"^(what|what's|who|when|where|why|how|which|can|could|would|should|do|does|did|is|are|was|were|will|have|has|had|tell|explain|describe|summarize|summary|find|show|look|list|give|compare|contrast|check|locate|search|walk|please|total|sum|average|avg|count|top|group|max|min|trend|monthly|quarterly)\b",
            ql,
        )
    )
    if not looks_like_request:
        return RouteDecision(intent="CONVERSATIONAL", thinking_enabled=False, filters=filters, reason="heuristic: not a question")

    if re.search(r"\b(tell me about|explain|describe|summarize|summary of|overview of|walk me through|what does .* say|what was covered|covered in)\b", ql):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters=filters, reason="heuristic: direct lookup")

    if (re.search(r"\b(total|sum|average|avg|count|how many|top\s+\d+|group by|max|min|trend|monthly|quarterly)\b", ql) and        re.search(r"\b(sheet|spreadsheet|xlsx|csv|jsonl|ledger|invoice|table|rows?|columns?)\b", ql)) or        re.search(r"\b(total|sum|average|avg|count|how many)\b.*\b(by|per)\b", ql) or        (re.search(r"\b(total|sum|average|avg|count|how many)\b", ql) and re.search(r"\b(spreadsheet|xlsx|csv|jsonl|ledger|table)\b", ql)):
        return RouteDecision(intent="TABULAR_ANALYTICS", thinking_enabled=True, filters=filters, reason="heuristic: tabular analytics")

    if re.search(r"\b(compare|contrast|difference|differences|discrepanc|contradict|timeline|across|between .* and .*|reconcile|which .* but .*|summarize .* across)\b", ql):
        return RouteDecision(intent="MULTIHOP_REASONING", thinking_enabled=True, filters=filters, reason="heuristic: multihop reasoning")

    if re.search(r"\b(what is|what's|when is|when did|who is|where is|find|show me|look up|policy for|amount for|date of)\b", ql):
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters=filters, reason="heuristic: direct lookup")
    if len(ql.split()) <= 14:
        return RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, filters=filters, reason="heuristic: short lookup")
    return None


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


class IntentRouter:
    def __init__(self, llm_client: LlamaCppClient | None = None):
        self.llm = llm_client

    async def route(self, query: str, *, use_llm: bool = True) -> RouteDecision:
        heur = _heuristic_route(query)
        if heur and (not use_llm or self.llm is None):
            return heur
        if not use_llm or self.llm is None:
            return heur or RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, reason="default fallback")

        prompt = {
            "role": "system",
            "content": (
                "Classify the user query for a local RAG system. Return JSON only with keys: "
                "intent (CONVERSATIONAL|DIRECT_LOOKUP|MULTIHOP_REASONING|TABULAR_ANALYTICS), "
                "filters (object with optional folder,date_range,file_type,entity_names), "
                "subqueries (array of strings), reason (short). "
                "Use CONVERSATIONAL for greetings, thanks, small talk, app/meta questions, or any message that is not asking a question or requesting information from documents. "
                "Use DIRECT_LOOKUP only when the user is asking a question or requesting information that should be searched in local documents. "
                "Use TABULAR_ANALYTICS for totals/counts/averages/filters over spreadsheets/jsonl/tables. "
                "Use MULTIHOP_REASONING for comparisons, contradiction checks, timelines, cross-doc synthesis."
            ),
        }
        user = {"role": "user", "content": f"Query: {query}\nJSON:"}
        try:
            resp = await self.llm.chat_completion(messages=[prompt, user], temperature=0.0, max_tokens=220, enable_thinking=False)
            obj = _extract_json_object(resp.content) or {}
            intent = str(obj.get("intent", "")).upper().strip()
            if intent not in INTENTS:
                raise ValueError("bad intent")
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
            subqueries = obj.get("subqueries") if isinstance(obj.get("subqueries"), list) else []
            decision = RouteDecision(
                intent=intent,
                thinking_enabled=(intent in {"MULTIHOP_REASONING", "TABULAR_ANALYTICS"}),
                filters=filters,
                reason=str(obj.get("reason") or "llm classification"),
                subqueries=[str(s) for s in subqueries[:4] if str(s).strip()],
            )
            if heur and heur.intent == "CONVERSATIONAL":
                return heur
            if heur and heur.intent == "TABULAR_ANALYTICS" and intent != "TABULAR_ANALYTICS":
                return heur
            if heur and heur.intent == "DIRECT_LOOKUP" and heur.reason == "heuristic: direct lookup" and intent == "CONVERSATIONAL":
                return heur
            if heur and heur.intent == "DIRECT_LOOKUP" and intent == "TABULAR_ANALYTICS":
                ql = query.lower()
                if not re.search(r"\b(total|sum|average|avg|count|how many|top\s+\d+|group by|max|min|trend|monthly|quarterly|spreadsheet|xlsx|csv|jsonl|sheet|table|sql)\b", ql):
                    return heur
            return decision
        except Exception:
            return heur or RouteDecision(intent="DIRECT_LOOKUP", thinking_enabled=False, reason="fallback after llm error")
