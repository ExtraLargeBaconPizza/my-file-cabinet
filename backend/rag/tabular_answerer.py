from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from backend.rag.column_resolver import column_metric_candidates, column_metric_hints, metric_column_consistency_issue
from backend.rag.entity_resolver import build_entity_hints
from backend.rag.events import RagEvent
from backend.rag.grounding import compute_answer_confidence
from backend.rag.prompts import build_system_prompt
from backend.rag.sql_plan import (
    PLAN_SYSTEM_PROMPT,
    build_plan_user_prompt,
    extract_plan_json,
    render_sql_plan,
)
from backend.rag.sql_prompt import build_sql_user_prompt
from backend.rag.sql_tool import (
    SQL_SYSTEM_PROMPT,
    DuckDBSQLTool,
    calculation_guidance,
    classify_result_problem,
    dedupe_result_rows,
    identifier_only_sql,
    question_expects_multiple_values,
    relationships_prompt,
    resolved_hint_tables,
    resolved_hint_values,
    sql_measure_hint_issue,
    sql_required_value_issue,
    sql_resolved_value_issue,
    sql_semantic_issue,
    validate_read_only_sql,
)
from backend.rag.tabular_cleanup import cleanup_sql_answer, format_sql_result
from backend.rag.tabular_planner import (
    _FILTER_STOPWORDS,
    _SCHEMA_GENERIC_TOKENS,
    _SCHEMA_META_STOPTOKENS,
    _apply_card_scope,
    _card_record_details,
    _card_year_tokens,
    _distinctive_schema_tokens,
    _has_tabular_cue,
    _is_analytical_question,
    _is_extracted_card,
    _identity_text,
    _query_identifiers,
    _query_tokens,
    _references_table_identity,
    _table_sample_tokens,
    _tabular_card_score,
    _year_tokens,
    find_schema_cards,
    list_indexed_table_cards,
    match_indexed_tabular_tables,
    select_tabular_schema_cards,
)


def _disambiguation_tokens(query: str) -> list[tuple[str, float]]:
    q = str(query or "")
    out: dict[str, float] = {}
    for group in re.findall(r'"([^"]+)"|\'([^\']+)\'', q):
        phrase = (group[0] or group[1] or "").strip().lower()
        if 4 <= len(phrase) <= 120:
            out[phrase] = 4.0
    # Capitalized multi-word sequences provide a stronger signal than single
    # common words (for example "Park Hill Avenue" as a complete phrase).
    for match in re.finditer(
        r"\b[A-Z][A-Za-z0-9'_-]*(?:\s+[A-Z][A-Za-z0-9'_-]*)+\b",
        q,
    ):
        phrase = match.group(0).strip().lower()
        if 4 <= len(phrase) <= 120:
            out[phrase] = max(out.get(phrase, 0.0), 2.0)
    skip = _FILTER_STOPWORDS | {
        "clinical", "patient", "patients", "record", "records", "table", "tables",
        "total", "count", "date", "most", "recent", "latest", "earliest", "what",
        "which", "many", "from", "with", "have", "were", "their", "there", "about",
        "between", "during", "value", "values", "number", "percent", "average",
    }
    for token in re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.-]{2,}", q):
        low = token.lower().strip("._-")
        if len(low) < 4 or low in skip:
            continue
        if re.fullmatch(r"\d{4}", low) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", low):
            continue
        has_digit = any(ch.isdigit() for ch in low)
        internal_caps = any(ch.isupper() for ch in token[1:]) and not token.isupper()
        if has_digit:
            out[low] = max(out.get(low, 0.0), 3.0)
        elif internal_caps:
            out[low] = max(out.get(low, 0.0), 1.5)
    ranked = sorted(out.items(), key=lambda item: item[1], reverse=True)
    return ranked[:12]


def _has_resolved_entity_hints(entity_hints: str) -> bool:
    text = str(entity_hints or "")
    return "- Mention " in text and "No stored value or column match" not in text


def _resolved_result_problem(problem: str, entity_hints: str, *, sql: str = "") -> str:
    if problem != "zero_result" or not _has_resolved_entity_hints(entity_hints):
        return problem
    if sql:
        hint_tables = {table.lower() for table in resolved_hint_tables(entity_hints)}
        scrubbed = _strip_sql_literals(sql)
        referenced = {
            match.group(1).lower()
            for match in re.finditer(r"\b(?:from|join)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?", scrubbed, re.IGNORECASE)
        }
        if hint_tables and not (hint_tables & referenced):
            return problem
    return "zero_result_with_resolved_matches"


def _strip_sql_literals(sql: str) -> str:
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        if sql[i] == "'":
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        out.append(sql[i])
        i += 1
    return "".join(out)


def _check_sql_preflight(
    tool: DuckDBSQLTool,
    sql_text: str,
    *,
    message: str,
    entity_hints: str,
    allowed_tables: set[str],
    schema_cards: list[dict[str, Any]] | None = None,
    focus_tables: list[str] | tuple[str, ...] | set[str] = (),
    required_filters: list[dict[str, Any]] | None = None,
):
    validation = validate_read_only_sql(sql_text, allowed_tables=allowed_tables)
    if not validation.ok:
        return validation, validation.reason
    issue = (
        sql_semantic_issue(validation.normalized_sql, message)
        or sql_resolved_value_issue(validation.normalized_sql, entity_hints, question=message)
    )
    if issue:
        return validation, issue
    required_issue = sql_required_value_issue(validation.normalized_sql, required_filters)
    if required_issue:
        return validation, required_issue
    measure_issue = sql_measure_hint_issue(validation.normalized_sql, entity_hints)
    if measure_issue:
        return validation, measure_issue
    if schema_cards:
        metric_issue = metric_column_consistency_issue(
            validation.normalized_sql,
            message,
            schema_cards,
            focus_tables=focus_tables,
        )
        if metric_issue:
            return validation, metric_issue
    explain = tool.explain_read_only(validation.normalized_sql, allowed_tables=allowed_tables)
    if not explain.get("ok"):
        return validation, f"DuckDB could not plan the query: {explain.get('error') or 'unknown error'}"
    if (
        explain.get("suspicious_cross_product")
        and not re.search(r"\b(?:cross\s+join|cartesian)\b", str(message or ""), re.IGNORECASE)
        and not re.search(r"\bcross\s+join\b", validation.normalized_sql, re.IGNORECASE)
    ):
        return (
            validation,
            "query plan contains a CROSS_PRODUCT; use explicit JOIN ... ON keys unless a cross join is intended",
        )
    return validation, ""


_PART_DEPENDENCY_RE = re.compile(
    r"\b(?:its|it|the same|that one|that value|that row|that entity|that procedure|"
    r"that medication|that patient|that condition|that encounter|those|these|former|latter|"
    r"above|previous result|resulting)\b",
    re.IGNORECASE,
)


def _compound_part_depends_on_previous(part: str, index: int) -> bool:
    if index <= 0:
        return False
    return bool(_PART_DEPENDENCY_RE.search(str(part or "")))


def _focus_tables_from_hints(entity_hints: str) -> list[str]:
    tables: list[str] = []
    for line in str(entity_hints or "").splitlines():
        match = re.match(r"\s*-\s*Mention\s+.*?\s+in\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", line)
        if match and match.group(1) not in tables:
            tables.append(match.group(1))
    return tables


def _previous_result_context(columns: list[str], row: dict[str, Any]) -> tuple[list[str], list[str]]:
    values: list[str] = []
    lines: list[str] = []
    for column in columns:
        value = row.get(column)
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        lines.append(f"- Previous step result: {column} = {text!r}")
        if isinstance(value, str) and len(text) >= 2:
            values.append(text)
    return values, lines


_COMPOUND_SPLIT_RE = re.compile(
    r"(?P<sep>,\s*and\s+|;\s*|\s+and\s+)"
    r"(?=(?:how many|how much|what|which|who|when|where|count|total|average|sum|"
    r"give|list|provide|calculate|determine)\b)",
    re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(
    r"^(?P<prefix>(?:among|for|of|in|across)\b[^,?]{2,220},\s*)(?P<rest>.+)$",
    re.IGNORECASE,
)


def _split_compound_question(question: str) -> list[str]:
    """Split an explicitly prefixed multi-ask question into standalone parts."""
    text = re.sub(r"\s+", " ", str(question or "")).strip()
    if len(re.findall(r"[a-z0-9]+", text.lower())) < 12:
        return []
    prefix_match = _QUESTION_PREFIX_RE.match(text)
    if not prefix_match:
        return []
    prefix = prefix_match.group("prefix").strip()
    rest = prefix_match.group("rest").strip()
    matches = list(_COMPOUND_SPLIT_RE.finditer(rest))
    if not matches:
        return []
    segments: list[str] = []
    start = 0
    for match in matches[:2]:
        segment = rest[start:match.start()].strip(" ,;")
        if segment:
            segments.append(segment)
        start = match.end()
    tail = rest[start:].strip(" ,;")
    if tail:
        segments.append(tail)
    if len(segments) < 2:
        return []
    parts: list[str] = []
    for index, segment in enumerate(segments):
        if index == 0 or not re.match(r"^(?:among|for|of|in|across)\b", segment, re.IGNORECASE):
            segment = f"{prefix} {segment}"
        parts.append(segment)
    normalized: list[str] = []
    seen: set[str] = set()
    for part in parts:
        clean = part.strip().rstrip("?").strip()
        if len(re.findall(r"[a-z0-9]+", clean.lower())) < 4:
            return []
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(f"{clean}?")
    if len(normalized) < 2:
        return []
    return normalized[:3]


def _plan_satisfies_required_filters(
    plan: dict[str, Any],
    required_filters: list[dict[str, Any]] | None,
) -> bool:
    if not required_filters:
        return True
    entries: list[dict[str, Any]] = []
    for key in ("filters",):
        if isinstance(plan.get(key), list):
            entries.extend(entry for entry in plan[key] if isinstance(entry, dict))
    for aggregate in plan.get("aggregates") or []:
        if isinstance(aggregate, dict) and isinstance(aggregate.get("filters"), list):
            entries.extend(entry for entry in aggregate["filters"] if isinstance(entry, dict))
    for section_name in ("cohort", "measurement"):
        section = plan.get(section_name)
        if isinstance(section, dict) and isinstance(section.get("filters"), list):
            entries.extend(entry for entry in section["filters"] if isinstance(entry, dict))
    for requirement in required_filters:
        table = str(requirement.get("table") or "").strip().lower()
        column = str(requirement.get("column") or "").strip().lower()
        allowed = {
            str(value).strip().lower()
            for value in (requirement.get("values") or [])
            if str(value).strip()
        }
        if not table or not column or not allowed:
            continue
        matched = False
        for entry in entries:
            entry_table = str(entry.get("table") or "").strip().lower()
            entry_column = str(entry.get("column") or "").strip().lower()
            if entry_table != table or entry_column != column:
                continue
            raw_value = entry.get("value")
            values = raw_value if isinstance(raw_value, list) else [raw_value]
            if any(str(value).strip().lower() in allowed for value in values if value is not None):
                matched = True
                break
        if not matched:
            return False
    return True


def _plan_filter_entries(plan: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(plan.get("filters"), list):
        entries.extend(entry for entry in plan["filters"] if isinstance(entry, dict))
    for key in ("aggregates",):
        for item in plan.get(key) or []:
            if isinstance(item, dict) and isinstance(item.get("filters"), list):
                entries.extend(entry for entry in item["filters"] if isinstance(entry, dict))
    for section_name in ("cohort", "measurement"):
        section = plan.get(section_name)
        if isinstance(section, dict) and isinstance(section.get("filters"), list):
            entries.extend(entry for entry in section["filters"] if isinstance(entry, dict))
    return entries


def _plan_respects_question_filters(plan: dict[str, Any], question: str) -> bool:
    q = str(question or "")
    entries = _plan_filter_entries(plan)
    values: list[str] = []
    for entry in entries:
        raw = entry.get("value")
        items = raw if isinstance(raw, list) else [raw]
        values.extend(str(item) for item in items if item is not None)
    lowered_values = [value.lower() for value in values]
    for match in re.finditer(r'"([^"]{2,120})"|\'([^\']{2,120})\'', q):
        literal = (match.group(1) or match.group(2) or "").strip().lower()
        if literal and not any(literal in value for value in lowered_values):
            return False
    active_stop = bool(
        re.search(r"\b(?:active|current)\b", q, re.IGNORECASE)
        and re.search(
            r"\b(?:conditions?|medications?|care\s?plans?|prescriptions?|diagnos(?:is|es))\b",
            q,
            re.IGNORECASE,
        )
    ) or bool(re.search(r"\bno\s+stop\b", q, re.IGNORECASE))
    if active_stop:
        stop_columns = {"stop", "stop_date", "stop_time", "end", "end_date", "end_time", "closed", "closed_date", "ended"}
        has_stop_null = False
        for entry in entries:
            column = str(entry.get("column") or "").strip().lower()
            if column not in stop_columns:
                continue
            op = str(entry.get("op") or "").strip().lower()
            value = entry.get("value")
            if op in {"is_null", "is_not_null"} or value in {"", None}:
                has_stop_null = True
                break
        if not has_stop_null:
            return False
    return True


def _plan_column_pairs(plan: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for key in ("filters", "group_by", "aggregates", "select"):
        entries = plan.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            table = entry.get("table")
            column = entry.get("column")
            if table and column:
                pairs.add((str(table).strip().lower(), str(column).strip().lower()))
    joins = plan.get("joins")
    if isinstance(joins, list):
        for entry in joins:
            if not isinstance(entry, dict):
                continue
            for table_key, column_key in (("left_table", "left_column"), ("right_table", "right_column")):
                table = entry.get(table_key)
                column = entry.get(column_key)
                if table and column:
                    pairs.add((str(table).strip().lower(), str(column).strip().lower()))
    return pairs


async def _try_plan_sql(
    svc,
    tool: DuckDBSQLTool,
    *,
    question: str,
    schema_cards: list[dict[str, Any]],
    entity_hints: str,
    guidance: str,
    n_ctx: int,
    max_tokens: int,
    allowed_tables: set[str],
    cancel_check: Callable[[], bool],
    focus_tables: list[str] | tuple[str, ...] | set[str] = (),
    required_filters: list[dict[str, Any]] | None = None,
) -> str:
    if not svc.llm.enabled or not schema_cards:
        return ""
    prompt = build_plan_user_prompt(
        question=question,
        schema_cards=schema_cards,
        entity_hints=entity_hints,
        guidance=guidance,
        n_ctx=n_ctx,
        max_tokens=min(700, max(320, int(max_tokens // 2))),
    )
    try:
        resp = await svc.llm.chat_completion(
            messages=[
                {"role": "system", "content": PLAN_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=min(700, max(320, int(max_tokens // 2))),
            enable_thinking=False,
        )
    except Exception:
        return ""
    if cancel_check():
        return ""
    plan = extract_plan_json(str(getattr(resp, "content", "") or ""))
    if not plan or plan.get("supported") is False:
        return ""
    sql, error = render_sql_plan(plan, schema_cards)
    if error or not sql:
        return ""
    if not _plan_satisfies_required_filters(plan, required_filters):
        return ""
    if not _plan_respects_question_filters(plan, question):
        return ""
    if (
        re.search(r"\b(?:calendar\s+)?year\b", question, re.IGNORECASE)
        and str(plan.get("mode") or "").lower() == "aggregate"
        and isinstance(plan.get("group_by"), list)
        and plan.get("group_by")
    ):
        date_columns = {"start", "stop", "date", "time", "timestamp", "start_date", "end_date", "created_at"}
        for entry in plan["group_by"]:
            if not isinstance(entry, dict):
                continue
            column = str(entry.get("column") or "").strip().lower()
            if column in date_columns and not entry.get("date_part"):
                return ""
    if (
        str(plan.get("mode") or "").lower() == "aggregate"
        and isinstance(plan.get("joins"), list)
        and plan.get("joins")
        and re.search(r"\b(?:diagnosed\s+with|prescribed)\b", question, re.IGNORECASE)
    ):
        functions = {
            str(entry.get("function") or "").lower()
            for entry in (plan.get("aggregates") or [])
            if isinstance(entry, dict)
        }
        if functions & {"avg", "sum"}:
            return ""
    if str(plan.get("mode") or "").lower() == "aggregate" and question_expects_multiple_values(question):
        group_by = plan.get("group_by")
        aggregates = plan.get("aggregates")
        if not isinstance(group_by, list) or not group_by:
            if not isinstance(aggregates, list) or len(aggregates) < 2:
                return ""
    if str(plan.get("mode") or "").lower() != "temporal_baseline":
        candidates = column_metric_candidates(question, schema_cards, focus_tables=focus_tables)
        strong = [
            item for item in candidates
            if item.get("exact")
            and item.get("metric_relevant")
            and (item.get("focus") or item.get("table_relevant"))
            and float(item.get("score") or 0.0) >= 12.0
        ]
        if strong:
            top_score = max(float(item["score"]) for item in strong)
            strong = [
                item for item in strong
                if float(item["score"]) >= max(12.0, top_score * 0.85)
            ]
            strong_pairs = {
                (str(item["table"]).lower(), str(item["column"]).lower()) for item in strong
            }
            plan_pairs = _plan_column_pairs(plan)
            if plan_pairs and not (plan_pairs & strong_pairs):
                return ""
    validation, issue = await asyncio.to_thread(
        _check_sql_preflight,
        tool,
        sql,
        message=question,
        entity_hints=entity_hints,
        allowed_tables=allowed_tables,
        schema_cards=schema_cards,
        focus_tables=focus_tables,
        required_filters=required_filters,
    )
    if issue or not validation.ok:
        return ""
    return validation.normalized_sql


async def _run_sql_part(
    svc,
    tool: DuckDBSQLTool,
    *,
    question: str,
    dataset_root: str,
    schema_cards: list[dict[str, Any]],
    rel_text: str,
    guidance: str,
    entity_hints: str,
    allowed_tables: set[str],
    n_ctx: int,
    sql_max_tokens: int,
    deep: bool,
    cancel_check: Callable[[], bool],
    focus_tables: list[str] | tuple[str, ...] | set[str] = (),
    required_filters: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    events: list[RagEvent] = []

    def prompt(extra_tail: str = "") -> str:
        return build_sql_user_prompt(
            message=question,
            dataset_root=dataset_root,
            schema_cards=schema_cards,
            rel_text=rel_text,
            entity_hints=entity_hints,
            guidance=guidance,
            n_ctx=n_ctx,
            max_tokens=sql_max_tokens,
            extra_tail=extra_tail,
        )

    async def complete(extra_tail: str = "") -> str:
        resp = await svc.llm.chat_completion(
            messages=[
                {"role": "system", "content": SQL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt(extra_tail)},
            ],
            temperature=0.0,
            max_tokens=sql_max_tokens,
            enable_thinking=deep,
        )
        return str(getattr(resp, "content", "") or "").strip()

    def attempt_event(*, stage: str, sql: str, problem: str, result: dict[str, Any] | None = None, error: str = "", attempt: int = 1) -> RagEvent:
        return RagEvent("sql_attempt", {
            "attempt": attempt,
            "stage": stage,
            "sql": sql,
            "problem": problem,
            "columns": list((result or {}).get("columns") or []),
            "rows": list((result or {}).get("rows") or [])[:5],
            "error": error,
        })

    planned_sql = await _try_plan_sql(
        svc,
        tool,
        question=question,
        schema_cards=schema_cards,
        entity_hints=entity_hints,
        guidance=guidance,
        n_ctx=n_ctx,
        max_tokens=sql_max_tokens,
        allowed_tables=allowed_tables,
        cancel_check=cancel_check,
        focus_tables=focus_tables,
        required_filters=required_filters,
    )
    if planned_sql:
        raw = planned_sql
    else:
        try:
            raw = await complete(
                "\n\nThis is one independent part of a compound question. Return one SQL query that "
                "answers only this part with clear result column aliases."
            )
        except Exception:
            return {"result": None, "sql": "", "reason": "sql_generation_failed", "events": events}
    if cancel_check():
        return {"result": None, "sql": "", "reason": "cancelled", "events": events}
    if _is_no_match_response(raw):
        events.append(attempt_event(stage="no_match", sql=raw, problem="no_match", attempt=0))
        return {"result": None, "sql": raw, "reason": "no_match", "events": events}
    sql_text = _extract_sql_from_text(raw)
    validation, issue = await asyncio.to_thread(
        _check_sql_preflight,
        tool,
        sql_text,
        message=question,
        entity_hints=entity_hints,
        allowed_tables=allowed_tables,
        schema_cards=schema_cards,
        focus_tables=focus_tables,
        required_filters=required_filters,
    )
    if issue and svc.llm.enabled and not cancel_check():
        events.append(attempt_event(stage="preflight", sql=sql_text, problem=issue, attempt=0))
        try:
            repaired_raw = await complete(
                f"\n\nThis is one independent part of a compound question. Return one SQL query that "
                "answers only this part. Previous SQL:\n" + sql_text
                + f"\n\nIssue with previous SQL: {issue}\nReturn corrected SQL only, or NO_MATCH if no table fits."
            )
        except Exception:
            repaired_raw = ""
        if cancel_check():
            return {"result": None, "sql": sql_text, "reason": "cancelled", "events": events}
        if _is_no_match_response(repaired_raw):
            events.append(attempt_event(stage="preflight_repair", sql=repaired_raw, problem="no_match", attempt=0))
            return {"result": None, "sql": repaired_raw, "reason": "no_match", "events": events}
        if repaired_raw:
            sql_text = _extract_sql_from_text(repaired_raw)
            validation, issue = await asyncio.to_thread(
                _check_sql_preflight,
                tool,
                sql_text,
                message=question,
                entity_hints=entity_hints,
                allowed_tables=allowed_tables,
            )
            if issue:
                events.append(attempt_event(stage="preflight_repair", sql=sql_text, problem=issue, attempt=0))
    if issue:
        return {"result": None, "sql": sql_text, "reason": "invalid_sql", "events": events}
    sql = validation.normalized_sql
    if cancel_check():
        return {"result": None, "sql": sql, "reason": "cancelled", "events": events}
    result: dict[str, Any] | None = None
    exec_error = ""
    try:
        result = await asyncio.to_thread(tool.execute_read_only, sql, allowed_tables=allowed_tables)
    except Exception as exc:
        exec_error = str(exc)
    problem = "" if result is None else classify_result_problem(result, question)
    problem = _resolved_result_problem(problem, entity_hints, sql=sql)
    if result is None:
        problem = "execution_error"
    events.append(attempt_event(stage="execute", sql=sql, problem=problem, result=result, error=exec_error))
    if problem and problem != "zero_result" and svc.llm.enabled and not cancel_check():
        diagnostics = ""
        try:
            diagnostics = await asyncio.to_thread(
                tool.diagnose_result,
                sql,
                schema_cards,
                result=result,
                allowed_tables=allowed_tables,
            )
        except Exception:
            diagnostics = ""
        if diagnostics:
            events.append(RagEvent("sql_diagnostics", {"attempt": 1, "diagnostics": diagnostics}))
        detail = f"execution error: {exec_error}" if problem == "execution_error" else problem
        try:
            fixed_raw = await complete(
                f"\n\nThis is one independent part of a compound question. Return one SQL query that answers only this part. "
                f"Previous SQL:\n{sql}\n\nProblem: {detail}\n"
                + (f"\nDiagnostics:\n{diagnostics}\n" if diagnostics else "")
                + "\nReturn corrected SQL only, or NO_MATCH if no table fits. Keep exact resolved stored values."
            )
        except Exception:
            fixed_raw = ""
        if cancel_check():
            return {"result": None, "sql": sql, "reason": "cancelled", "events": events}
        if _is_no_match_response(fixed_raw):
            return {"result": None, "sql": fixed_raw, "reason": "no_match", "events": events}
        if fixed_raw:
            fixed_text = _extract_sql_from_text(fixed_raw)
            fixed_validation, fixed_issue = await asyncio.to_thread(
                _check_sql_preflight,
                tool,
                fixed_text,
                message=question,
                entity_hints=entity_hints,
                allowed_tables=allowed_tables,
                schema_cards=schema_cards,
                focus_tables=focus_tables,
                required_filters=required_filters,
            )
            if not fixed_issue:
                try:
                    fixed_result = await asyncio.to_thread(
                        tool.execute_read_only,
                        fixed_validation.normalized_sql,
                        allowed_tables=allowed_tables,
                    )
                    fixed_problem = _resolved_result_problem(
                        classify_result_problem(fixed_result, question),
                        entity_hints,
                        sql=fixed_validation.normalized_sql,
                    )
                    events.append(attempt_event(
                        stage="repair",
                        sql=fixed_validation.normalized_sql,
                        problem=fixed_problem,
                        result=fixed_result,
                        attempt=2,
                    ))
                    if fixed_problem in ("", "zero_result"):
                        result = fixed_result
                        sql = fixed_validation.normalized_sql
                        problem = fixed_problem
                except Exception as exc:
                    events.append(attempt_event(
                        stage="repair",
                        sql=fixed_validation.normalized_sql,
                        problem="execution_error",
                        error=str(exc),
                        attempt=2,
                    ))
            else:
                events.append(attempt_event(
                    stage="repair_preflight",
                    sql=fixed_text,
                    problem=fixed_issue,
                    attempt=2,
                ))
    if result is None or problem not in ("", "zero_result"):
        return {"result": result, "sql": sql, "reason": problem or "execution_failed", "events": events}
    return {"result": result, "sql": sql, "reason": "", "events": events}


async def _stream_tabular_result(
    svc,
    *,
    message: str,
    original_message: str,
    preset,
    schema_cards: list[dict[str, Any]],
    result: dict[str, Any],
    result_sql: str,
    selected_dataset_id: str,
    selected_dataset_label: str,
    session_id: int | None,
    cancel_check: Callable[[], bool],
    fallback_filters: dict[str, Any] | None = None,
    effort: str = "standard",
    fallback_resolved_kwarg: dict[str, Any] | None = None,
) -> AsyncIterator[RagEvent]:
    fallback_filters = dict(fallback_filters or {})
    fallback_resolved_kwarg = dict(fallback_resolved_kwarg or {})
    columns = list(result.get("columns") or [])
    rows = dedupe_result_rows(list(result.get("rows") or []))
    if not rows:
        strong_matches = []
        try:
            strong_matches = await asyncio.to_thread(
                match_indexed_tabular_tables,
                message,
                duckdb_path=svc.duckdb_path,
            )
        except Exception:
            strong_matches = []
        if not strong_matches:
            yield RagEvent("status", {"message": "No rows matched the selected table; searching local documents instead..."})
            async for ev in svc._stream_direct_lookup(
                original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check,
                thinking_level="off", effort=effort, **fallback_resolved_kwarg,
            ):
                yield ev
            return
    if rows and len(rows) == 1 and columns and all(
        str(rows[0].get(c) or "").strip().upper() == "NO_MATCH" for c in columns
    ):
        if _is_analytical_question(message):
            async for ev in svc._stream_tabular_unavailable(
                original_message, preset, session_id=session_id, reason="no_match"
            ):
                yield ev
            return
        yield RagEvent("status", {"message": "No matching table row found; searching local documents instead..."})
        async for ev in svc._stream_direct_lookup(
            original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check,
            thinking_level="off", effort=effort, **fallback_resolved_kwarg,
        ):
            yield ev
        return
    row_count = len(rows) if rows else int(result.get("row_count") or 0)
    yield RagEvent("sql", {"sql": result_sql})
    payload = {
        "sql": result_sql,
        "columns": columns,
        "rows": rows,
        "row_count": row_count,
        "truncated": bool(result.get("truncated")),
    }
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
        return
    yield RagEvent("sql_result", payload)
    referenced_cards = [
        c for c in schema_cards
        if c.get("table_name")
        and re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(str(c.get('table_name')))}(?![A-Za-z0-9_])",
            result_sql,
            re.IGNORECASE,
        )
    ] or schema_cards[:1]
    citations = [
        {
            "file_id": c["file_id"],
            "file_path": c["file_path"],
            "page_number": int(c.get("page_number") or 0),
            "chunk_id": f"schema:{c.get('table_name') or c.get('file_id')}",
            "section_header": c["section_header"],
            "snippet": c["text"][:220],
            "chunk_text": c["text"],
            "bbox_json": str(c.get("bbox_json") or "[]"),
            "score": 1.0,
        }
        for c in referenced_cards[:3]
    ]
    yield RagEvent("citations", {"citations": citations})
    cleanup_started = time.monotonic()
    answer = await cleanup_sql_answer(
        question=message,
        columns=columns,
        rows=rows,
        citations=citations,
        llm=svc.llm,
        cancel_check=cancel_check,
    )
    cleanup_seconds = round(time.monotonic() - cleanup_started, 4)
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
        return
    yield RagEvent("token", {"text": answer})
    if svc.verifier.mode != "off":
        yield RagEvent("verification", {
            "mode": svc.verifier.mode,
            "stage": "skipped",
            "verdict": "deterministic_sql",
            "escalated": False,
            "reasons": ["sql_result"],
            "llm_verdict": "",
            "supporting_chunk_ids": [],
        })
    yield RagEvent("confidence", compute_answer_confidence(
        route="sql",
        outcome=None,
        supporting_citations=len(citations),
        total_citations=len(citations),
        answer=answer,
        sql_rows=row_count,
        question=message,
    ))
    ctx = await svc.context_manager.build_prompt_messages(
        system_prompt=build_system_prompt(preset),
        user_message=original_message,
        session_id=session_id,
        n_ctx=svc._n_ctx(),
        evidence_hits=[],
    )
    await asyncio.to_thread(
        svc.context_manager.persist_turn,
        session_id=ctx.session_id,
        user_message=original_message,
        assistant_message=answer,
        citations=citations,
    )
    yield RagEvent("done", {
        "ok": True,
        "citations": citations,
        "sql": result_sql,
        "session_id": ctx.session_id,
        "dataset_id": selected_dataset_id,
        "dataset_label": selected_dataset_label,
        "cleanup_seconds": cleanup_seconds,
    })


def _phrase_present(haystack: str, phrase: str) -> bool:
    needle = str(phrase or "").strip().lower()
    if not needle or not haystack:
        return False
    return bool(re.search(
        rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])",
        haystack,
    ))


async def _dataset_evidence_scores(
    svc,
    message: str,
    preset,
    filters: dict[str, Any],
    candidate_roots: dict[str, str],
) -> dict[str, float]:
    token_weights: dict[str, float] = {
        str(token): float(weight) for token, weight in svc._disambiguation_tokens(message)
    }
    for token in _query_tokens(message):
        if token in token_weights or token in _SCHEMA_GENERIC_TOKENS or token in _SCHEMA_META_STOPTOKENS:
            continue
        if len(token) >= 4:
            token_weights[token] = 0.4
    tokens = list(token_weights.items())
    if not tokens or not candidate_roots:
        return {}
    try:
        result = await asyncio.to_thread(
            svc.retriever.retrieve,
            message,
            filters=filters,
            preset=preset,
            top_k=24,
            candidate_k=60,
        )
    except Exception:
        return {}
    normalized_roots = [
        (ds, str(root).replace("\\", "/").rstrip("/").lower())
        for ds, root in candidate_roots.items()
        if root
    ]
    scores: dict[str, float] = {}
    for hit in result.get("chunks", []) or []:
        file_path = str(getattr(hit, "file_path", "") or "")
        if not file_path:
            continue
        hit_path = file_path.replace("\\", "/").lower()
        matched_ds = None
        matched_len = -1
        for ds, root in normalized_roots:
            if hit_path == root or hit_path.startswith(root + "/"):
                if len(root) > matched_len:
                    matched_ds = ds
                    matched_len = len(root)
        if matched_ds is None:
            continue
        ds = matched_ds
        haystack = _identity_text(str(getattr(hit, "text", "") or "") + " " + file_path)
        matched = sum(
            weight for token, weight in tokens
            if svc._phrase_present(haystack, token)
        )
        if matched <= 0:
            continue
        rank_signal = 0.5 + max(0.0, min(1.0, float(getattr(hit, "rerank_score", 0.0) or 0.0)))
        scores[ds] = min(8.0, scores.get(ds, 0.0) + min(2.0, matched) * rank_signal)
    return scores


def _collection_mention_scores(
    query: str,
    groups: dict[str, list[dict[str, Any]]],
) -> dict[str, float]:
    from backend.storage.tabular_catalog import collection_label_tokens

    query_tokens = _query_tokens(query)
    query_words = set(re.findall(r"[a-z0-9]+", str(query or "").lower()))
    scores: dict[str, float] = {}
    for ds, cards in groups.items():
        score = 0.0
        labels = {str(c.get("dataset_label") or "") for c in cards if c.get("dataset_label")}
        for label in labels:
            score += 2.0 * len(collection_label_tokens(label) & query_words)
        best_table_hit = 0
        for card in cards:
            identity = " ".join([
                Path(str(card.get("file_path") or "")).stem,
                str(card.get("sheet_name") or ""),
            ])
            identity_tokens = _distinctive_schema_tokens(identity)
            overlap = len(query_tokens & identity_tokens)
            if _references_table_identity(query, card):
                score += 10.0
            elif overlap >= 2:
                best_table_hit = max(best_table_hit, overlap)
        score += min(4.0, float(best_table_hit))
        scores[ds] = score
    return scores


async def _resolve_tabular_scope(
    svc,
    message: str,
    preset,
    filters: dict[str, Any],
) -> dict[str, Any]:
    found = await asyncio.to_thread(
        find_schema_cards,
        message,
        duckdb_path=svc.duckdb_path,
        limit=24,
    )
    all_cards = await asyncio.to_thread(
        list_indexed_table_cards,
        duckdb_path=svc.duckdb_path,
        limit=2000,
        include_samples=True,
    )
    found_cards = list(found or [])
    catalog_matches_found = False
    if found_cards and all_cards:
        catalog_keys = {
            (str(c.get("dataset_id") or ""), str(c.get("table_name") or ""))
            for c in all_cards
        }
        catalog_matches_found = any(
            (str(c.get("dataset_id") or ""), str(c.get("table_name") or "")) in catalog_keys
            for c in found_cards
        )
    if found_cards and not catalog_matches_found:
        source_cards = found_cards
    else:
        source_cards = all_cards or found_cards
    scoped = _apply_card_scope(source_cards, filters=filters)
    if not scoped and isinstance(filters, dict) and any(
        key in filters for key in ("file_type", "folder", "date_range")
    ):
        relaxed_filters = {
            key: value
            for key, value in filters.items()
            if key not in {"file_type", "folder", "date_range"}
        }
        relaxed_scoped = _apply_card_scope(source_cards, filters=relaxed_filters)
        if relaxed_scoped:
            filters = relaxed_filters
            scoped = relaxed_scoped
    if not scoped:
        return {"cards": [], "dataset_root": None, "reason": "no_tables"}

    groups: dict[str, list[dict[str, Any]]] = {}
    for card in scoped:
        groups.setdefault(str(card.get("dataset_id") or ""), []).append(card)

    forced_dataset = str((filters or {}).get("dataset_id") or "")
    if forced_dataset:
        if forced_dataset in groups:
            selected = await asyncio.to_thread(
                select_tabular_schema_cards,
                message,
                schema_cards=found_cards,
                duckdb_path=svc.duckdb_path,
                limit=24,
                filters=filters,
                dataset_id=forced_dataset,
                use_provided_cards=bool(found_cards and not catalog_matches_found),
                loader=list_indexed_table_cards,
            )
            if selected:
                return {
                    "cards": selected,
                    "dataset_root": str(selected[0].get("dataset_root") or "") or None,
                    "reason": "explicit_dataset",
                }
        return {"cards": [], "dataset_root": None, "reason": "explicit_dataset_missing"}

    query_distinct = _distinctive_schema_tokens(message)
    card_scores_by_ds: dict[str, list[float]] = {}
    for card in scoped:
        ds = str(card.get("dataset_id") or "")
        identity = " ".join([
            Path(str(card.get("file_path") or "")).stem,
            str(card.get("sheet_name") or ""),
            str(card.get("table_name") or ""),
        ])
        id_tokens = _distinctive_schema_tokens(identity)
        columns = [str(x) for x in (card.get("column_names") or [])] + [
            str(x) for x in (card.get("column_headers") or [])
        ]
        col_tokens = _distinctive_schema_tokens(" ".join(columns))
        dist_score = 3 * len(query_distinct & id_tokens) + len(query_distinct & col_tokens)
        dist_score += 2 * min(4, len(query_distinct & _table_sample_tokens(card)))
        dist_score += 2 * min(4, len(_year_tokens(message) & _card_year_tokens(card)))
        if _references_table_identity(message, card):
            dist_score += 15
        broad_score = _tabular_card_score(message, card)
        record = _card_record_details(message, card)
        record_accepted = bool(
            record["identifiers"] and (record["meta_hits"] or record["col_hits"])
        )
        record_score = float(record["score"]) if record_accepted else 0.0
        rank_score = dist_score * 3.0 + broad_score + record_score * 2.0
        if rank_score > 0:
            card_scores_by_ds.setdefault(ds, []).append(rank_score)

    schema_scores: dict[str, float] = {}
    for ds, values in card_scores_by_ds.items():
        ordered = sorted(values, reverse=True)
        schema_scores[ds] = ordered[0] + (0.25 * ordered[1] if len(ordered) > 1 else 0.0)

    has_cue = _has_tabular_cue(message)
    candidate_ids = [ds for ds, score in schema_scores.items() if score > 0]
    if not candidate_ids and has_cue and len(groups) == 1:
        candidate_ids = list(groups.keys())

    if not candidate_ids:
        return {"cards": [], "dataset_root": None, "reason": "no_match"}

    mention_scores = svc._collection_mention_scores(message, {ds: groups[ds] for ds in candidate_ids})
    candidate_roots = {
        ds: str(groups[ds][0].get("dataset_root") or "")
        for ds in candidate_ids
        if groups[ds]
    }
    evidence_scores = await svc._dataset_evidence_scores(
        message, preset, filters, candidate_roots
    ) if len(candidate_ids) > 1 else {}

    native_bonus = {
        ds: (0.5 if any(not _is_extracted_card(c) for c in groups[ds]) else 0.0)
        for ds in candidate_ids
    }

    def rank_value(ds: str) -> float:
        return (
            float(schema_scores.get(ds, 0.0))
            + float(mention_scores.get(ds, 0.0)) * 5.0
            + min(8.0, float(evidence_scores.get(ds, 0.0))) * 1.0
            + native_bonus.get(ds, 0.0)
        )

    ranked = sorted(candidate_ids, key=lambda ds: (-rank_value(ds), ds))
    chosen: str | None = None
    chosen_via_rank = False
    if len(ranked) == 1:
        only = ranked[0]
        if (
            schema_scores.get(only, 0.0) > 0.0
            or mention_scores.get(only, 0.0) > 0.0
            or evidence_scores.get(only, 0.0) > 0.0
            or has_cue
        ):
            chosen = only
    else:
        top_mention = max(mention_scores.values()) if mention_scores else 0.0
        mention_leaders = [ds for ds in ranked if mention_scores.get(ds, 0.0) == top_mention]
        if top_mention > 0 and len(mention_leaders) == 1 and mention_scores.get(mention_leaders[0], 0.0) >= 2.0:
            chosen = mention_leaders[0]
        if chosen is None and evidence_scores:
            top_evidence = max(evidence_scores.values())
            evidence_leaders = [ds for ds in ranked if evidence_scores.get(ds, 0.0) == top_evidence]
            second_evidence = sorted(evidence_scores.values(), reverse=True)
            second_val = second_evidence[1] if len(second_evidence) > 1 else 0.0
            if (
                len(evidence_leaders) == 1
                and top_evidence >= 2.5
                and (second_val == 0.0 or top_evidence >= second_val * 2.0)
            ):
                chosen = evidence_leaders[0]
        if chosen is None:
            first_score = rank_value(ranked[0])
            second_score = rank_value(ranked[1])
            if (
                first_score >= 6.0
                and (
                    second_score <= 0.0
                    or first_score >= second_score * 1.6
                    or second_score >= 6.0
                )
            ):
                chosen = ranked[0]
                chosen_via_rank = True
    if chosen is None:
        return {"cards": [], "dataset_root": None, "reason": "no_match"}
    auto_picked = chosen_via_rank

    selected = await asyncio.to_thread(
        select_tabular_schema_cards,
        message,
        schema_cards=found_cards,
        duckdb_path=svc.duckdb_path,
        limit=24,
        filters=filters,
        dataset_id=chosen,
        use_provided_cards=bool(found_cards and not catalog_matches_found),
        loader=list_indexed_table_cards,
    )
    if not selected:
        return {"cards": [], "dataset_root": None, "reason": "no_match"}
    if len(ranked) == 1:
        reason = "only_candidate"
    elif auto_picked:
        reason = "top_ranked_auto"
    else:
        reason = "ranked_candidate"
    return {
        "cards": selected,
        "dataset_root": str(selected[0].get("dataset_root") or "") or None,
        "reason": reason,
    }


async def _resolve_tabular_selection(
    svc,
    message: str,
    preset,
    filters: dict[str, Any],
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve one coherent dataset and return its candidate tables."""
    result = await svc._resolve_tabular_scope(message, preset, filters)
    return result["cards"], result["dataset_root"]


async def _stream_tabular_unavailable(
    svc,
    message: str,
    preset,
    *,
    session_id: int | None,
    reason: str = "sql_unavailable",
) -> AsyncIterator[RagEvent]:
    if reason == "ambiguous_dataset":
        answer = (
            "I could not determine which dataset this question refers to because multiple "
            "datasets have matching tables. Name the folder or file so I can choose one source."
        )
    else:
        answer = (
            "I could not compute that from the connected tabular data, so I cannot provide "
            "a reliable answer. Try naming the file, sheet, or column to narrow the query."
        )
    yield RagEvent("token", {"text": answer})
    yield RagEvent("citations", {"citations": []})
    yield RagEvent("confidence", compute_answer_confidence(
        route="sql",
        outcome=None,
        supporting_citations=0,
        total_citations=0,
        answer=answer,
        sql_rows=None,
        refused=True,
        question=message,
    ))
    ctx = await svc.context_manager.build_prompt_messages(
        system_prompt=build_system_prompt(preset),
        user_message=message,
        session_id=session_id,
        n_ctx=svc._n_ctx(),
        evidence_hits=[],
    )
    await asyncio.to_thread(svc.context_manager.persist_turn, 
        session_id=ctx.session_id,
        user_message=message,
        assistant_message=answer,
        citations=[],
    )
    yield RagEvent("done", {
        "ok": True,
        "refused": True,
        "fallback_blocked": True,
        "reason": reason,
        "citations": [],
        "session_id": ctx.session_id,
    })


async def _stream_tabular(svc, message: str, preset, filters: dict[str, Any], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, effort: str = "standard", resolved_query: str | None = None) -> AsyncIterator[RagEvent]:
    original_message = message
    if resolved_query:
        message = resolved_query
    fallback_resolved_kwarg = {"resolved_query": message} if resolved_query else {}
    deep = str(effort or "").strip().lower() == "deep"
    yield RagEvent("status", {"message": "Selecting relevant tables and generating read-only SQL..."})
    scope = await svc._resolve_tabular_scope(message, preset, filters)
    schema_cards = scope.get("cards") or []
    dataset_root = scope.get("dataset_root")
    fallback_filters = dict(filters or {})
    if dataset_root:
        fallback_filters["dataset_root"] = dataset_root
    if not schema_cards:
        yield RagEvent("status", {"message": "No tabular schemas matched; searching local documents instead..."})
        async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
            yield ev
        return
    selected_dataset_id = str(schema_cards[0].get("dataset_id") or "")
    selected_dataset_root = str(schema_cards[0].get("dataset_root") or dataset_root or "")
    selected_dataset_label = str(schema_cards[0].get("dataset_label") or selected_dataset_root or selected_dataset_id)
    entity_names = filters.get("entity_names") if isinstance(filters, dict) else None
    entity_hints = ""
    try:
        entity_hints = await asyncio.to_thread(
            build_entity_hints,
            duckdb_path=svc.duckdb_path,
            schema_cards=schema_cards,
            query=message,
            entity_names=entity_names,
        )
    except Exception:
        entity_hints = ""
    yield RagEvent("scope", {
        "dataset_id": selected_dataset_id,
        "dataset_root": selected_dataset_root,
        "dataset_label": selected_dataset_label,
        "selection_reason": str(scope.get("reason") or ""),
        "tables": [str(c.get("table_name") or "") for c in schema_cards],
        "entity_hints": entity_hints,
    })
    entity_hints = "\n".join(
        part
        for part in (
            entity_hints,
            column_metric_hints(message, schema_cards),
        )
        if part
    )
    allowed_tables = {str(c["table_name"]) for c in schema_cards if c.get("table_name")}
    tool = DuckDBSQLTool(svc.duckdb_path)
    rel_text = relationships_prompt(schema_cards)
    guidance = calculation_guidance(message)
    sys = SQL_SYSTEM_PROMPT
    sql_max_tokens = 2400 if deep else 1800
    n_ctx = svc._n_ctx()

    def _sql_user_prompt(extra_tail: str = "") -> str:
        return build_sql_user_prompt(
            message=message,
            dataset_root=selected_dataset_root,
            schema_cards=schema_cards,
            rel_text=rel_text,
            entity_hints=entity_hints,
            guidance=guidance,
            n_ctx=n_ctx,
            max_tokens=sql_max_tokens,
            extra_tail=extra_tail,
        )

    compound_parts = _split_compound_question(message) if svc.llm.enabled else []
    if len(compound_parts) >= 2:
        yield RagEvent("status", {"message": f"Answering {len(compound_parts)} parts of the question separately..."})
        part_queries: list[str] = []
        part_results: list[dict[str, Any]] = []
        decomposition_failed = False
        for part_index, part_question in enumerate(compound_parts):
            dependent = _compound_part_depends_on_previous(part_question, part_index)
            part_hints = ""
            try:
                part_hints = await asyncio.to_thread(
                    build_entity_hints,
                    duckdb_path=svc.duckdb_path,
                    schema_cards=schema_cards,
                    query=part_question,
                    entity_names=entity_names,
                )
            except Exception:
                part_hints = ""
            bound_hints = ""
            previous_lines: list[str] = []
            focus_tables: list[str] = []
            required_filters: list[dict[str, Any]] = []
            if dependent and part_results:
                previous_result = part_results[-1]
                previous_rows = list(previous_result.get("rows") or [])
                if not previous_rows:
                    decomposition_failed = True
                    break
                bound_values, previous_lines = _previous_result_context(
                    [str(col) for col in (previous_result.get("columns") or [])],
                    previous_rows[0],
                )
                if bound_values:
                    try:
                        bound_hints = await asyncio.to_thread(
                            build_entity_hints,
                            duckdb_path=svc.duckdb_path,
                            schema_cards=schema_cards,
                            query="",
                            entity_names=bound_values,
                        )
                    except Exception:
                        bound_hints = ""
                    focus_tables = _focus_tables_from_hints(bound_hints)
                    bound_resolved = resolved_hint_values(bound_hints)
                    required_filters = [
                        {"table": table, "column": column, "values": sorted(values)}
                        for (table, column), values in bound_resolved.items()
                        if values
                    ]
                if not focus_tables and part_queries:
                    focus_tables = sorted(
                        {
                            match.group(1).lower()
                            for match in re.finditer(
                                r"\b(?:from|join)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?",
                                part_queries[-1],
                                re.IGNORECASE,
                            )
                        }
                    )
            metric_hints = column_metric_hints(
                part_question,
                schema_cards,
                focus_tables=focus_tables,
            )
            part_hints = "\n".join(
                part
                for part in (
                    part_hints,
                    bound_hints,
                    metric_hints,
                    *previous_lines,
                )
                if part
            )
            part_out = await _run_sql_part(
                svc,
                tool,
                question=part_question,
                dataset_root=selected_dataset_root,
                schema_cards=schema_cards,
                rel_text=rel_text,
                guidance=calculation_guidance(part_question),
                entity_hints=part_hints,
                allowed_tables=allowed_tables,
                n_ctx=n_ctx,
                sql_max_tokens=sql_max_tokens,
                deep=deep,
                cancel_check=cancel_check,
                focus_tables=focus_tables,
                required_filters=required_filters,
            )
            for ev in part_out.get("events") or []:
                yield ev
            if cancel_check():
                yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            part_result = part_out.get("result")
            if part_result is None or part_out.get("reason"):
                decomposition_failed = True
                break
            rows = list(part_result.get("rows") or [])
            if len(rows) != 1:
                decomposition_failed = True
                break
            part_queries.append(str(part_out.get("sql") or ""))
            part_results.append(part_result)
        if not decomposition_failed and len(part_results) == len(compound_parts):
            merged_columns: list[str] = []
            merged_row: dict[str, Any] = {}
            for part_index, part_result in enumerate(part_results, start=1):
                row = (part_result.get("rows") or [{}])[0]
                for col in part_result.get("columns") or []:
                    base_col = str(col)
                    out_col = base_col
                    suffix = 2
                    while out_col in merged_columns:
                        out_col = f"part{part_index}_{base_col}_{suffix}"
                        suffix += 1
                    if out_col in merged_columns:
                        out_col = f"part{part_index}_{base_col}"
                    merged_columns.append(out_col)
                    merged_row[out_col] = row.get(col)
            combined_sql = ";\n".join(sql for sql in part_queries if sql)
            merged_result = {
                "columns": merged_columns,
                "rows": [merged_row],
                "row_count": 1,
                "truncated": False,
                "sql": combined_sql,
            }
            async for ev in _stream_tabular_result(
                svc,
                message=message,
                original_message=original_message,
                preset=preset,
                schema_cards=schema_cards,
                result=merged_result,
                result_sql=combined_sql,
                selected_dataset_id=selected_dataset_id,
                selected_dataset_label=selected_dataset_label,
                session_id=session_id,
                cancel_check=cancel_check,
                fallback_filters=fallback_filters,
                effort=effort,
                fallback_resolved_kwarg=fallback_resolved_kwarg,
            ):
                yield ev
            return
        yield RagEvent("status", {"message": "Recombining the question into one query..."})

    user = _sql_user_prompt()
    sql_text = ""
    planned_sql = await _try_plan_sql(
        svc,
        tool,
        question=message,
        schema_cards=schema_cards,
        entity_hints=entity_hints,
        guidance=guidance,
        n_ctx=n_ctx,
        max_tokens=sql_max_tokens,
        allowed_tables=allowed_tables,
        cancel_check=cancel_check,
        focus_tables=(),
    )
    if planned_sql:
        sql_text = planned_sql
    elif svc.llm.enabled:
        try:
            resp = await svc.llm.chat_completion(messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}], temperature=0.0, max_tokens=sql_max_tokens, enable_thinking=deep)
        except Exception:
            if _is_analytical_question(message):
                async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="sql_generation_failed"):
                    yield ev
            else:
                yield RagEvent("status", {"message": "The table query could not be generated; searching local documents instead..."})
                async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
                    yield ev
            return
        if cancel_check():
            yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
            return
        raw_sql = (resp.content or "").strip()
        if _is_no_match_response(raw_sql):
            retry_allowed = _has_resolved_entity_hints(entity_hints) and svc.llm.enabled
            if retry_allowed:
                yield RagEvent("sql_attempt", {
                    "attempt": 0,
                    "stage": "no_match_retry",
                    "sql": raw_sql,
                    "problem": "no_match_with_resolved_entities",
                    "columns": [],
                    "rows": [],
                    "error": "",
                })
                retry_user = _sql_user_prompt(
                    "\n\nThe previous attempt returned NO_MATCH, but the resolved entity hints above "
                    "identify matching stored rows. Generate SQL using those exact stored values and row ids; "
                    "do not return NO_MATCH. Return corrected SQL only."
                )
                resp_retry = None
                try:
                    resp_retry = await svc.llm.chat_completion(
                        messages=[{"role": "system", "content": sys}, {"role": "user", "content": retry_user}],
                        temperature=0.0,
                        max_tokens=sql_max_tokens,
                        enable_thinking=deep,
                    )
                except Exception:
                    resp_retry = None
                if cancel_check():
                    yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                    return
                retry_raw = (getattr(resp_retry, "content", "") or "").strip() if resp_retry is not None else ""
                if retry_raw and not _is_no_match_response(retry_raw):
                    sql_text = _extract_sql_from_text(retry_raw)
                elif _is_analytical_question(message):
                    async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="no_match"):
                        yield ev
                    return
                else:
                    yield RagEvent("status", {"message": "No relevant table matched; searching local documents instead..."})
                    async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
                        yield ev
                    return
            elif _is_analytical_question(message):
                async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="no_match"):
                    yield ev
                return
            else:
                yield RagEvent("status", {"message": "No relevant table matched; searching local documents instead..."})
                async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
                    yield ev
                return
        else:
            sql_text = _extract_sql_from_text(resp.content)
    else:
        t = schema_cards[0]["table_name"]
        sql_text = f"SELECT COUNT(*) AS row_count FROM {t}"
    validation, semantic_issue = await asyncio.to_thread(
        _check_sql_preflight,
        tool,
        sql_text,
        message=message,
        entity_hints=entity_hints,
        allowed_tables=allowed_tables,
        schema_cards=schema_cards,
    )
    if (not validation.ok or semantic_issue) and svc.llm.enabled:
        for repair_round in range(2):
            if validation.ok and not semantic_issue:
                break
            if cancel_check():
                yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            repair_reason = validation.reason if not validation.ok else semantic_issue
            if repair_round == 0:
                yield RagEvent("sql_attempt", {
                    "attempt": 0,
                    "stage": "preflight",
                    "sql": sql_text,
                    "problem": repair_reason,
                    "columns": [],
                    "rows": [],
                    "error": "",
                })
            repair_user = _sql_user_prompt(
                f"\n\nPrevious SQL:\n{sql_text}\n\nIssue with previous SQL: {repair_reason}\n"
                "Return corrected SQL only, or NO_MATCH if no table fits."
            )
            resp2 = None
            try:
                resp2 = await svc.llm.chat_completion(
                    messages=[{"role": "system", "content": sys}, {"role": "user", "content": repair_user}],
                    temperature=0.0,
                    max_tokens=sql_max_tokens,
                    enable_thinking=deep,
                )
            except Exception:
                yield RagEvent("status", {"message": "The table query could not be repaired; using the previous attempt."})
            if resp2 is None:
                break
            if cancel_check():
                yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            if _is_no_match_response(str(resp2.content or "")):
                if _is_analytical_question(message):
                    async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="no_match"):
                        yield ev
                    return
                yield RagEvent("status", {"message": "No relevant table matched; searching local documents instead..."})
                async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
                    yield ev
                return
            repaired_sql_text = _extract_sql_from_text(resp2.content)
            next_validation, next_issue = await asyncio.to_thread(
                _check_sql_preflight,
                tool,
                repaired_sql_text,
                message=message,
                entity_hints=entity_hints,
                allowed_tables=allowed_tables,
                schema_cards=schema_cards,
            )
            sql_text = repaired_sql_text
            validation, semantic_issue = next_validation, next_issue
            if validation.ok and not semantic_issue:
                break
            yield RagEvent("sql_attempt", {
                "attempt": 0,
                "stage": "preflight_repair",
                "sql": repaired_sql_text,
                "problem": validation.reason if not validation.ok else semantic_issue,
                "columns": [],
                "rows": [],
                "error": "",
            })
            if repair_round == 0:
                retry_issue = validation.reason if not validation.ok else semantic_issue
                if not re.search(
                    r"could not plan|binder error|does not have a column|not found|referenced column|no such",
                    str(retry_issue or ""),
                    re.IGNORECASE,
                ):
                    break
    if not validation.ok or semantic_issue:
        if _is_analytical_question(message):
            async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="invalid_sql"):
                yield ev
            return
        yield RagEvent("status", {"message": "Could not generate a safe tabular query; searching documents instead..."})
        async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
            yield ev
        return
    sql = validation.normalized_sql
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
        return
    result: dict[str, Any] | None = None
    exec_error = ""
    try:
        result = await asyncio.to_thread(tool.execute_read_only, sql, allowed_tables=allowed_tables)
    except Exception as exc:
        exec_error = str(exc)
    problem = "" if result is None else classify_result_problem(result, message)
    problem = _resolved_result_problem(problem, entity_hints, sql=sql)
    if result is None:
        problem = "execution_error"
    yield RagEvent("sql_attempt", {
        "attempt": 1,
        "sql": sql,
        "problem": problem,
        "columns": list((result or {}).get("columns") or []),
        "rows": list((result or {}).get("rows") or [])[:5],
        "error": exec_error,
    })
    if problem == "empty_result" and svc.llm.enabled and not cancel_check():
        retry_sql = identifier_only_sql(sql, _query_identifiers(message))
        if retry_sql and retry_sql.lower() != sql.lower():
            retry_result = None
            try:
                retry_result = await asyncio.to_thread(tool.execute_read_only, retry_sql, allowed_tables=allowed_tables)
            except Exception:
                retry_result = None
            if retry_result is not None:
                retry_problem = _resolved_result_problem(classify_result_problem(retry_result, message), entity_hints, sql=retry_sql)
                yield RagEvent("sql_attempt", {
                    "attempt": 2,
                    "stage": "identifier_only_retry",
                    "sql": retry_sql,
                    "problem": retry_problem,
                    "columns": list(retry_result.get("columns") or []),
                    "rows": list(retry_result.get("rows") or [])[:5],
                    "error": "",
                })
                if not retry_problem:
                    result = retry_result
                    problem = ""
                    sql = retry_sql
                    exec_error = ""
    if problem and problem != "zero_result" and svc.llm.enabled and not cancel_check():
        diagnostics = ""
        try:
            diagnostics = await asyncio.to_thread(
                tool.diagnose_result,
                sql,
                schema_cards,
                result=result,
                allowed_tables=allowed_tables,
            )
        except Exception:
            diagnostics = ""
        if diagnostics:
            yield RagEvent("sql_diagnostics", {"attempt": 1, "diagnostics": diagnostics})
        if problem == "execution_error":
            problem_detail = f"execution error: {exec_error}"
        elif problem == "empty_result":
            problem_detail = "the query returned 0 rows"
        elif problem == "all_null_result":
            problem_detail = "the query returned rows but every result value was NULL"
        elif problem == "zero_result":
            problem_detail = "every requested aggregate/result value was zero or NULL; check that filters and joins actually matched rows"
        elif problem == "zero_result_with_resolved_matches":
            problem_detail = (
                "the query returned zero or NULL for every requested aggregate, but the resolved entity hints "
                "above matched stored rows; a filter value conflicts with the stored data or an unrequested "
                "code/attribute filter excluded the cohort; use the exact resolved value and remove filters "
                "for attributes the question did not ask for"
            )
        elif problem == "missing_values":
            problem_detail = "a multi-part question returned NULL for one or more requested values"
        elif problem == "unexpected_multi_row_result":
            problem_detail = (
                "a comparison of aggregate metrics returned multiple rows; return one row with one aggregate "
                "column per compared group (or two scalar subqueries/conditional aggregates) without grouping by entity"
            )
        else:
            problem_detail = problem
        fix_user = _sql_user_prompt(
            f"\n\nPrevious SQL:\n{sql}\n\nProblem: {problem_detail}\n"
            + (f"\nDiagnostics:\n{diagnostics}\n" if diagnostics else "")
            + "\nReturn corrected SQL only, or NO_MATCH if no table fits. "
            "Keep exact resolved stored values (including measurement descriptions) instead of substituting a different value from sample rows; "
            "Verify exact DuckDB column names (not source-header labels), null handling, join keys, and value formats against the profiles and diagnostics; "
            "when a unique identifier identifies the row, filter by it alone instead of extra descriptive conditions that may be formatted differently, and when a compound value is split across columns, match each component column separately. "
            "Exclude total/subtotal rows from component sums and denominators. "
            "Return all requested facts in one row when possible."
        )
        resp3 = None
        try:
            resp3 = await svc.llm.chat_completion(messages=[{"role": "system", "content": sys}, {"role": "user", "content": fix_user}], temperature=0.0, max_tokens=sql_max_tokens, enable_thinking=deep)
        except Exception:
            yield RagEvent("status", {"message": "The table query repair failed; using the previous result."})
        if resp3 is not None:
            if cancel_check():
                yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            raw_fixed = (resp3.content or "").strip()
            if _is_no_match_response(raw_fixed):
                if _is_analytical_question(message):
                    async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="no_match"):
                        yield ev
                    return
                yield RagEvent("status", {"message": "No relevant table matched; searching local documents instead..."})
                async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
                    yield ev
                return
            fixed_validation, fixed_semantic_issue = await asyncio.to_thread(
                _check_sql_preflight,
                tool,
                _extract_sql_from_text(raw_fixed),
                message=message,
                entity_hints=entity_hints,
                allowed_tables=allowed_tables,
                schema_cards=schema_cards,
            )
            if fixed_validation.ok:
                if fixed_semantic_issue:
                    yield RagEvent("sql_attempt", {
                        "attempt": 2,
                        "sql": fixed_validation.normalized_sql,
                        "problem": fixed_semantic_issue,
                        "columns": [],
                        "rows": [],
                        "error": "",
                    })
                else:
                    try:
                        fixed_result = await asyncio.to_thread(tool.execute_read_only, fixed_validation.normalized_sql, allowed_tables=allowed_tables)
                        fixed_problem = _resolved_result_problem(classify_result_problem(fixed_result, message), entity_hints, sql=fixed_validation.normalized_sql)
                        yield RagEvent("sql_attempt", {
                            "attempt": 2,
                            "sql": fixed_validation.normalized_sql,
                            "problem": fixed_problem,
                            "columns": list(fixed_result.get("columns") or []),
                            "rows": list(fixed_result.get("rows") or [])[:5],
                            "error": "",
                        })
                        if fixed_problem in ("", "zero_result"):
                            result = fixed_result
                            sql = fixed_validation.normalized_sql
                    except Exception as exc:
                        yield RagEvent("sql_attempt", {
                            "attempt": 2,
                            "sql": fixed_validation.normalized_sql,
                            "problem": "execution_error",
                            "columns": [],
                            "rows": [],
                            "error": str(exc),
                        })
    if result is None:
        if _is_analytical_question(message):
            async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason="execution_failed"):
                yield ev
            return
        yield RagEvent("status", {"message": "The tabular query failed; searching local documents instead..."})
        async for ev in svc._stream_direct_lookup(original_message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, thinking_level="off", effort=effort, **fallback_resolved_kwarg):
            yield ev
        return
    post_problem = _resolved_result_problem(classify_result_problem(result, message), entity_hints, sql=str(result.get("sql") or sql))
    if post_problem and post_problem != "zero_result" and _is_analytical_question(message):
        reason = "execution_failed" if post_problem == "execution_error" else post_problem
        async for ev in svc._stream_tabular_unavailable(original_message, preset, session_id=session_id, reason=reason):
            yield ev
        return
    result_sql = str(result.get("sql") or sql)
    async for ev in _stream_tabular_result(
        svc,
        message=message,
        original_message=original_message,
        preset=preset,
        schema_cards=schema_cards,
        result=result,
        result_sql=result_sql,
        selected_dataset_id=selected_dataset_id,
        selected_dataset_label=selected_dataset_label,
        session_id=session_id,
        cancel_check=cancel_check,
        fallback_filters=fallback_filters,
        effort=effort,
        fallback_resolved_kwarg=fallback_resolved_kwarg,
    ):
        yield ev


def _format_sql_answer(svc, question: str, columns: list[str], rows: list[dict[str, Any]], citations: list[dict[str, Any]]) -> str:
    return format_sql_result(
        question=question,
        columns=columns,
        rows=rows,
        citations=citations,
    )


def _is_no_match_response(text: str) -> bool:
    raw = str(text or "").strip().strip(";").strip()
    if not raw:
        return False
    if raw.upper().startswith("NO_MATCH"):
        return True
    return bool(re.fullmatch(r"select\s+['\"]no_match['\"](?:\s+as\s+[a-z0-9_\"]+)?", raw, re.IGNORECASE))


def _extract_sql_from_text(text: str) -> str:
    m = re.search(r"`sql\s*(.*?)`", text, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip().rstrip(";")
    m2 = re.search(r"\b(with|select)\b[\s\S]+", text, re.IGNORECASE)
    if m2:
        return m2.group(0).strip().rstrip(";")
    return text.strip().rstrip(";")
