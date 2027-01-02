from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from backend.storage.duckdb_store import open_duckdb


FORBIDDEN_SQL = re.compile(
    r"\b(drop|delete|insert|update|alter|attach|detach|copy|create|pragma|vacuum|install|load|call|export|import|truncate|merge|grant|revoke)\b",
    re.IGNORECASE,
)
FORBIDDEN_PHRASES = re.compile(r"\breplace\s+into\b", re.IGNORECASE)
FORBIDDEN_FUNCTIONS = re.compile(
    r"\b(?:read_csv(?:_auto)?|read_parquet|read_json(?:_auto)?|read_ndjson(?:_auto)?|read_text|read_blob|"
    r"parquet_scan|csv_scan|json_scan|glob|sqlite_scan|postgres_scan|mysql_scan|httpfs|iceberg_scan|"
    r"delta_scan|duckdb_tables|duckdb_columns|duckdb_databases|duckdb_settings|query_table|query)\s*\(",
    re.IGNORECASE,
)
_TABLE_LIKE_RE = re.compile(r"\b(?:tbl_\d+_[A-Za-z0-9_]+|tabular_files|tabular_rows)\b", re.IGNORECASE)


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return str(value)


def _strip_quoted_segments(sql: str) -> str:
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


@dataclass
class SQLValidationResult:
    ok: bool
    reason: str = ""
    normalized_sql: str = ""


def _strip_single_quoted_segments(sql: str) -> str:
    """Remove string literals while keeping double-quoted identifiers for table checks."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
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
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_cte_names(sql: str) -> set[str]:
    names: set[str] = set()
    pattern = re.compile(
        r'(?:\bwith\b(?:\s+recursive\b)?|,)\s*(?:"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))\s+as\s*\(',
        re.IGNORECASE,
    )
    for match in pattern.finditer(sql):
        name = (match.group(1) or match.group(2) or "").strip().lower()
        if name:
            names.add(name)
    return names


def _extract_table_references(sql: str) -> set[str]:
    refs: set[str] = set()
    pattern = re.compile(
        r'\b(?:from|join)\s+(?:"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))',
        re.IGNORECASE,
    )
    ignored = {
        "select", "values", "lateral", "unnest", "generate_series", "cast", "extract",
        "substring", "trim", "coalesce", "nullif", "case", "when", "then", "else", "end",
    }
    for match in pattern.finditer(sql):
        name = (match.group(1) or match.group(2) or "").strip().lower()
        if not name or name in ignored:
            continue
        rest = sql[match.end():].lstrip()
        if rest.startswith("("):
            continue
        refs.add(name)
    return refs


def _disallowed_tables(sql_without_literals: str, allowed_tables: set[str] | None) -> list[str]:
    if allowed_tables is None:
        return []
    allowed = {str(table).strip().lower() for table in allowed_tables if str(table).strip()}
    ctes = _extract_cte_names(sql_without_literals)
    refs = _extract_table_references(sql_without_literals) - ctes
    tbl_like = {m.group(0).lower() for m in _TABLE_LIKE_RE.finditer(sql_without_literals)} - ctes
    return sorted((refs | tbl_like) - allowed)


def validate_read_only_sql(sql: str, *, allowed_tables: set[str] | None = None) -> SQLValidationResult:
    s = sql.strip()
    if s.endswith(";"):
        s = s[:-1].rstrip()
    if not s:
        return SQLValidationResult(False, "Empty SQL")
    scrubbed = _strip_quoted_segments(s)
    if ";" in scrubbed:
        return SQLValidationResult(False, "Multiple SQL statements are not allowed")
    lowered = scrubbed.lower().lstrip()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        return SQLValidationResult(False, "Only SELECT/WITH read-only queries are allowed")
    if FORBIDDEN_SQL.search(scrubbed) or FORBIDDEN_PHRASES.search(scrubbed):
        return SQLValidationResult(False, "Destructive or unsafe SQL keyword detected")
    if "--" in scrubbed or "/*" in scrubbed or "*/" in scrubbed:
        return SQLValidationResult(False, "SQL comments are not allowed")
    if FORBIDDEN_FUNCTIONS.search(scrubbed):
        return SQLValidationResult(False, "SQL table/file reader functions are not allowed")
    if re.search(r"\b(?:from|join)\s+'", s, re.IGNORECASE):
        return SQLValidationResult(False, "String-literal table sources are not allowed")
    identifiers = _strip_single_quoted_segments(s)
    disallowed = _disallowed_tables(identifiers, allowed_tables)
    if disallowed:
        return SQLValidationResult(False, f"Query references tables outside the allowed schema: {', '.join(disallowed[:5])}")
    return SQLValidationResult(True, "ok", s)


SQL_SYSTEM_PROMPT = (
    "You are a SQL generator for DuckDB. Return ONLY one read-only SELECT/WITH query with no explanation or markdown. "
    "Never modify data. Use only the provided tables and columns from the single provided dataset; never invent tables, columns, joins, or values. "
    "Use the exact DuckDB table identifier shown after 'DuckDB table:' and qualify columns with table aliases when joining. "
    "Return all requested facts in one result row with clear column aliases when possible (for example both a count and a date). "
    "Prefer exact aggregates and include grouping columns when asked. "
    "Use explicit JOIN ... ON clauses and the provided likely join hints or shared identifier columns, matching value types and formats shown in profiles and sample rows. "
    "Use column types, min/max ranges, null counts, distinct counts, and low-cardinality values to choose filters and handle NULLs correctly. "
    "Dates are stored as ISO text values; compare with ISO date strings or cast when needed. "
    "In DuckDB compute day differences with date_diff('day', CAST(start AS DATE), CAST(stop AS DATE)) or CAST(stop AS DATE) - CAST(start AS DATE); do not use TO_TIMESTAMP with a format string. "
    "Return every requested fact and value, not only dates or labels: when asked for earliest/latest measurements and dates, select both the measured values and the dates with clear aliases. "
    "The most recent value is the measurement on the row with the latest date (arg_max(value, date), ORDER BY date DESC LIMIT 1, a correlated subquery, or a window function), not MAX(value); likewise the earliest value is the value on the earliest-date row (arg_min(value, date) or a date-ordered join/window), not MIN(value). Do not use FIRST(), LAST(), ANY_VALUE(), or MIN(value)/MAX(value) to select temporal measurement values. MIN(value)/MAX(value) over a later/subsequent subset is still allowed when it is used only to test whether any later reading is below/above a baseline value. "
    "For independent facts combined into one row (such as two separate counts or a yes/no check plus a count), compute each fact with its own scalar subquery or CTE; do not use one join chain that multiplies or zeroes out rows, and put optional-join filters in the ON clause rather than WHERE. Apply every categorical value mentioned in the question to its own filter/count. "
    "For multiple counts of the same table under different filters or date ranges, use one SELECT with conditional aggregation: COUNT(CASE WHEN <filter> THEN 1 END) AS <distinct_alias> for each bucket. Never reuse the same column alias twice in one SELECT list, and ensure each compared group has its own distinct aggregation expression. "
    "For a duration or measure belonging to a named entity (for example condition duration for encounters where a medication was prescribed), compute it from the table that stores that entity's fields (for example conditions.start and conditions.stop, joined to encounters/medications through shared patient or encounter identifiers), rather than substituting a different table's timestamps such as encounter start/stop. "
    "Use the dedicated table for an entity (for example a conditions/diagnosis table for diagnoses or a medications table for prescriptions) instead of denormalized reason/description columns on another table. "
    "When the question asks for an observation/measurement value, use the dedicated observations/measurement table and its value field; do not treat a diagnosis/condition whose description mentions a measurement as the measurement source, and do not include unrelated measurement codes/descriptions such as percentile variants unless requested. "
    "For comparisons against an earliest reading or baseline, partition by entity (for example patient), order by date, and compare later readings against that same entity's earliest reading using CTEs or window functions. "
    "For a question that asks for a distinct count in a filtered cohort and then a second count of entities whose later measurement passes a threshold relative to their earliest measurement, build a deduplicated cohort CTE first, compute each entity's earliest measurement with ROW_NUMBER()/QUALIFY or a join-back, compare later rows for that same entity against that earliest value, and return the two independent COUNT(DISTINCT entity) values in one row using separate CTEs or scalar subqueries. Do not join raw one-to-many rows before both counts or let one join multiply or zero out the other count. "
    "For 'active', 'current', or 'no STOP date' conditions/medications/careplans, filter the stop/end column IS NULL (or blank/empty string when stored that way). "
    "When the question asks for descriptions/labels ending in or containing a literal phrase (for example ending in '(disorder)'), apply that literal filter exactly. "
    "Related stored fields in resolved matches are optional context only: use them to narrow WHERE filters only when the question explicitly mentions that attribute; do not add numeric codes, reason codes, categories, units, or types that the question did not ask for. "
    "If the question asks for an attribute or measurement that is not present in any provided table schema, return exactly NO_MATCH; never derive it by substringing, hashing, or transforming an unrelated column. "
    "If a filter value or category is absent from the data, a count/filter over the existing column may legitimately return 0; do not substitute a similar-looking value or unrelated category to produce non-zero rows. "
    "When a question gives a compound value stored across separate columns, compare each component with its own column. "
    "Prefer the minimal necessary filters: when a unique identifier, code, or number identifies the row, filter by that identifier rather than adding extra descriptive conditions that may be formatted differently; when the question names a description or value but not an identifier, filter by that exact description/value and do not invent or add a numeric code. "
    "Exclude total, subtotal, and grand total rows when summing component line items or computing percentages over components. "
    "When asked for a combined total across multiple periods or line items, sum all requested periods/items into a single result rather than returning separate values. "
    "Never return constant literal values (such as SELECT 'ISSUED' or SELECT 0.0) or cast numeric results to VARCHAR/TEXT; compute results from the table columns and keep them numeric. "
    "Use only the exact DuckDB column identifiers shown, not source-header labels. "
    "If a query combining an identifier with an address or other descriptive filter returns no rows, retry using the identifier filter only. "
    "When resolved entity matches are provided, treat them as authoritative: use the exact matched table, column, and stored value(s), and when a single matched row id identifies an entity (such as a patient), filter joins through that identifier instead of re-guessing names. Never replace a resolved stored value with a different stored value from sample rows or from memory to obtain non-zero results; if a resolved filter returns no rows, use the exact resolved value(s) and remove any extra code/attribute filters that were not requested. "
    "If multiple entity mentions are alternatives in the question (for example joined by 'or'), combine them with OR; if they are parts of one name or identifier, combine the matched columns with AND. "
    "If none of the provided table schemas can answer the question, return exactly NO_MATCH."
)


def _schema_cards_to_prompt(schema_cards: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for c in schema_cards[:24]:
        text = str(c.get("text") or "").strip()
        if text:
            blocks.append(text)
            continue
        lines = [f"DuckDB table: {c.get('table_name')}", f"Table: {c.get('sheet_name')}"]
        columns = c.get("column_names") or c.get("columns") or []
        headers = c.get("column_headers") or []
        profiles = c.get("profiles") or {}
        if columns:
            rendered_cols = []
            for idx, col in enumerate(columns):
                header = headers[idx] if idx < len(headers) and headers[idx] != col else ""
                if header:
                    safe_header = str(header).replace('"', "'")
                    label = f'{col} (source header "{safe_header}")'
                else:
                    label = str(col)
                prof = profiles.get(col) if isinstance(profiles, dict) else {}
                extra = ""
                if isinstance(prof, dict) and prof:
                    parts = []
                    if prof.get("distinct_count") is not None:
                        parts.append(f"distinct={prof.get('distinct_count')}")
                    if prof.get("null_count"):
                        parts.append(f"nulls={prof.get('null_count')}")
                    if prof.get("sample_values"):
                        parts.append("sample=[" + ", ".join(str(v) for v in prof.get("sample_values", [])[:3]) + "]")
                    if parts:
                        extra = "; " + "; ".join(parts)
                rendered_cols.append(f"- {label}{extra}")
            lines.append("Columns:\n" + "\n".join(rendered_cols))
        if c.get("sample_rows"):
            lines.append("Sample rows: " + str(c.get("sample_rows")[:2]))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def relationships_prompt(schema_cards: list[dict[str, Any]]) -> str:
    allowed = {str(c.get("table_name") or "").lower() for c in schema_cards if c.get("table_name")}
    seen: set[tuple[str, str, str, str]] = set()
    lines: list[str] = []
    for card in schema_cards:
        for rel in card.get("relationships") or []:
            from_table = str(rel.get("from_table") or "")
            to_table = str(rel.get("to_table") or "")
            if not from_table or not to_table:
                continue
            if allowed and (from_table.lower() not in allowed or to_table.lower() not in allowed):
                continue
            key = (from_table, str(rel.get("from_column")), to_table, str(rel.get("to_column")))
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                f"- {from_table}.{rel.get('from_column')} = {to_table}.{rel.get('to_column')} "
                f"(confidence={rel.get('confidence', 0.0)})"
            )
    return "\n".join(lines[:40])


def _split_top_level(text: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                if quote == "'" and i + 1 < len(text) and text[i + 1] == "'":
                    buf.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            items.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    if "".join(buf).strip():
        items.append("".join(buf).strip())
    return items


def _select_lists(sql: str) -> list[tuple[int, list[str]]]:
    lists: list[tuple[int, list[str]]] = []
    lower = sql.lower()
    pos = 0
    while True:
        idx = lower.find("select", pos)
        if idx < 0:
            break
        before = lower[idx - 1] if idx > 0 else " "
        after = lower[idx + 6] if idx + 6 < len(lower) else " "
        if (before.isalnum() or before == "_") or (after.isalnum() or after == "_"):
            pos = idx + 6
            continue
        # Determine the parenthesis depth at this SELECT.
        prefix = sql[:idx]
        quote: str | None = None
        depth = 0
        for ch in prefix:
            if quote:
                if ch == quote:
                    quote = None
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
        # Find the FROM at this SELECT's depth.
        i = idx + 6
        q: str | None = None
        d = depth
        end = len(sql)
        while i < len(sql):
            ch = sql[i]
            if q:
                if ch == q:
                    if q == "'" and i + 1 < len(sql) and sql[i + 1] == "'":
                        i += 2
                        continue
                    q = None
                i += 1
                continue
            if ch in ("'", '"'):
                q = ch
            elif ch == "(":
                d += 1
            elif ch == ")":
                if d == depth:
                    end = i
                    break
                d -= 1
            elif d == depth and ch.isalpha():
                j = i
                while j < len(sql) and (sql[j].isalnum() or sql[j] == "_"):
                    j += 1
                if sql[i:j].lower() in {"from", "union", "intersect", "except"}:
                    end = i
                    break
                i = j
                continue
            i += 1
        select_text = sql[idx + 6:end].strip()
        if select_text and select_text != "*":
            lists.append((depth, _split_top_level(select_text)))
        pos = idx + 6
    return lists


def _strip_select_alias(item: str) -> tuple[str, str]:
    text = item.strip()
    m = re.search(r"\s+AS\s+(\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*)\s*$", text, re.IGNORECASE)
    if m:
        alias = m.group(1).strip('"')
        return text[: m.start()].strip(), alias
    # Trailing bare alias (only when preceded by whitespace and not an operator).
    m2 = re.search(r"\s+(\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*)\s*$", text)
    if m2:
        candidate = m2.group(1).strip('"')
        if candidate.lower() not in {"end", "null", "true", "false"}:
            return text[: m2.start()].strip(), candidate
    return text, ""


def calculation_guidance(question: str) -> str:
    q = str(question or "")
    ql = q.lower()
    guidance: list[str] = []
    if re.search(r"\b(?:how many|count|distinct)\b", ql) and re.search(r"\b(?:earliest|latest|first|baseline)\b", ql) and re.search(r"\b(?:later|subsequent|after|lower|higher)\b", ql):
        guidance.append(
            "For cohort counts with an earliest-measurement comparison, build a deduplicated cohort CTE, "
            "compute each entity's earliest measurement with ROW_NUMBER()/QUALIFY or a join-back, compare "
            "later measurements for that same entity against the earliest value, and return the two counts "
            "as independent COUNT(DISTINCT entity) values in one row without multiplying rows through a raw join."
        )
    if re.search(r"\b(?:percent\w*|percentage|ratio|proportion|fraction)\b", ql):
        guidance.append(
            "For a percentage/ratio, compute an explicit numerator divided by the exact denominator named in the question; multiply by 100 for percent. "
            "Exclude subtotal, total, and grand total rows from both numerator and denominator when aggregating component line items."
        )
    if re.search(r"\baverage\b.{0,70}\bper\b|\bper\s+(?:transaction|share|unit|item|day|month|year|customer|patient)\b", ql):
        guidance.append(
            "For an average per unit/transaction, divide the total numerator by the matching denominator column or count; do not just average the numerator column."
        )
    if re.search(r"\b(?:increase|decrease|change|growth|decline)\b", ql) and re.search(r"\b(?:19|20)\d{2}\b|\bbetween\b|\bfrom\b", ql):
        guidance.append(
            "Select the rows/columns for the exact two periods and compute the year-over-year change; when the question asks how much an increase/decrease was, report the positive magnitude of that change."
        )
    if re.search(r"\b(?:total|sum|combined|aggregate)\b", ql):
        guidance.append(
            "For a total, sum the matching rows once; avoid duplicate matches by filtering exact row labels and aggregating in a single query. "
            "If multiple periods or line items are named, sum all requested periods/items into one combined total instead of returning separate values."
        )
    if (
        re.search(r"\b(?:diagnosed\s+with|prescribed|patients?\s+(?:with|who|taking|diagnosed))\b", ql)
        and re.search(r"\b(?:average|avg|mean|sum|total|count)\b", ql)
    ):
        guidance.append(
            "When filtering a cohort through a condition, medication, or event table before aggregating measurements or another table, "
            "deduplicate entity identifiers first (SELECT DISTINCT patient/entity ... in a CTE or subquery) so multiple matching rows "
            "do not duplicate or weight the aggregated rows."
        )
    if guidance:
        return "\n".join(f"- {item}" for item in guidance)
    return ""


def dedupe_result_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows or []:
        try:
            key = repr(sorted((str(k), str(v)) for k, v in row.items()))
        except Exception:
            key = repr(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


_IDENTIFIER_COLUMN_RE = re.compile(
    r"(?:^|_)(?:id|ids|job|num|number|uniqueid)$",
    re.IGNORECASE,
)
_CONDITION_LHS_RE = re.compile(
    r'^\s*(?:"?[a-zA-Z_][\w]*"?\.)?"?([a-zA-Z_][\w]*)"?\s*(?:=|!=|<>|\bin\b|\blike\b|\bilike\b|\bis\b)',
    re.IGNORECASE,
)


def _split_top_level_and(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                if quote == "'" and i + 1 < len(text) and text[i + 1] == "'":
                    buf.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and text[i : i + 3].lower() == "and":
            before_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
            after_ok = i + 3 >= len(text) or not (text[i + 3].isalnum() or text[i + 3] == "_")
            if before_ok and after_ok:
                parts.append("".join(buf).strip())
                buf = []
                i += 3
                continue
            buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    if "".join(buf).strip():
        parts.append("".join(buf).strip())
    return [part for part in parts if part]


def identifier_only_sql(sql: str, identifiers: list[str]) -> str:
    """Drop non-identifier WHERE predicates from a simple query as a fallback."""
    if not identifiers or str(sql or "").lower().count("select") != 1:
        return ""
    where_match = re.search(r"\bwhere\b", sql, re.IGNORECASE)
    if not where_match:
        return ""
    where_start = where_match.end()
    tail_match = re.search(r"\b(?:group\s+by|order\s+by|limit|having)\b", sql[where_start:], re.IGNORECASE)
    where_end = where_start + tail_match.start() if tail_match else len(sql)
    where_text = sql[where_start:where_end].strip()
    conditions = _split_top_level_and(where_text)
    if len(conditions) < 2:
        return ""
    id_values = [str(value).lower() for value in identifiers if str(value).strip()]
    kept: list[str] = []
    for condition in conditions:
        low = condition.lower()
        lhs = _CONDITION_LHS_RE.match(condition)
        column = (lhs.group(1) if lhs else "").strip().lower().strip("_")
        if any(value in low for value in id_values) or (column and _IDENTIFIER_COLUMN_RE.search(column)):
            kept.append(condition)
    if not kept or len(kept) == len(conditions):
        return ""
    new_sql = f"{sql[:where_start]} {' AND '.join(kept)} {sql[where_end:]}"
    return re.sub(r"\s+", " ", new_sql).strip()


def _has_non_finite_result(result: dict[str, Any] | None) -> bool:
    for row in (result or {}).get("rows") or []:
        for value in row.values():
            if isinstance(value, bool):
                continue
            if isinstance(value, float) and not math.isfinite(value):
                return True
            if isinstance(value, str) and value.strip().lower() in {"inf", "-inf", "nan", "+inf", "infinity", "-infinity"}:
                return True
    return False


_LITERAL_EXPR_RE = re.compile(
    r"^(?:[-+]?\s*(?:\d+(?:\.\d+)?)|'(?:''|[^'])*'|NULL|TRUE|FALSE|DATE\s+'[^']*')$",
    re.IGNORECASE,
)
_NUMERIC_VARCHAR_CAST_RE = re.compile(
    r"\b(?:try_)?cast\s*\(\s*(?:[-+]?\d+(?:\.\d+)?|"
    r"(?:sum|avg|mean|count|min|max|abs|round|coalesce)\s*\([^)]*\)|"
    r"[^()]*?[+\-*/][^()]*?)\s+as\s+(?:varchar|text|string)\s*\)",
    re.IGNORECASE,
)


def _unwrap_constant_expression(expr: str) -> str:
    text = str(expr or "").strip()
    while True:
        if text.startswith("(") and text.endswith(")"):
            inner = text[1:-1].strip()
            if inner:
                text = inner
                continue
        match = re.match(r"^(?:try_)?cast\s*\((.*)\s+as\s+[a-z0-9_ ]+\)$", text, re.IGNORECASE | re.DOTALL)
        if match:
            text = match.group(1).strip()
            continue
        return text


def _select_item_is_constant(item: str) -> bool:
    expr, _ = _strip_select_alias(item)
    unwrapped = _unwrap_constant_expression(expr)
    return bool(_LITERAL_EXPR_RE.match(unwrapped))


_HINT_RESOLVED_RE = re.compile(
    r"(?P<table>[A-Za-z_][A-Za-z0-9_]*)\.(?P<column>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?P<op>=|IN\s*\(|matches\s+one\s+of\s*\(|matches\s+)",
    re.IGNORECASE,
)
_SQL_KEYWORDS = {
    "where", "join", "left", "right", "inner", "outer", "full", "cross", "natural",
    "on", "using", "group", "order", "limit", "having", "union", "except", "intersect",
    "and", "or", "as", "set", "values", "select", "from",
}


def _find_closing_paren(text: str, start: int) -> int:
    depth = 0
    in_quote = False
    i = start
    while i < len(text):
        ch = text[i]
        if in_quote:
            if ch == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    i += 2
                    continue
                in_quote = False
        else:
            if ch == "'":
                in_quote = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    return i
                depth -= 1
        i += 1
    return -1


def _normalize_resolved_value(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip().lower()
    if re.fullmatch(r"-?\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text


def _extract_literals(text: str) -> list[str]:
    values: list[str] = []
    for match in re.finditer(r"'((?:''|[^'])*)'|(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])", text):
        if match.group(1) is not None:
            values.append(match.group(1).replace("''", "'"))
        elif match.group(2) is not None:
            values.append(match.group(2))
    return values


def _simple_filter_checks(sql: str, table: str, columns: list[str]) -> list[tuple[str, str, str]]:
    aliases = _sql_aliases_for_table(sql, table)
    alias_alt = "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
    checks: list[tuple[str, str, str]] = []
    for col in columns:
        pattern = re.compile(
            r"(?<![\w.])(?:(?:\"?(?:" + alias_alt + r")\"?\.))?\"?"
            + re.escape(col)
            + r"\"?\s*(?P<op>=|LIKE|ILIKE)\s*(?P<lit>'(?:''|[^'])*'|-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        )
        for match in pattern.finditer(sql):
            op = match.group("op").upper()
            literal = match.group("lit")
            if (col, op, literal) not in checks:
                checks.append((col, op, literal))
        if len(checks) >= 8:
            break
    return checks[:8]


def _resolved_hint_values(entity_hints: str) -> dict[tuple[str, str], set[str]]:
    text = str(entity_hints or "")
    resolved: dict[tuple[str, str], set[str]] = {}
    for match in _HINT_RESOLVED_RE.finditer(text):
        table = match.group("table").strip().lower()
        column = match.group("column").strip().lower()
        op = re.sub(r"\s+", " ", match.group("op").strip().lower())
        start = match.end()
        if op.startswith("in") or "one of" in op:
            end = _find_closing_paren(text, start)
            segment = text[start : end if end != -1 else start + 400]
        else:
            ends = [
                pos for pos in (
                    text.find(" ->", start),
                    text.find("\n", start),
                    text.find(" AND ", start),
                    text.find(" and ", start),
                )
                if pos != -1
            ]
            end = min(ends) if ends else min(len(text), start + 300)
            segment = text[start:end]
        values = [
            raw.replace("''", "'")
            for raw in re.findall(r"'((?:''|[^'])*)'", segment)
        ]
        if values:
            resolved.setdefault((table, column), set()).update(
                _normalize_resolved_value(value)
                for value in values
                if str(value).strip()
            )
    for line in text.splitlines():
        table_match = re.match(r"\s*-\s*Mention\s+.*?\s+in\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", line)
        if not table_match or "related" not in line.lower():
            continue
        table = table_match.group(1).lower()
        for related in re.finditer(r"'((?:''|[^'])*)'\s+has\s+([^;]+)", line, re.IGNORECASE):
            segment = related.group(2)
            for field_match in re.finditer(
                r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*('(?:''|[^'])*'|-?\d+(?:\.\d+)?|[^,\s]+)",
                segment,
            ):
                field = field_match.group(1).lower()
                raw = field_match.group(2).strip()
                if raw.startswith("'") and raw.endswith("'"):
                    raw = raw[1:-1].replace("''", "'")
                if raw:
                    resolved.setdefault((table, field), set()).add(_normalize_resolved_value(raw))
    return resolved


def _sql_aliases_for_table(sql: str, table: str) -> set[str]:
    aliases = {table.lower()}
    pattern = re.compile(
        r"\b(?:from|join)\s+\"?"
        + re.escape(table)
        + r"\"?(?:\s+(?:as\s+)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?)?",
        re.IGNORECASE,
    )
    for match in pattern.finditer(sql):
        alias = (match.group(1) or "").strip().lower()
        if alias and alias not in _SQL_KEYWORDS:
            aliases.add(alias)
    return aliases


def _like_pattern_matches(pattern: str, value: str) -> bool:
    regex = "^" + "".join(
        ".*" if ch == "%" else "." if ch == "_" else re.escape(ch)
        for ch in pattern
    ) + "$"
    return bool(re.match(regex, value, re.IGNORECASE | re.DOTALL))


def _literal_matches_resolved(op: str, literal: str, allowed: set[str]) -> bool:
    normalized = _normalize_resolved_value(literal)
    if op == "=":
        return normalized in allowed
    if op in {"like", "ilike"}:
        return any(_like_pattern_matches(normalized, value) for value in allowed)
    if op in {"in", "not in"}:
        return normalized in allowed
    return True


def _nearest_from_table(sql: str, position: int) -> str:
    prefix = sql[:position]
    matches = list(
        re.finditer(
            r"\b(?:from|join)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?",
            prefix,
            re.IGNORECASE,
        )
    )
    if not matches:
        return ""
    return str(matches[-1].group(1) or "").lower()


def _question_names_literal(question: str, literal: str) -> bool:
    text = _normalize_resolved_value(question)
    needle = _normalize_resolved_value(literal)
    if not text or not needle:
        return False
    candidates = [needle]
    core = re.sub(r"\s*\([^)]*\)\s*$", "", needle).strip()
    if core and core != needle:
        candidates.append(core)
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])", text)
        for candidate in candidates
    )


def resolved_hint_tables(entity_hints: str) -> set[str]:
    return {table for table, _ in _resolved_hint_values(entity_hints).keys()}


def resolved_hint_values(entity_hints: str) -> dict[tuple[str, str], set[str]]:
    return _resolved_hint_values(entity_hints)


def sql_measure_hint_issue(sql: str, entity_hints: str) -> str:
    """Require SQL to use the table/timestamps called out by a measure hint."""
    if not sql or not entity_hints:
        return ""
    scrubbed = _strip_single_quoted_segments(sql)
    referenced = {table.lower() for table in _extract_table_references(scrubbed)}
    for line in str(entity_hints).splitlines():
        match = re.match(
            r"\s*-\s*Measure hint: compute .*? from ([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*) "
            r"and \1\.([A-Za-z_][A-Za-z0-9_]*)",
            line,
            re.IGNORECASE,
        )
        if not match:
            continue
        table = match.group(1).lower()
        start_column = match.group(2)
        stop_column = match.group(3)
        if table not in referenced:
            return (
                f"SQL must compute the requested duration from {table}.{start_column} and "
                f"{table}.{stop_column} instead of substituting another table's timestamps"
            )
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(start_column)}(?![A-Za-z0-9_])", scrubbed, re.IGNORECASE) or not re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(stop_column)}(?![A-Za-z0-9_])", scrubbed, re.IGNORECASE
        ):
            return (
                f"SQL must compute the requested duration from {table}.{start_column} and "
                f"{table}.{stop_column}"
            )
    return ""


def sql_required_value_issue(sql: str, required_filters: list[dict[str, Any]] | None) -> str:
    """Require SQL to filter on values bound from a previous dependent step."""
    if not sql or not required_filters:
        return ""
    scrubbed = _strip_single_quoted_segments(sql)
    referenced = {table.lower() for table in _extract_table_references(scrubbed)}
    for requirement in required_filters:
        if not isinstance(requirement, dict):
            continue
        table = str(requirement.get("table") or "").strip().lower()
        column = str(requirement.get("column") or "").strip().lower()
        values = {
            _normalize_resolved_value(value)
            for value in (requirement.get("values") or [])
            if str(value).strip()
        }
        if not table or not column or not values:
            continue
        rendered_values = ", ".join(sorted(values)[:3])
        if table not in referenced:
            return (
                f"SQL must filter {table}.{column} using the bound previous-result value(s) "
                f"({rendered_values})"
            )
        aliases = _sql_aliases_for_table(sql, table)
        alias_alt = "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
        pattern = re.compile(
            r"(?<![\w.\"])(?:(?:lower|upper)\s*\(\s*)?"
            r"(?:(?P<qual>\"?(?:" + alias_alt + r")\"?)\s*\.\s*)?"
            r"\"?" + re.escape(column) + r"\"?\s*(?:\)\s*)?"
            r"(?P<op>=|IN\s*\()\s*",
            re.IGNORECASE,
        )
        satisfied = False
        for match in pattern.finditer(sql):
            qualifier = str(match.group("qual") or "").strip('" ').lower()
            if not qualifier and _nearest_from_table(sql, match.start()) != table:
                continue
            op = re.sub(r"\s+", " ", match.group("op").strip().lower())
            tail = sql[match.end():]
            if op == "in (":
                close = _find_closing_paren(tail, 0)
                segment = tail[: close if close != -1 else len(tail)]
            else:
                literal_match = re.match(r"\s*(?:'((?:''|[^'])*)'|(-?\d+(?:\.\d+)?))", tail)
                if not literal_match:
                    continue
                segment = literal_match.group(0)
            literals = _extract_literals(segment)
            if any(_normalize_resolved_value(literal) in values for literal in literals):
                satisfied = True
                break
        if not satisfied:
            return (
                f"SQL must filter {table}.{column} using the bound previous-result value(s) "
                f"({rendered_values})"
            )
    return ""


def sql_resolved_value_issue(sql: str, entity_hints: str, *, question: str = "") -> str:
    """Flag SQL filters that contradict stored values resolved in entity hints."""
    if not sql or not entity_hints:
        return ""
    resolved = _resolved_hint_values(entity_hints)
    if not resolved:
        return ""
    referenced = {table.lower() for table in _extract_table_references(sql)}
    if not referenced:
        return ""
    for (table, column), allowed in sorted(resolved.items()):
        if table not in referenced or not allowed:
            continue
        aliases = _sql_aliases_for_table(sql, table)
        alias_alt = "|".join(
            re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)
        )
        column_pattern = re.compile(
            r"(?<![\w.\"])(?:(?:lower|upper)\s*\(\s*)?"
            r"(?:(?P<qual>\"?(?:" + alias_alt + r")\"?)\s*\.\s*)?"
            r"\"?" + re.escape(column) + r"\"?\s*(?:\)\s*)?"
            r"(?P<op>!=|<>|=|NOT\s+IN\s*\(|IN\s*\(|NOT\s+ILIKE|NOT\s+LIKE|ILIKE|LIKE)\s*",
            re.IGNORECASE,
        )
        for match in column_pattern.finditer(sql):
            qualifier = str(match.group("qual") or "").strip('" ').lower()
            if not qualifier and _nearest_from_table(sql, match.start()) != table:
                continue
            op = re.sub(r"\s+", " ", match.group("op").strip().lower())
            if op in {"!=", "<>", "not in (", "not ilike", "not like"}:
                continue
            tail = sql[match.end():]
            if op in {"in (", "not in ("}:
                close = _find_closing_paren(tail, 0)
                segment = tail[: close if close != -1 else len(tail)]
                literals = _extract_literals(segment)
                if not literals:
                    continue
                for literal in literals:
                    if _question_names_literal(question, literal):
                        continue
                    if not _literal_matches_resolved("in", literal, allowed):
                        return (
                            f"SQL filters {table}.{column} with {literal!r}, which conflicts "
                            f"with resolved stored value(s): {', '.join(sorted(allowed)[:5])}"
                        )
                continue
            literal_match = re.match(
                r"\s*(?:'((?:''|[^'])*)'|(-?\d+(?:\.\d+)?))",
                tail,
            )
            if not literal_match:
                continue
            literal = (
                literal_match.group(1).replace("''", "'")
                if literal_match.group(1) is not None
                else literal_match.group(2)
            )
            if _question_names_literal(question, literal):
                continue
            normalized_op = "=" if op == "=" else op
            if not _literal_matches_resolved(normalized_op, literal, allowed):
                return (
                    f"SQL filters {table}.{column} with {literal!r}, which conflicts "
                    f"with resolved stored value(s): {', '.join(sorted(allowed)[:5])}"
                )
    return ""


def _temporal_row_number_issue(sql: str) -> str:
    """Detect ranking CTEs that expose unfiltered ROW_NUMBER rows to a join/count."""
    scrubbed = _strip_single_quoted_segments(sql)
    if not re.search(r"\brow_number\s*\(", scrubbed, re.IGNORECASE):
        return ""
    cte_pattern = re.compile(
        r'(?:\bwith\b(?:\s+recursive\b)?|,)\s*(?:"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))\s+as\s*\(',
        re.IGNORECASE,
    )
    cte_bodies: dict[str, tuple[int, int, str]] = {}
    for match in cte_pattern.finditer(scrubbed):
        name = (match.group(1) or match.group(2) or "").strip().lower()
        if not name:
            continue
        close = _find_closing_paren(scrubbed, match.end())
        if close == -1:
            continue
        cte_bodies[name] = (match.start(), close, scrubbed[match.end():close])
    for name, (start, end, body) in cte_bodies.items():
        alias_match = re.search(
            r"\brow_number\s*\(\s*\)\s*over\s*\((?:[^()]|\([^()]*\))*\)\s*(?:as\s+)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?",
            body,
            re.IGNORECASE,
        )
        if not alias_match:
            continue
        if len(re.findall(r"\brow_number\s*\(", body, re.IGNORECASE)) > 1:
            continue
        rn_alias = alias_match.group(1).lower()
        if re.search(
            rf'\b(?:where|qualify)\b[\s\S]{{0,300}}?\b{re.escape(rn_alias)}\b\s*(?:=|<|>|<=|>=|in\b)',
            body,
            re.IGNORECASE,
        ):
            continue
        ref_pattern = re.compile(
            rf'\b(?:from|join)\s+"?{re.escape(name)}"?(?:\s+(?:as\s+)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?)?',
            re.IGNORECASE,
        )
        for ref in ref_pattern.finditer(scrubbed):
            if start <= ref.start() <= end:
                continue
            alias = (ref.group(1) or "").strip().lower()
            if not alias or alias in _SQL_KEYWORDS:
                alias = name
            tail = scrubbed[ref.end():]
            if not re.search(
                rf"\b(?:{re.escape(alias)}\.)?{re.escape(rn_alias)}\b\s*(?:=|<|>|<=|>=|in\b)",
                tail[:1200],
                re.IGNORECASE,
            ):
                return (
                    f"baseline/ranking CTE {name} exposes ROW_NUMBER as {rn_alias} but is used "
                    "without filtering it to the earliest/latest row (rn = 1)"
                )
    return ""


def sql_semantic_issue(sql: str, question: str) -> str:
    """Return a short issue description for common semantic SQL generation errors."""
    q = str(question or "").lower()
    row_number_issue = _temporal_row_number_issue(sql)
    if row_number_issue:
        return row_number_issue
    select_lists_with_depth = _select_lists(sql)
    select_lists = [items for _depth, items in select_lists_with_depth]
    top_level_lists = [items for depth, items in select_lists_with_depth if depth == 0]
    final_select_items = (
        top_level_lists[-1] if top_level_lists else (select_lists[-1] if select_lists else [])
    )
    if _NUMERIC_VARCHAR_CAST_RE.search(sql):
        return (
            "numeric results are cast to VARCHAR/TEXT; keep numeric values numeric and "
            "let the application format them"
        )
    if final_select_items and all(_select_item_is_constant(item) for item in final_select_items):
        return (
            "the query returns only constant literal values instead of computed columns "
            "from the provided tables; select real table columns or aggregates"
        )
    for items in select_lists:
        aliases: dict[str, int] = {}
        for item in items:
            _, alias = _strip_select_alias(item)
            if alias:
                key = alias.lower()
                aliases[key] = aliases.get(key, 0) + 1
        dupes = sorted(name for name, count in aliases.items() if count > 1)
        if dupes:
            return (
                "duplicate output/column aliases in one SELECT list: "
                + ", ".join(dupes[:3])
                + "; use distinct aliases and separate expressions for each requested fact"
            )
    final_items = final_select_items
    if len(final_items) >= 2 and re.search(
        r"\b(compare|comparison|versus|vs\.?|difference|higher|lower|greater|smaller)\b", q
    ):
        normalized: dict[str, int] = {}
        for item in final_items:
            expr, _ = _strip_select_alias(item)
            norm = re.sub(r"\s+", " ", expr).strip().lower()
            if norm:
                normalized[norm] = normalized.get(norm, 0) + 1
        if any(count > 1 for count in normalized.values()):
            return (
                "the compared result columns use identical expressions; compute each "
                "compared group with its own distinct filter/aggregation"
            )
    unrequested_code = re.search(
        r"(?<![\w.])(?:(?:\"?[A-Za-z_][A-Za-z0-9_]*\"?)\.)?"
        r"\"?(?P<col>(?:reason)?code)\"?\s*(?:=|IN\s*\(|LIKE|ILIKE)\s*"
        r"(?P<lit>'(?:''|[^'])*'|-?\d+(?:\.\d+)?)",
        sql,
        re.IGNORECASE,
    )
    if unrequested_code and not re.search(
        r"\b(?:codes?|reason\s*codes?|icd(?:-?\d+)?|rxnorm|loinc|snomed|cpt|ndc)\b",
        q,
    ):
        literal = unrequested_code.group("lit").strip("'").replace("''", "'")
        if literal and not re.search(rf"(?<![\w.]){re.escape(literal.lower())}(?![\w.])", q):
            return (
                "SQL filters a code/reasoncode column with an unrequested literal; "
                "do not add numeric or code filters when the question only names a description/value "
                "(use the exact resolved description/value and remove extra code filters)"
            )
    if re.search(r"\baverage\b.{0,70}\bper\b", q) and re.search(r"\bavg\s*\(", sql, re.IGNORECASE):
        if "/" not in sql:
            return (
                "the question asks for an average per unit/transaction; divide the relevant total "
                "numerator by the matching denominator rather than averaging only the numerator column"
            )
    if re.search(r"\b(most recent|latest|earliest)\b", q) and re.search(
        r"\b(observation|observations|reading|readings|measurement|measurements|value|values)\b", q
    ):
        lowered_sql = sql.lower()
        if re.search(r"\b(?:first|last|any_value)\s*\(", lowered_sql):
            return (
                "temporal measurement selection uses FIRST/LAST/ANY_VALUE; select the value "
                "from the row with the earliest/latest date using a join or window function"
            )
        has_date_selection = bool(
            re.search(
                r"\b(?:row_number|rank|dense_rank|first_value|last_value|arg_min|arg_max|qualify)\b"
                r"|\b(?:min|max)\s*\([^)]*\b(?:date|time|timestamp|start|stop)\b"
                r"|\b(?:order|partition)\s+by\b[^;]{0,120}\b(?:date|time|timestamp|start|stop)\b",
                lowered_sql,
            )
        )
        if not has_date_selection and re.search(
            r"\b(?:max|min)\s*\(\s*(?:case\b[\s\S]{0,160}?\bthen\s*)?"
            r"(?:(?:try_)?cast\s*\(\s*)?[\w.\"]*\b(?:values?|readings?|measurements?)\b",
            lowered_sql,
        ):
            return (
                "temporal measurement selection aggregates the value with MIN/MAX(value) without a "
                "date-ordered selection; select the measurement value on the row with the earliest/latest "
                "date using arg_min/arg_max, a correlated subquery, join-back, or window function instead"
            )
    return ""


def question_expects_multiple_values(question: str) -> bool:
    q = str(question or "")
    if len(q) < 12:
        return False
    return bool(re.search(r"\b(?:and|versus|vs\.?|both)\b", q, re.IGNORECASE))


def _is_zeroish_result_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        try:
            return float(value) == 0.0
        except Exception:
            return False
    return str(value).strip().lower() in {"", "0", "0.0", "none", "null"}


def classify_result_problem(result: dict[str, Any] | None, question: str = "") -> str:
    if result is None:
        return "execution_error"
    rows = list(result.get("rows") or [])
    columns = [str(c) for c in (result.get("columns") or [])]
    if not rows:
        return "empty_result"
    if columns and all(all(row.get(col) is None for row in rows) for col in columns):
        return "all_null_result"
    if _has_non_finite_result(result):
        return "non_finite_result"
    if columns and all(
        all(_is_zeroish_result_value(row.get(col)) for col in columns)
        for row in rows
    ):
        return "zero_result"
    if len(rows) > 1 and len(columns) >= 2 and re.search(
        r"\b(?:compare|comparison|versus|vs\.?)\b", str(question or ""), re.IGNORECASE
    ) and re.search(
        r"\b(?:average|avg|mean|sum|total)\b", str(question or ""), re.IGNORECASE
    ) and not re.search(r"\b(?:by|per|each)\b", str(question or ""), re.IGNORECASE):
        return "unexpected_multi_row_result"
    if len(rows) == 1 and len(columns) >= 2 and question_expects_multiple_values(question):
        if any(rows[0].get(col) is None for col in columns):
            return "missing_values"
    return ""


class DuckDBSQLTool:
    def __init__(self, db_path=None):
        if db_path is None:
            from backend.config import DUCKDB_PATH

            db_path = DUCKDB_PATH
        self.db_path = str(db_path)

    def execute_read_only(
        self,
        sql: str,
        *,
        max_rows: int = 200,
        allowed_tables: set[str] | None = None,
        timeout_s: float | None = 20.0,
    ) -> dict[str, Any]:
        v = validate_read_only_sql(sql, allowed_tables=allowed_tables)
        if not v.ok:
            raise ValueError(v.reason)
        timer: threading.Timer | None = None
        timed_out = threading.Event()
        try:
            with open_duckdb(self.db_path, read_only=True) as conn:
                conn.execute("SET enable_progress_bar=false")
                try:
                    conn.execute("PRAGMA threads=2")
                except Exception:
                    pass
                effective_timeout = 20.0 if timeout_s is None else float(timeout_s)
                if effective_timeout > 0:
                    def interrupt() -> None:
                        timed_out.set()
                        try:
                            conn.interrupt()
                        except Exception:
                            pass

                    timer = threading.Timer(effective_timeout, interrupt)
                    timer.daemon = True
                    timer.start()
                rel = conn.execute(v.normalized_sql)
                cols = [d[0] for d in rel.description] if rel.description else []
                fetched = rel.fetchmany(max(1, int(max_rows)) + 1)
                truncated = len(fetched) > max(1, int(max_rows))
                rows = fetched[: max(1, int(max_rows))]
                result_rows = [
                    {str(col): _json_safe_value(value) for col, value in zip(cols, row)}
                    for row in rows
                ]
                return {
                    "columns": cols,
                    "rows": result_rows,
                    "row_count": len(result_rows),
                    "truncated": truncated,
                    "sql": v.normalized_sql,
                }
        except Exception as exc:
            if timed_out.is_set():
                raise TimeoutError(f"SQL execution exceeded {timeout_s}s") from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()

    def explain_read_only(
        self,
        sql: str,
        *,
        allowed_tables: set[str] | None = None,
        timeout_s: float = 4.0,
    ) -> dict[str, Any]:
        """Bind and plan a query with DuckDB without executing it."""
        validation = validate_read_only_sql(sql, allowed_tables=allowed_tables)
        if not validation.ok:
            return {"ok": False, "error": validation.reason, "has_cross_product": False, "plan": ""}
        timer: threading.Timer | None = None
        timed_out = threading.Event()
        try:
            with open_duckdb(self.db_path, read_only=True) as conn:
                if timeout_s and timeout_s > 0:
                    def interrupt() -> None:
                        timed_out.set()
                        try:
                            conn.interrupt()
                        except Exception:
                            pass

                    timer = threading.Timer(float(timeout_s), interrupt)
                    timer.daemon = True
                    timer.start()
                rel = conn.execute("EXPLAIN " + validation.normalized_sql)
                rows = rel.fetchall() if rel.description else []
                plan = "\n".join(" ".join(str(value) for value in row) for row in rows)
                has_cross_product = bool(
                    re.search(r"\bCROSS_PRODUCT\b|\bCROSS\s+JOIN\b", plan, re.IGNORECASE)
                )
                scrubbed = _strip_single_quoted_segments(validation.normalized_sql)
                ctes = _extract_cte_names(scrubbed)
                base_tables = _extract_table_references(scrubbed) - ctes
                has_join_condition = bool(
                    re.search(r"\b(?:join|using|on)\b[\s\S]*?\b(?:on|using)\b", scrubbed, re.IGNORECASE)
                )
                has_aggregate = bool(
                    re.search(r"\b(?:count|sum|avg|min|max)\s*\(", scrubbed, re.IGNORECASE)
                )
                suspicious_cross_product = bool(
                    has_cross_product
                    and len(base_tables) >= 2
                    and not has_join_condition
                    and not has_aggregate
                )
                return {
                    "ok": True,
                    "error": "",
                    "has_cross_product": has_cross_product,
                    "suspicious_cross_product": suspicious_cross_product,
                    "plan": plan[:4000],
                }
        except Exception as exc:
            if timed_out.is_set():
                return {
                    "ok": False,
                    "error": f"query planning timed out after {timeout_s:g}s",
                    "has_cross_product": False,
                    "plan": "",
                }
            return {
                "ok": False,
                "error": str(exc).strip() or exc.__class__.__name__,
                "has_cross_product": False,
                "plan": "",
            }
        finally:
            if timer is not None:
                timer.cancel()

    def diagnose_result(
        self,
        sql: str,
        schema_cards: list[dict[str, Any]],
        *,
        result: dict[str, Any] | None = None,
        allowed_tables: set[str] | None = None,
    ) -> str:
        """Collect bounded read-only facts to guide a focused SQL repair."""
        cards_by_table = {
            str(c.get("table_name") or "").lower(): c
            for c in schema_cards
            if c.get("table_name")
        }
        refs = _extract_table_references(_strip_single_quoted_segments(sql))
        lines: list[str] = []
        for table in sorted(refs):
            card = cards_by_table.get(table)
            if card is None:
                continue
            if allowed_tables is not None and table not in {str(t).lower() for t in allowed_tables}:
                continue
            quoted = table.replace('"', '""')
            try:
                count_result = self.execute_read_only(
                    f'SELECT COUNT(*) AS row_count FROM "{quoted}"',
                    max_rows=2,
                    allowed_tables=allowed_tables,
                    timeout_s=10.0,
                )
                rows = count_result.get("rows") or []
                if rows:
                    lines.append(f"Table {table} row_count={rows[0].get('row_count')}")
            except Exception:
                pass
            columns = [str(c) for c in (card.get("column_names") or [])]
            referenced_columns = [
                col for col in columns
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(col)}(?![A-Za-z0-9_])", sql, re.IGNORECASE)
            ][:3]
            for col in referenced_columns:
                try:
                    col_safe = col.replace('"', '""')
                    values = self.execute_read_only(
                        f'SELECT "{col_safe}" AS value, COUNT(*) AS n FROM "{quoted}" '
                        f'WHERE "{col_safe}" IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 5',
                        max_rows=5,
                        allowed_tables=allowed_tables,
                        timeout_s=10.0,
                    )
                    vals = [
                        f"{row.get('value')!s}({row.get('n')})"
                        for row in (values.get("rows") or [])
                    ]
                    non_null = self.execute_read_only(
                        f'SELECT COUNT("{col_safe}") AS non_null FROM "{quoted}"',
                        max_rows=2,
                        allowed_tables=allowed_tables,
                        timeout_s=10.0,
                    )
                    nn = (non_null.get("rows") or [{}])[0].get("non_null")
                    lines.append(
                        f"Column {table}.{col} non_null={nn}; top_values=[{', '.join(v[:80] for v in vals)}]"
                    )
                except Exception:
                    continue
            for col, op, literal in _simple_filter_checks(sql, table, columns):
                try:
                    col_safe = col.replace('"', '""')
                    count_result = self.execute_read_only(
                        f'SELECT COUNT(*) AS n FROM "{quoted}" '
                        f'WHERE "{col_safe}" {op} {literal}',
                        max_rows=2,
                        allowed_tables=allowed_tables,
                        timeout_s=4.0,
                    )
                    rows = count_result.get("rows") or []
                    if rows:
                        lines.append(
                            f"Filter {table}.{col} {op} {literal} matched {rows[0].get('n')} row(s)"
                        )
                except Exception:
                    continue
        if result is not None:
            try:
                lines.append(
                    "Previous result: columns=" + ", ".join(str(c) for c in (result.get("columns") or []))
                    + f"; row_count={result.get('row_count', len(result.get('rows') or []))}"
                )
            except Exception:
                pass
        return "\n".join(lines)[:4000]

    async def answer_with_sql(self, *, question: str, schema_cards: list[dict[str, Any]], llm_client) -> dict[str, Any]:
        allowed_tables = {str(c.get("table_name")) for c in schema_cards if c.get("table_name")}
        rel_text = relationships_prompt(schema_cards)
        prompt = (
            "Generate a single read-only DuckDB SQL query (SELECT/WITH only) to answer the question. "
            "Use only the listed tables/columns. Join tables with explicit JOIN ... ON clauses when a question spans multiple tables. "
            "Return all requested facts in one result row when possible. "
            "Return SQL only.\n\n"
            f"Question: {question}\n\nTables:\n{_schema_cards_to_prompt(schema_cards)}"
            + (f"\n\nLikely joins:\n{rel_text}" if rel_text else "")
            + "\n\nSQL:"
        )
        resp = await llm_client.chat_completion(
            messages=[{"role": "system", "content": SQL_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1200,
            enable_thinking=False,
        )
        sql = resp.content.strip().strip('`')
        sql = re.sub(r"^sql\s*", "", sql, flags=re.IGNORECASE).strip()
        try:
            validation = validate_read_only_sql(sql, allowed_tables=allowed_tables)
            if not validation.ok:
                raise ValueError(validation.reason)
            sql = validation.normalized_sql
            result = self.execute_read_only(sql, allowed_tables=allowed_tables)
            problem = classify_result_problem(result, question)
            if problem:
                raise ValueError(f"problematic result: {problem}")
            return {"ok": True, "sql": sql, "result": result, "attempts": 1}
        except Exception as e:
            diagnostics = ""
            try:
                diagnostics = self.diagnose_result(sql, schema_cards, allowed_tables=allowed_tables)
            except Exception:
                diagnostics = ""
            fix_prompt = (
                f"The previous SQL failed with error or problem: {e}\n"
                f"Question: {question}\nTables:\n{_schema_cards_to_prompt(schema_cards)}"
                + (f"\n\nLikely joins:\n{rel_text}" if rel_text else "")
                + (f"\n\nDiagnostics:\n{diagnostics}" if diagnostics else "")
                + f"\nPrevious SQL:\n{sql}\n"
                "Return corrected read-only SQL only."
            )
            resp2 = await llm_client.chat_completion(
                messages=[{"role": "system", "content": SQL_SYSTEM_PROMPT}, {"role": "user", "content": fix_prompt}],
                temperature=0.0,
                max_tokens=1200,
                enable_thinking=False,
            )
            sql2 = resp2.content.strip().strip('`')
            sql2 = re.sub(r"^sql\s*", "", sql2, flags=re.IGNORECASE).strip()
            validation2 = validate_read_only_sql(sql2, allowed_tables=allowed_tables)
            if not validation2.ok:
                raise ValueError(validation2.reason)
            sql2 = validation2.normalized_sql
            result2 = self.execute_read_only(sql2, allowed_tables=allowed_tables)
            return {"ok": True, "sql": sql2, "result": result2, "attempts": 2, "first_error": str(e)}
