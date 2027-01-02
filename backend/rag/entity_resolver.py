from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from backend.rag.sql_tool import DuckDBSQLTool


_ENTITY_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "how",
    "many", "much", "were", "was", "are", "is", "does", "did", "has", "have", "had",
    "will", "would", "should", "could", "can", "may", "might", "must",
    "of", "in", "to", "a", "an", "on", "at", "as", "by", "it", "its", "our", "your",
    "their", "them", "they", "there", "we", "you", "who", "whom", "whose",
    "type", "types", "counts", "totals", "sums", "averages", "positive", "negative", "tested",
    "test", "tests", "testing", "result", "results",
    "patient", "patients", "clinical", "clinic", "record", "records", "documented",
    "document", "report", "reports", "list", "show", "give", "find", "count",
    "total", "number", "average", "avg", "mean", "percent", "percentage", "ratio",
    "most", "least", "recent", "latest", "earliest", "first", "last", "date",
    "dates", "year", "years", "day", "days", "time", "times", "new", "active",
    "stopped", "all", "any", "their", "there", "they", "them", "been", "being",
    "into", "over", "under", "than", "then", "also", "only", "more", "less",
    "or", "disorder", "disorders", "finding", "findings", "situation", "situations",
    "procedure", "procedures", "observation", "observations", "diagnosis",
    "diagnoses", "medication", "medications", "condition", "conditions",
    "encounter", "encounters", "reading", "readings", "value", "values",
    "prescribed", "recorded", "documented", "between",
    "among", "across", "within", "about", "based", "summarize", "calculate",
    "compare", "comparison", "distribution", "frequency", "frequently", "common",
    "using", "used", "per", "vs", "versus",
    "work", "works", "permit", "permits", "job", "jobs", "building", "buildings",
    "status", "statuses", "issued", "issuance", "application", "applications",
    "project", "projects", "address", "addresses", "street", "streets", "city",
    "state", "zip", "postal", "county", "borough", "district", "name", "names",
    "description", "desc", "code", "codes", "class", "category", "categories",
    "amount", "amounts", "price", "cost", "fee", "fees", "line", "lines",
    "row", "rows", "item", "items", "entry", "entries", "file", "files",
    "table", "tables", "sheet", "sheets", "dataset", "datasets", "data",
    "vendor", "vendors", "customer", "customers", "supplier", "suppliers",
    "invoice", "invoices", "transaction", "transactions", "payment", "payments",
}

_ENTITY_COLUMN_RE = re.compile(
    r"(name|first|last|description|desc|title|vendor|patient|provider|city|state|"
    r"organization|organisation|payer|medication|condition|diagnosis|procedure|reason|"
    r"type|class|status|code|category|address|country|county|maker|manufacturer)$",
    re.IGNORECASE,
)
_ROW_ID_COLUMN_RE = re.compile(r"^(?:id|.*_id|.*id)$", re.IGNORECASE)

_CONCEPT_SINGLE_STOPWORDS = {
    "blood", "pressure", "body", "mass", "index", "value", "values", "level",
    "levels", "type", "types", "status", "class", "category", "group", "range",
    "number", "numbers", "score", "count", "counts", "rows", "columns", "month",
    "months", "week", "weeks", "today", "current", "currently", "relative",
    "higher", "lower", "greater", "smaller", "larger", "longest", "shortest",
    "highest", "lowest", "largest", "smallest", "oldest", "youngest", "living",
    "deceased", "born", "started", "ended", "recorded", "prescribed",
    "documented", "diagnosed", "registered", "performed", "compared",
    "comparison", "average", "averages", "duration", "durations", "observation",
    "observations", "diagnosis", "diagnoses", "medication", "medications",
    "condition", "conditions", "encounter", "encounters", "procedure",
    "procedures", "allergy", "allergies", "careplan", "careplans", "patient",
    "patients", "clinic", "clinical", "record", "records", "percent",
    "percentage", "distribution", "across", "between", "among", "during",
    "before", "after", "later", "earlier", "most", "least", "recent", "latest",
    "earliest", "date", "dates", "year", "years", "period", "periods",
    "work", "works", "permit", "permits", "job", "jobs", "building",
    "buildings", "issued", "issuance", "application", "applications",
    "project", "projects", "address", "addresses", "street", "streets",
    "city", "state", "zip", "postal", "county", "borough", "district",
    "description", "desc", "code", "codes", "categories", "amount", "amounts",
    "price", "cost", "fee", "fees", "line", "lines", "item", "items", "entry",
    "entries", "file", "files", "table", "tables", "sheet", "sheets",
    "dataset", "datasets", "data", "vendor", "vendors", "customer", "customers",
    "supplier", "suppliers", "invoice", "invoices", "transaction", "transactions",
    "payment", "payments",
}

_ROLE_PATTERNS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"\bdiagnos(?:e|ed|es|is|tic)\b|\bcondition(?:s)?\b", re.I), re.compile(r"condition|diagnos|problem|icd", re.I)),
    (re.compile(r"\bprescrib(?:e|ed|es|ing|tion)?\b|\bmedication(?:s)?\b", re.I), re.compile(r"medication|prescription|drug|rx", re.I)),
    (re.compile(r"\bencounter(?:s)?\b|\bvisit(?:s)?\b", re.I), re.compile(r"encounter|visit|appointment", re.I)),
    (re.compile(r"\bobservation(?:s)?\b|\bmeasurement(?:s)?\b|\breading(?:s)?\b", re.I), re.compile(r"observation|measurement|lab|vital", re.I)),
    (re.compile(r"\bprocedure(?:s)?\b|\bsurgery\b", re.I), re.compile(r"procedure|service|surgery", re.I)),
    (re.compile(r"\ballerg(?:y|ies|ic)\b", re.I), re.compile(r"allerg", re.I)),
    (re.compile(r"\bcare\s*plans?\b", re.I), re.compile(r"care_?plan", re.I)),
    (re.compile(r"\binvoice(?:s)?\b|\bbill(?:s|ed|ing)?\b", re.I), re.compile(r"invoice|bill", re.I)),
    (re.compile(r"\bpayment(?:s)?\b|\btransaction(?:s)?\b", re.I), re.compile(r"payment|transaction", re.I)),
    (re.compile(r"\border(?:s)?\b|\bpurchase(?:s)?\b", re.I), re.compile(r"order|purchase", re.I)),
    (re.compile(r"\bcustomer(?:s)?\b|\bclient(?:s)?\b", re.I), re.compile(r"customer|client", re.I)),
    (re.compile(r"\bvendor(?:s)?\b|\bsupplier(?:s)?\b", re.I), re.compile(r"vendor|supplier", re.I)),
]


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalize_value(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


_IDENTIFIER_MENTION_RE = re.compile(
    r"\b(?:"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|(?=[A-Za-z0-9_-]{4,}\b)(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+"
    r"|\d{5,}"
    r")\b"
)


def _collect_mentions(query: str, entity_names: list[Any] | None) -> tuple[list[str], bool]:
    mentions: list[str] = []

    def add(value: Any) -> None:
        text = _clean_text(value).strip(" \"'`“”‘’")
        if len(text) < 3:
            return
        low = text.lower()
        if low in _ENTITY_STOPWORDS:
            return
        if any(existing.lower() == low for existing in mentions):
            return
        mentions.append(text)

    for item in entity_names or []:
        if isinstance(item, (list, tuple)):
            for sub in item:
                add(sub)
        else:
            add(item)
    query_text = str(query or "")
    for m in re.finditer(r'"([^"]{3,120})"|\'([^\']{3,120})\'', query_text):
        add(m.group(1) or m.group(2))
    for m in _IDENTIFIER_MENTION_RE.finditer(query_text):
        add(m.group(0))
    explicit = bool(mentions)
    if not mentions:
        # Fallback for callers without router entities: mixed-case names and
        # identifiers (excluding bare years/dates).
        for m in re.finditer(r"\b(?:[A-Z][a-z]+[A-Za-z0-9]*|[A-Za-z]+\d+[A-Za-z0-9]*)\b", query_text):
            token = m.group(0)
            low = token.lower()
            if re.fullmatch(r"\d{4}", low) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", low):
                continue
            if m.start() == 0 and not any(ch.isdigit() for ch in token):
                continue
            add(token)
    return mentions[:8], explicit


def _extract_mentions(query: str, entity_names: list[Any] | None) -> list[str]:
    return _collect_mentions(query, entity_names)[0]


def _extract_concept_phrases(query: str) -> list[str]:
    phrases: list[str] = []
    seen: set[str] = set()
    acronyms = {
        match.group(1).lower()
        for match in re.finditer(r"\(([A-Z][A-Z0-9]{1,})\)", str(query or ""))
    }

    def add(phrase: str) -> None:
        text = _clean_text(phrase).lower()
        if len(text) < 2 or text in seen or text in acronyms:
            return
        if text in _ENTITY_STOPWORDS or text in _CONCEPT_SINGLE_STOPWORDS:
            return
        seen.add(text)
        phrases.append(text)

    for segment in re.split(r"[,;?.!()\[\]/]+", str(query or "")):
        tokens = re.findall(r"[a-z0-9]+", segment.lower())
        buffers: list[list[str]] = []
        current: list[str] = []
        for token in tokens:
            if token in _ENTITY_STOPWORDS or len(token) < 2:
                if current:
                    buffers.append(current)
                    current = []
                continue
            current.append(token)
        if current:
            buffers.append(current)
        for content in buffers:
            max_n = min(6, len(content))
            for n in range(max_n, 1, -1):
                for idx in range(0, len(content) - n + 1):
                    add(" ".join(content[idx : idx + n]))
            if len(content) == 1 or max_n <= 2:
                for token in content:
                    if len(token) >= 3 and token not in _CONCEPT_SINGLE_STOPWORDS:
                        add(token)
    # Prefer longer, more specific phrases first while keeping output bounded.
    phrases.sort(key=lambda p: (-len(p.split()), -len(p), p))
    return phrases[:32]


def _mention_terms(mention: str) -> list[str]:
    terms = re.findall(r"[a-z0-9]+", mention.lower())
    out: list[str] = []
    for term in terms:
        if len(term) < 3 or term in _ENTITY_STOPWORDS:
            continue
        if term not in out:
            out.append(term)
    return out[:8]


def _candidate_columns(card: dict[str, Any], mentions: list[str]) -> list[str]:
    names = [str(c) for c in (card.get("column_names") or [])]
    if not names:
        names = [str(k) for k in (card.get("profiles") or {}).keys()]
    headers = card.get("column_headers") or []
    column_types = card.get("column_types") or {}
    profiles = card.get("profiles") or {}
    has_digits = any(any(ch.isdigit() for ch in mention) for mention in mentions)
    scored: list[tuple[int, int, str]] = []
    for idx, name in enumerate(names):
        col_type = str(
            column_types.get(name)
            or (profiles.get(name) or {}).get("type")
            or ""
        ).upper()
        is_text = not col_type or any(token in col_type for token in ("CHAR", "TEXT", "STRING", "UUID"))
        is_numeric = any(token in col_type for token in ("INT", "DOUBLE", "DECIMAL", "NUMERIC", "FLOAT", "REAL"))
        if not is_text and not (has_digits and is_numeric):
            continue
        header = str(headers[idx]) if idx < len(headers) else ""
        label = f"{name} {header}".lower()
        score = 0
        if name.lower() in {"first", "last", "full_name", "name", "description", "title"}:
            score = 12
        elif _ENTITY_COLUMN_RE.search(name) or _ENTITY_COLUMN_RE.search(header):
            score = 7
        elif any(word in label for word in ("name", "description", "city", "organization", "provider", "vendor")):
            score = 5
        if re.search(r"(^|_)id$", name, re.IGNORECASE):
            score = 4 if has_digits else 0
        if has_digits and re.search(
            r"(^|_)(id|code|num|number|uniqueid|key|job|permit|patient|encounter|record)(_|$)|uniqueid|job__|permit__",
            label,
            re.IGNORECASE,
        ):
            score = max(score, 8 if is_text else 6)
        if score > 0:
            scored.append((score, -idx, name))
    scored.sort(reverse=True)
    return [name for _, _, name in scored[:10]]


def _quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _term_in_value(term: str, value: str) -> bool:
    return bool(re.search(
        rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])",
        _normalize_value(value),
    ))


def _probe_column_values(
    tool: DuckDBSQLTool,
    *,
    table_name: str,
    column: str,
    terms: list[str],
    allowed_tables: set[str],
) -> list[str]:
    if not terms:
        return []
    table_safe = table_name.replace('"', '""')
    col_safe = column.replace('"', '""')
    conditions = " OR ".join(
        "regexp_matches(lower(CAST(\"" + col_safe + "\" AS VARCHAR)), "
        + _quote("(^|[^a-z0-9])" + re.escape(term.lower()) + "([^a-z0-9]|$)")
        + ")"
        for term in terms
    )
    sql = (
        f'SELECT CAST("{col_safe}" AS VARCHAR) AS value, COUNT(*) AS n '
        f'FROM "{table_safe}" WHERE {conditions} '
        f'GROUP BY 1 ORDER BY 2 DESC LIMIT 50'
    )
    try:
        result = tool.execute_read_only(
            sql,
            max_rows=50,
            allowed_tables=allowed_tables,
            timeout_s=4.0,
        )
    except Exception:
        return []
    return [str(row.get("value")) for row in (result.get("rows") or []) if row.get("value") is not None]


def _best_values(values: list[str], term: str, limit: int = 5) -> list[str]:
    term_low = term.lower()

    def rank(value: str) -> tuple[int, int, str]:
        low = _normalize_value(value)
        if low == term_low:
            return (0, len(low), low)
        if low.startswith(term_low):
            return (1, len(low), low)
        if re.search(rf"(?<![a-z0-9]){re.escape(term_low)}(?![a-z0-9])", low):
            return (2, len(low), low)
        return (3, len(low), low)

    unique: dict[str, str] = {}
    for value in values:
        low = _normalize_value(value)
        if low not in unique:
            unique[low] = value
    ordered = sorted(unique.values(), key=rank)
    return ordered[:limit]


def _phrase_in_value(phrase: str, value: str) -> bool:
    phrase = _normalize_value(phrase)
    if not phrase:
        return False
    return bool(re.search(
        rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
        _normalize_value(value),
    ))


def _conditions_for_mention(
    mention: str,
    mentions: list[str],
    matches: dict[str, dict[str, list[str]]],
    *,
    allow_token_fallback: bool = True,
) -> list[dict[str, Any]]:
    terms = _mention_terms(mention)
    if not terms:
        return []
    phrase_low = _normalize_value(mention)

    # First try the complete mention phrase against a single stored value.
    full_hits: list[tuple[int, str, list[str]]] = []
    for term in terms:
        for col, values in (matches.get(term) or {}).items():
            phrase_values = [
                value for value in values
                if phrase_low and (
                    _normalize_value(value) == phrase_low
                    or _phrase_in_value(phrase_low, value)
                )
            ]
            if phrase_values:
                full_hits.append((len(phrase_low), col, phrase_values))
    if full_hits:
        def hit_rank(item: tuple[int, str, list[str]]) -> tuple[int, int, int]:
            _, col, values = item
            exact_value = any(_normalize_value(value) == phrase_low for value in values)
            shortest = min(len(_normalize_value(value)) for value in values)
            return (0 if exact_value else 1, shortest, -len(col))

        full_hits.sort(key=hit_rank)
        _, col, values = full_hits[0]
        best = _best_values(values, phrase_low)
        if not allow_token_fallback and len(best) > 1:
            # For multi-word concept phrases prefer the closest stored variants
            # (for example "Body mass index (BMI) [Ratio]" over a much longer
            # percentile variant), while entity alternatives can keep all values.
            min_len = min(len(_normalize_value(v)) for v in best)
            best = [v for v in best if len(_normalize_value(v)) <= min_len + 6]
        exact = len(best) == 1 and _normalize_value(best[0]) == phrase_low
        single_stored = len(best) == 1
        return [{
            "column": col,
            "values": best,
            "exact": exact or single_stored,
            "mode": "equals" if exact or single_stored else "contains",
        }]

    if not allow_token_fallback:
        return []

    # Otherwise resolve each token separately.
    per_token: list[tuple[str, str, list[str]]] = []
    for term in terms:
        candidates: list[tuple[int, str, list[str]]] = []
        for col, values in (matches.get(term) or {}).items():
            best = _best_values(values, term)
            if not best:
                continue
            exact = any(_normalize_value(value) == term for value in best)
            candidates.append((0 if exact else 1, col, best))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            _, col, best = candidates[0]
            exact = any(_normalize_value(value) == term for value in best)
            picked = [value for value in best if _normalize_value(value) == term] if exact else best[:3]
            per_token.append((term, col, picked))
    if not per_token:
        return []

    by_col: dict[str, list[str]] = {}
    exact_flags: dict[str, bool] = {}
    for term, col, values in per_token:
        by_col.setdefault(col, [])
        for value in values:
            if value not in by_col[col]:
                by_col[col].append(value)
        exact_flags[col] = exact_flags.get(col, True) and all(
            _normalize_value(value) == term for value in values
        )
    conditions: list[dict[str, Any]] = []
    for col, values in by_col.items():
        picked = values[:5]
        exact = len(picked) == 1 and exact_flags.get(col, False)
        conditions.append({
            "column": col,
            "values": picked,
            "exact": exact,
            "mode": "equals" if exact else "contains",
        })
    return conditions


def _condition_sql(table_name: str, condition: dict[str, Any]) -> str:
    table_safe = table_name.replace('"', '""')
    col = str(condition["column"]).replace('"', '""')
    values = [str(v) for v in (condition.get("values") or []) if str(v).strip()]
    if not values:
        return "1=1"
    if condition.get("exact"):
        return f'"{table_safe}"."{col}" = {_quote(values[0])}'
    if condition.get("mode") == "equals":
        if len(values) == 1:
            return f'"{table_safe}"."{col}" = {_quote(values[0])}'
        return f'"{table_safe}"."{col}" IN (' + ", ".join(_quote(v) for v in values) + ")"
    clauses = []
    for value in values[:5]:
        clauses.append(
            f"lower(CAST(\"{table_safe}\".\"{col}\" AS VARCHAR)) LIKE {_quote('%' + value.lower() + '%')}"
        )
    return "(" + " OR ".join(clauses) + ")"


def _conditions_where_sql(table_name: str, conditions: list[dict[str, Any]]) -> str:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for condition in conditions:
        grouped.setdefault(str(condition["column"]), []).append(condition)
    parts: list[str] = []
    for col, col_conditions in grouped.items():
        if len(col_conditions) == 1:
            parts.append(_condition_sql(table_name, col_conditions[0]))
        else:
            # Multiple mentions matching the same column are alternatives (OR).
            alt_parts = [_condition_sql(table_name, cond) for cond in col_conditions]
            parts.append("(" + " OR ".join(alt_parts) + ")")
    return " AND ".join(parts)


def _find_row_ids(
    tool: DuckDBSQLTool,
    *,
    card: dict[str, Any],
    conditions: list[dict[str, Any]],
    allowed_tables: set[str],
) -> list[str]:
    table_name = str(card.get("table_name") or "")
    columns = [str(c) for c in (card.get("column_names") or [])]
    id_col = next((c for c in columns if c.lower() == "id"), None)
    if id_col is None:
        id_col = next((c for c in columns if _ROW_ID_COLUMN_RE.match(c)), None)
    if not table_name or not id_col or not conditions:
        return []
    table_safe = table_name.replace('"', '""')
    id_safe = id_col.replace('"', '""')
    sql = (
        f'SELECT "{id_safe}" AS row_id FROM "{table_safe}" '
        f'WHERE {_conditions_where_sql(table_name, conditions)} LIMIT 5'
    )
    try:
        result = tool.execute_read_only(
            sql,
            max_rows=5,
            allowed_tables=allowed_tables,
            timeout_s=4.0,
        )
    except Exception:
        return []
    return [str(row.get("row_id")) for row in (result.get("rows") or []) if row.get("row_id") is not None]


def _matching_row_count(
    tool: DuckDBSQLTool,
    *,
    card: dict[str, Any],
    conditions: list[dict[str, Any]],
    allowed_tables: set[str],
) -> int:
    table_name = str(card.get("table_name") or "")
    if not table_name or not conditions:
        return 0
    table_safe = table_name.replace('"', '""')
    sql = (
        f'SELECT COUNT(*) AS n FROM "{table_safe}" '
        f'WHERE {_conditions_where_sql(table_name, conditions)}'
    )
    try:
        result = tool.execute_read_only(
            sql,
            max_rows=1,
            allowed_tables=allowed_tables,
            timeout_s=4.0,
        )
    except Exception:
        return 0
    rows = result.get("rows") or []
    if not rows:
        return 0
    try:
        return int(rows[0].get("n") or 0)
    except Exception:
        return 0


_IDENTIFIER_LIKE_COLUMN_RE = re.compile(
    r"(?:^|_)(?:id|ids|num|number|no|permit|job|record|uniqueid)(?:_|$)|(?:id|num|number)$",
    re.IGNORECASE,
)


def _role_bonus(query: str, card: dict[str, Any]) -> float:
    table_label = " ".join([
        str(card.get("sheet_name") or ""),
        str(card.get("table_name") or ""),
        str(Path(str(card.get("file_path") or "")).stem),
    ])
    bonus = 0.0
    for question_pattern, table_pattern in _ROLE_PATTERNS:
        if question_pattern.search(query) and table_pattern.search(table_label):
            bonus += 3.0
    return bonus


def _related_field_values(
    tool: DuckDBSQLTool,
    *,
    card: dict[str, Any],
    conditions: list[dict[str, Any]],
    allowed_tables: set[str],
) -> dict[str, dict[str, Any]]:
    table_name = str(card.get("table_name") or "")
    columns = [str(c) for c in (card.get("column_names") or [])]
    related_fields = [
        col for col in columns
        if col.lower() in {"code", "category", "units", "unit", "status", "class", "type", "system"}
        or re.search(r"(code|category|unit|status|class|type)$", col, re.IGNORECASE)
    ][:6]
    if not table_name or not related_fields or not conditions:
        return {}
    table_safe = table_name.replace('"', '""')
    selected_fields = ", ".join(f'"{f.replace(chr(34), chr(34) * 2)}"' for f in related_fields)
    out: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        col = str(cond.get("column") or "")
        if not col or col in related_fields:
            continue
        col_safe = col.replace('"', '""')
        for value in (cond.get("values") or [])[:3]:
            text = str(value)
            sql = (
                f'SELECT {selected_fields} FROM "{table_safe}" '
                f'WHERE "{col_safe}" = {_quote(text)} LIMIT 1'
            )
            try:
                result = tool.execute_read_only(
                    sql,
                    max_rows=2,
                    allowed_tables=allowed_tables,
                    timeout_s=4.0,
                )
            except Exception:
                continue
            rows = result.get("rows") or []
            if not rows:
                continue
            fields = {
                f: rows[0].get(f)
                for f in related_fields
                if rows[0].get(f) not in (None, "")
            }
            if fields:
                out[text] = fields
    return out


_RELATED_FIELD_CUES: list[tuple[re.Pattern[str], set[str]]] = [
    (re.compile(r"\b(?:codes?|icd(?:-?\d+)?|rxnorm|loinc|snomed|cpt|ndc)\b", re.IGNORECASE), {"code", "reasoncode"}),
    (re.compile(r"\b(?:categories|category)\b", re.IGNORECASE), {"category"}),
    (re.compile(r"\b(?:units?|unit)\b", re.IGNORECASE), {"unit", "units"}),
    (re.compile(r"\b(?:statuses?|status)\b", re.IGNORECASE), {"status"}),
    (re.compile(r"\b(?:types?|type)\b", re.IGNORECASE), {"type"}),
    (re.compile(r"\b(?:classes?|class)\b", re.IGNORECASE), {"class"}),
    (re.compile(r"\b(?:systems?|coding system)\b", re.IGNORECASE), {"system"}),
]


def _requested_related_fields(query: str) -> set[str]:
    text = str(query or "")
    requested: set[str] = set()
    for pattern, names in _RELATED_FIELD_CUES:
        if pattern.search(text):
            requested.update(names)
    return requested


def _related_field_matches(field: str, requested: set[str]) -> bool:
    low = str(field or "").lower()
    return any(low == name or low.endswith(name) for name in requested)


def _duration_measure_hints(query: str, schema_cards: list[dict[str, Any]]) -> list[str]:
    q = str(query or "").lower()
    if not re.search(r"\b(duration|durations|length of stay|elapsed|days between)\b", q):
        return []
    lines: list[str] = []
    for card in schema_cards:
        sheet = str(card.get("sheet_name") or "").strip().lower()
        if not sheet:
            continue
        singular = sheet[:-3] + "y" if sheet.endswith("ies") else (sheet[:-1] if sheet.endswith("s") and not sheet.endswith("ss") else sheet)
        duration_cue = bool(
            re.search(rf"\b{re.escape(singular)}s?\s+(?:duration|durations|length)\b", q)
            or re.search(rf"\bduration\b\s+(?:of|for)\s+(?:the\s+)?{re.escape(singular)}s?\b", q)
        )
        if not duration_cue:
            continue
        columns = [str(c) for c in (card.get("column_names") or [])]
        start_col = next((c for c in columns if c.lower() in {"start", "start_date", "start_time", "begin", "from_date", "opened_date"}), None)
        stop_col = next((c for c in columns if c.lower() in {"stop", "stop_date", "stop_time", "end", "end_date", "closed_date"}), None)
        if not start_col or not stop_col:
            continue
        table_name = str(card.get("table_name") or "")
        lines.append(
            f"- Measure hint: compute {singular} duration from {table_name}.{start_col} and "
            f"{table_name}.{stop_col} using date_diff('day', CAST({start_col} AS DATE), CAST({stop_col} AS DATE)); "
            "join to the encounter/patient identifiers in the question and do not substitute another table's start/stop timestamps."
        )
    return lines[:3]


def _available_table_names(duckdb_path) -> set[str] | None:
    try:
        from backend.storage.duckdb_store import open_duckdb

        with open_duckdb(duckdb_path, read_only=True) as conn:
            return {str(row[0]).lower() for row in conn.execute("SHOW TABLES").fetchall()}
    except Exception:
        return None


def _mention_score(conditions: list[dict[str, Any]]) -> float:
    score = 0.0
    for cond in conditions:
        if cond.get("exact"):
            score += 5.0
        elif cond.get("mode") == "equals":
            score += 4.0
        elif len(cond.get("values") or []) == 1:
            score += 3.0
        else:
            score += 1.5
    return score


def build_entity_hints(
    *,
    duckdb_path=None,
    schema_cards: list[dict[str, Any]],
    query: str,
    entity_names: list[Any] | None = None,
) -> str:
    """Resolve entity and value mentions to exact stored table/column values."""
    if not schema_cards:
        return ""
    entity_mentions, explicit_mentions = _collect_mentions(query, entity_names)
    concept_mentions = _extract_concept_phrases(query)
    mentions: list[str] = []
    seen_mentions: set[str] = set()
    entity_keys = [_normalize_value(m) for m in entity_mentions if _normalize_value(m)]
    for mention in [*entity_mentions, *concept_mentions]:
        key = _normalize_value(mention)
        if not key or key in seen_mentions:
            continue
        if mention not in entity_mentions and any(
            re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", ent_key)
            for ent_key in entity_keys
        ):
            continue
        seen_mentions.add(key)
        mentions.append(mention)
    if not explicit_mentions and entity_mentions:
        # Fallback mixed-case tokens are weak guesses. Drop single words that
        # are part of a longer phrase extracted from the question so generic
        # tokens cannot outrank the actual concept (e.g. "Body"/"Mass" vs
        # "body mass index").
        fallback_keys = {_normalize_value(m) for m in entity_mentions}
        longer_phrases = [m for m in mentions if len(str(m).split()) > 1]
        mentions = [
            m for m in mentions
            if not (
                _normalize_value(m) in fallback_keys
                and len(str(m).split()) == 1
                and any(
                    re.search(
                        rf"(?<![a-z0-9]){re.escape(_normalize_value(m))}(?![a-z0-9])",
                        _normalize_value(phrase),
                    )
                    for phrase in longer_phrases
                )
            )
        ]
    mentions = mentions[:24]
    if not mentions:
        return ""
    all_terms: list[str] = []
    for mention in mentions:
        for term in _mention_terms(mention):
            if term not in all_terms:
                all_terms.append(term)
    if not all_terms:
        return ""
    tool = DuckDBSQLTool(duckdb_path)
    allowed_tables = {str(c.get("table_name")) for c in schema_cards if c.get("table_name")}
    available_tables = _available_table_names(duckdb_path)
    if available_tables is not None:
        probe_cards = [
            card for card in schema_cards
            if str(card.get("table_name") or "").lower() in available_tables
        ]
    else:
        probe_cards = list(schema_cards)
    if not probe_cards and available_tables is not None:
        return ""
    hints: list[dict[str, Any]] = []
    ordered_cards = sorted(
        enumerate(probe_cards[:20]),
        key=lambda item: (-_role_bonus(query, item[1]), item[0]),
    )
    for _, card in ordered_cards:
        table_name = str(card.get("table_name") or "")
        if not table_name:
            continue
        probe_cols = _candidate_columns(card, mentions)
        if not probe_cols:
            continue
        matches: dict[str, dict[str, list[str]]] = {}
        for col in probe_cols:
            values = _probe_column_values(
                tool,
                table_name=table_name,
                column=col,
                terms=all_terms,
                allowed_tables=allowed_tables,
            )
            if not values:
                continue
            for term in all_terms:
                matched = [value for value in values if _term_in_value(term, value)]
                if matched:
                    matches.setdefault(term, {})[col] = matched
        if not matches:
            continue
        conditions_by_mention: list[tuple[str, list[dict[str, Any]], float]] = []
        seen_signatures: set[tuple[Any, ...]] = set()
        entity_mention_set = set(entity_mentions)
        for mention in mentions:
            allow_token_fallback = mention in entity_mention_set or len(str(mention).split()) <= 1
            conditions = _conditions_for_mention(
                mention,
                mentions,
                matches,
                allow_token_fallback=allow_token_fallback,
            )
            if not conditions:
                continue
            signature = tuple(
                sorted(
                    (str(cond["column"]), tuple(cond.get("values") or []), bool(cond.get("exact")), str(cond.get("mode")))
                    for cond in conditions
                )
            )
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            conditions_by_mention.append((mention, conditions, _mention_score(conditions) + len(mention) * 0.01))
        if not conditions_by_mention:
            continue
        # Drop shorter concept sub-phrases when the longer phrase from the same
        # question span already resolved in this table.
        conditions_by_mention.sort(key=lambda item: (len(item[0]), item[2]), reverse=True)
        kept_conditions: list[tuple[str, list[dict[str, Any]], float]] = []
        for mention, conds, mscore in conditions_by_mention:
            if mention not in entity_mention_set and any(
                _phrase_in_value(mention, other_mention)
                for other_mention, _, _ in kept_conditions
            ):
                continue
            kept_conditions.append((mention, conds, mscore))
        conditions_by_mention = kept_conditions
        conditions_by_mention.sort(key=lambda item: item[2], reverse=True)
        conditions_by_mention = conditions_by_mention[:4]
        all_conditions = [cond for _, conds, _ in conditions_by_mention for cond in conds]
        row_ids = list(dict.fromkeys(_find_row_ids(
            tool,
            card=card,
            conditions=all_conditions,
            allowed_tables=allowed_tables,
        )))
        if len(row_ids) > 3:
            row_ids = []
        ambiguous_ids: list[str] = []
        if _matching_row_count(
            tool,
            card=card,
            conditions=all_conditions,
            allowed_tables=allowed_tables,
        ) > 1:
            for cond in all_conditions:
                col = str(cond.get("column") or "")
                values = [str(v) for v in (cond.get("values") or []) if str(v).strip()]
                if len(values) == 1 and _IDENTIFIER_LIKE_COLUMN_RE.search(col):
                    ambiguous_ids.append(f"{table_name}.{col} = {values[0]!r}")
            if ambiguous_ids:
                row_ids = []
        related = _related_field_values(
            tool,
            card=card,
            conditions=all_conditions,
            allowed_tables=allowed_tables,
        )
        score = sum(item[2] for item in conditions_by_mention)
        role_bonus = _role_bonus(query, card)
        score += role_bonus
        if row_ids:
            score += 1.0
        if related:
            score += 0.5
        hints.append({
            "table": table_name,
            "sheet": str(card.get("sheet_name") or ""),
            "file": str(card.get("file_path") or ""),
            "mentions": [(mention, conds) for mention, conds, _ in conditions_by_mention],
            "row_ids": row_ids[:3],
            "ambiguous_ids": list(dict.fromkeys(ambiguous_ids))[:2],
            "related": related,
            "role_bonus": role_bonus,
            "score": score,
        })
        if len(hints) >= 12:
            break

    if not hints:
        query_terms = {
            token for mention in mentions for token in _mention_terms(mention)
        }
        matching_columns: list[str] = []
        for card in schema_cards:
            names = [str(c) for c in (card.get("column_names") or [])]
            headers = [str(h) for h in (card.get("column_headers") or [])]
            for name in [*names, *headers]:
                label_tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
                singular_tokens = {tok[:-1] if tok.endswith("s") and len(tok) > 3 else tok for tok in label_tokens}
                if query_terms & (label_tokens | singular_tokens):
                    matching_columns.append(f"{card.get('table_name')}.{name}")
        if matching_columns:
            return ""
        sample = ", ".join(repr(m) for m in mentions[:10])
        return (
            f"- No stored value or column match was found for requested terms: {sample}. "
            "For a requested value or attribute that does not exist in the provided tables, return NO_MATCH "
            "instead of deriving it from an unrelated column."
        )
    # Prefer tables with exact/strong matches and suppress weaker approximate
    # collisions for the same mention (for example another table containing a
    # partial person name) when a strong match exists.
    hints.sort(key=lambda item: (-float(item.get("score") or 0.0), item["table"]))
    drop: set[int] = set()
    for mention in mentions:
        strong_tables: set[int] = set()
        for idx, hint in enumerate(hints):
            for m, conds in hint["mentions"]:
                if m != mention:
                    continue
                if any(cond.get("exact") for cond in conds):
                    strong_tables.add(idx)
        if strong_tables:
            for idx, hint in enumerate(hints):
                if idx in strong_tables:
                    continue
                if float(hint.get("role_bonus") or 0.0) > 0:
                    continue
                for m, conds in hint["mentions"]:
                    if m == mention and not any(cond.get("exact") for cond in conds):
                        drop.add(idx)
    hints = [hint for idx, hint in enumerate(hints) if idx not in drop]
    def _has_exact_value(hint: dict[str, Any]) -> bool:
        return any(
            bool(cond.get("exact"))
            for _mention, conds in (hint.get("mentions") or [])
            for cond in conds
        )

    # If the question names roles that match particular tables (diagnoses,
    # prescriptions, encounters, observations, etc.), keep role-matched tables
    # plus exact stored-value matches and entity-identity tables with row ids.
    if any(float(hint.get("role_bonus") or 0.0) > 0 for hint in hints):
        hints = [
            hint for hint in hints
            if float(hint.get("role_bonus") or 0.0) > 0
            or bool(hint.get("row_ids"))
            or _has_exact_value(hint)
        ]
    hints = hints[:8]
    if not hints:
        return ""

    requested_related = _requested_related_fields(query)
    lines: list[str] = []
    lines.extend(_duration_measure_hints(query, schema_cards))
    for hint in hints:
        table_name = hint["table"]
        related = hint.get("related") or {}
        for mention, conditions in hint["mentions"]:
            rendered = []
            related_parts: list[str] = []
            for cond in conditions:
                col = cond["column"]
                values = cond.get("values") or []
                if cond.get("exact"):
                    rendered.append(f"{table_name}.{col} = {values[0]!r}")
                elif cond.get("mode") == "equals":
                    rendered.append(f"{table_name}.{col} IN ({', '.join(repr(v) for v in values)})")
                else:
                    if len(values) == 1:
                        rendered.append(f"{table_name}.{col} matches {values[0]!r}")
                    else:
                        rendered.append(
                            f"{table_name}.{col} matches one of ({', '.join(repr(v) for v in values)})"
                        )
                for value in values[:2]:
                    fields = related.get(str(value))
                    if fields:
                        fields = {
                            k: v for k, v in fields.items()
                            if requested_related and _related_field_matches(k, requested_related)
                        }
                    if fields:
                        rendered_fields = ", ".join(
                            f"{k}={v!r}" for k, v in fields.items()
                        )
                        related_parts.append(f"{value!r} has {rendered_fields}")
            line = f"- Mention {mention!r} in {table_name}: " + " AND ".join(rendered)
            if related_parts:
                line += (
                    " -> related stored fields from the matched row "
                    "(context only; do not add filters for attributes the question did not mention): "
                    + "; ".join(dict.fromkeys(related_parts))
                )
            if hint.get("ambiguous_ids"):
                line += (
                    " -> identifier matches multiple rows ("
                    + "; ".join(hint["ambiguous_ids"])
                    + "); also filter by the address/descriptive column from the question to disambiguate"
                )
            if hint.get("row_ids"):
                line += " -> matching row id(s): " + ", ".join(repr(v) for v in hint["row_ids"])
            lines.append(line)
    return "\n".join(lines[:16])
