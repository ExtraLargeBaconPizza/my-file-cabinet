from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_NUMERIC_TYPE_RE = re.compile(
    r"(?:INT|DOUBLE|DECIMAL|NUMERIC|FLOAT|REAL|HUGEINT|UBIGINT|BIGINT|SMALLINT|TINYINT)",
    re.IGNORECASE,
)
_DATE_TYPE_RE = re.compile(r"(?:DATE|TIME|TIMESTAMP)", re.IGNORECASE)
_NUMERIC_METRIC_RE = re.compile(
    r"\b(?:average|avg|mean|sum|total|count|how many|number of|max(?:imum)?|min(?:imum)?|"
    r"highest|lowest|largest|smallest|cost|amount|price|value|fee)\b",
    re.IGNORECASE,
)
_DATE_METRIC_RE = re.compile(r"\b(?:date|day|time|when|earliest|latest|most recent|start|stop|duration)\b", re.IGNORECASE)
_LINK_COLUMN_RE = re.compile(
    r"^(?:id|patient|encounter|provider|organization|organisation|payer|code|"
    r"memberid|reasoncode|encounterclass|payercode|start|stop|date)$|"
    r"(?:^|_)(?:id|patient|encounter|provider|payer)$",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "a", "an", "of", "for", "in", "on", "to", "and", "or", "by", "with", "from",
    "is", "are", "was", "were", "be", "as", "at", "it", "its", "their", "this", "that",
    "what", "which", "who", "when", "where", "how", "many", "much", "row", "rows",
    "table", "tables", "file", "files", "data", "dataset", "record", "records",
}


def _normalize(value: Any) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(value or ""))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _phrase_score(text: str, query_norm: str) -> tuple[bool, float]:
    phrase = _normalize(text)
    if not phrase:
        return False, 0.0
    if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", query_norm):
        return True, 1.0
    phrase_tokens = {token for token in phrase.split() if token and token not in _STOPWORDS}
    query_tokens = {token for token in query_norm.split() if token}
    if not phrase_tokens or not query_tokens:
        return False, 0.0
    return False, len(phrase_tokens & query_tokens) / len(phrase_tokens)


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


_METRIC_CUE_WORDS = {
    "average", "avg", "mean", "sum", "total", "count", "how", "many", "number",
    "max", "maximum", "min", "minimum", "highest", "lowest", "largest", "smallest",
    "cost", "amount", "price", "value", "fee", "percent", "percentage", "ratio",
    "rate", "share", "proportion", "more", "less", "most", "least",
}


def _metric_relevant(query_norm: str, phrase: str) -> bool:
    phrase_tokens = _normalize(phrase).split()
    if not phrase_tokens:
        return False
    query_tokens = query_norm.split()
    index = -1
    for pos in range(0, len(query_tokens) - len(phrase_tokens) + 1):
        if query_tokens[pos:pos + len(phrase_tokens)] == phrase_tokens:
            index = pos
            break
    if index == -1:
        return False
    before = query_tokens[max(0, index - 8):index]
    after = query_tokens[index + len(phrase_tokens):index + len(phrase_tokens) + 3]
    return any(token in _METRIC_CUE_WORDS for token in [*before, *after])


def column_metric_candidates(
    query: str,
    schema_cards: list[dict[str, Any]],
    *,
    focus_tables: list[str] | tuple[str, ...] | set[str] = (),
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return ranked column/table candidates for a question."""
    if not query or not schema_cards:
        return []
    query_norm = _normalize(query)
    query_tokens = {token for token in query_norm.split() if token and token not in _STOPWORDS}
    query_singular = {_singular(token) for token in query_tokens}
    focus = {str(table).strip().lower() for table in focus_tables if str(table).strip()}
    wants_numeric = bool(_NUMERIC_METRIC_RE.search(query))
    wants_date = bool(_DATE_METRIC_RE.search(query))
    scored: list[tuple[float, bool, str, str, str, str]] = []
    for card in schema_cards or []:
        table = str(card.get("table_name") or "").strip()
        if not table:
            continue
        names = [str(name) for name in (card.get("column_names") or card.get("columns") or []) if str(name).strip()]
        headers = [str(h) for h in (card.get("column_headers") or [])]
        aligned_headers = len(headers) == len(names)
        column_types = card.get("column_types") if isinstance(card.get("column_types"), dict) else {}
        table_identity = _normalize(
            " ".join(
                [
                    table,
                    str(card.get("sheet_name") or ""),
                    Path(str(card.get("file_path") or "")).stem,
                ]
            )
        )
        table_tokens = {
            _singular(token)
            for token in table_identity.split()
            if token and token not in _STOPWORDS
        }
        identity_hits = len(table_tokens & query_singular)
        for index, name in enumerate(names):
            if _LINK_COLUMN_RE.search(str(name)):
                continue
            header = headers[index] if aligned_headers else ""
            name_exact, name_fraction = _phrase_score(name, query_norm)
            header_exact, header_fraction = _phrase_score(header, query_norm) if header else (False, 0.0)
            exact = name_exact or header_exact
            fraction = max(name_fraction, header_fraction)
            if not exact and fraction <= 0:
                continue
            score = 0.0
            if exact:
                score += 12.0
            elif fraction >= 0.99:
                score += 7.0
            else:
                score += 3.0 * fraction
            col_type = str(column_types.get(name) or "").upper()
            if wants_numeric and _NUMERIC_TYPE_RE.search(col_type):
                score += 2.0
            if wants_date and _DATE_TYPE_RE.search(col_type):
                score += 2.0
            score += min(4.5, identity_hits * 1.5)
            in_focus = table.lower() in focus
            if in_focus:
                score += 6.0
            matched_phrase = header if header_exact else name
            scored.append((score, exact, table, name, header, matched_phrase))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[2], item[3]))
    top = [item for item in scored if item[0] >= 7.0]
    if not top:
        return []
    top_score = top[0][0]
    selected = [item for item in top if item[0] >= max(7.0, top_score * 0.75)][: max(1, int(limit))]
    return [
        {
            "score": score,
            "exact": exact,
            "table": table,
            "column": column,
            "header": header,
            "phrase": phrase,
            "focus": table.lower() in focus,
            "table_relevant": identity_hits > 0,
            "metric_relevant": _metric_relevant(query_norm, phrase),
        }
        for score, exact, table, column, header, phrase in selected
    ]


def column_metric_hints(
    query: str,
    schema_cards: list[dict[str, Any]],
    *,
    focus_tables: list[str] | tuple[str, ...] | set[str] = (),
    limit: int = 3,
) -> str:
    """Return general column-table matching hints for a question."""
    selected = column_metric_candidates(
        query,
        schema_cards,
        focus_tables=focus_tables,
        limit=limit,
    )
    if not selected:
        return ""
    selected = [
        item for item in selected
        if item.get("metric_relevant") and (item.get("focus") or item.get("table_relevant"))
    ]
    if not selected:
        return ""
    focus = {str(table).strip().lower() for table in focus_tables if str(table).strip()}
    lines = ["- Column matching hints (prefer these exact columns when the question asks for this metric):"]
    for item in selected:
        table = item["table"]
        column = item["column"]
        header = item["header"]
        phrase = item["phrase"]
        suffix = ""
        if header and _normalize(header) != _normalize(column):
            suffix = f' (source header "{header}")'
        confidence = "exact" if item["exact"] else "close"
        lines.append(f"  {table}.{column}{suffix}: {confidence} match for {phrase!r}")
    if focus:
        lines.append(
            "- Focus tables from the current/previous step: "
            + ", ".join(sorted(focus))
            + "; prefer their columns for unspecified references such as 'its' or 'that'."
        )
    return "\n".join(lines)


def metric_column_consistency_issue(
    sql: str,
    query: str,
    schema_cards: list[dict[str, Any]],
    *,
    focus_tables: list[str] | tuple[str, ...] | set[str] = (),
) -> str:
    """Flag SQL that ignores a high-confidence exact metric column match."""
    if not sql or not query or not schema_cards:
        return ""
    candidates = column_metric_candidates(query, schema_cards, focus_tables=focus_tables)
    strong = [
        item for item in candidates
        if item.get("exact")
        and item.get("metric_relevant")
        and (item.get("focus") or item.get("table_relevant"))
        and float(item.get("score") or 0.0) >= 12.0
    ]
    if not strong:
        return ""
    top_score = max(float(item["score"]) for item in strong)
    strong = [item for item in strong if float(item["score"]) >= max(12.0, top_score * 0.85)]
    scrubbed = re.sub(r"'((?:''|[^'])*)'", " ", sql)
    referenced_tables = {
        match.group(1).lower()
        for match in re.finditer(r"\b(?:from|join)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?", scrubbed, re.IGNORECASE)
    }
    for item in strong:
        table = str(item["table"]).lower()
        column = str(item["column"])
        if table not in referenced_tables:
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])", scrubbed, re.IGNORECASE):
            return ""
    preferred = ", ".join(sorted({f"{item['table']}.{item['column']}" for item in strong})[:3])
    return (
        "SQL does not use the preferred exact metric column(s) "
        f"{preferred} identified by column matching hints; use that exact table.column "
        "instead of similarly named columns in other tables"
    )
