from __future__ import annotations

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
    ignored = {"select", "values", "lateral", "unnest", "generate_series"}
    for match in pattern.finditer(sql):
        name = (match.group(1) or match.group(2) or "").strip().lower()
        if name and name not in ignored:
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
    "When a question gives a compound value stored across separate columns, compare each component with its own column. "
    "Prefer the minimal necessary filters: when a unique identifier, code, or number identifies the row, filter by that identifier rather than adding extra descriptive conditions that may be formatted differently. "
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
                label = f"{header} [{col}]" if header else str(col)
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


def question_expects_multiple_values(question: str) -> bool:
    q = str(question or "")
    if len(q) < 12:
        return False
    return bool(re.search(r"\b(?:and|versus|vs\.?|both)\b", q, re.IGNORECASE))


def classify_result_problem(result: dict[str, Any] | None, question: str = "") -> str:
    if result is None:
        return "execution_error"
    rows = list(result.get("rows") or [])
    columns = [str(c) for c in (result.get("columns") or [])]
    if not rows:
        return "empty_result"
    if columns and all(all(row.get(col) is None for row in rows) for col in columns):
        return "all_null_result"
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
            if classify_result_problem(result, question):
                raise ValueError(f"problematic result: {classify_result_problem(result, question)}")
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
