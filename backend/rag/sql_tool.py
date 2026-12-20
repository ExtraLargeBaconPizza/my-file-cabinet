from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import duckdb


FORBIDDEN_SQL = re.compile(
    r"\b(drop|delete|insert|update|alter|attach|detach|copy|create|pragma|vacuum|install|load|call|export|import|truncate|merge|grant|revoke)\b",
    re.IGNORECASE,
)
FORBIDDEN_PHRASES = re.compile(r"\breplace\s+into\b", re.IGNORECASE)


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


def validate_read_only_sql(sql: str) -> SQLValidationResult:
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
    return SQLValidationResult(True, "ok", s)


def _schema_cards_to_prompt(schema_cards: list[dict[str, Any]]) -> str:
    lines = []
    for c in schema_cards[:8]:
        lines.append(f"Table: {c.get('table_name')}")
        lines.append(f"Source: {c.get('file_path')} (sheet={c.get('sheet_name')})")
        lines.append(f"Columns: {', '.join(c.get('columns', []))}")
        if c.get('sample_rows'):
            lines.append(f"Sample rows: {c.get('sample_rows')[:2]}")
    return "\n".join(lines)


class DuckDBSQLTool:
    def __init__(self, db_path=None):
        if db_path is None:
            from backend.config import DUCKDB_PATH

            db_path = DUCKDB_PATH
        self.db_path = str(db_path)

    def _connect_read_only(self):
        # DuckDB python supports read_only flag
        return duckdb.connect(self.db_path, read_only=True)

    def execute_read_only(self, sql: str, *, max_rows: int = 200) -> dict[str, Any]:
        v = validate_read_only_sql(sql)
        if not v.ok:
            raise ValueError(v.reason)
        conn = self._connect_read_only()
        try:
            conn.execute("SET enable_progress_bar=false")
            # best-effort timeout guard
            try:
                conn.execute("PRAGMA threads=2")
            except Exception:
                pass
            rel = conn.execute(v.normalized_sql)
            cols = [d[0] for d in rel.description] if rel.description else []
            rows = rel.fetchmany(max_rows)
            result_rows = [dict(zip(cols, r)) for r in rows]
            return {"columns": cols, "rows": result_rows, "row_count": len(result_rows), "sql": v.normalized_sql}
        finally:
            conn.close()

    async def answer_with_sql(self, *, question: str, schema_cards: list[dict[str, Any]], llm_client) -> dict[str, Any]:
        prompt = (
            "Generate a single read-only DuckDB SQL query (SELECT/WITH only) to answer the question. "
            "Use only the listed tables/columns. Return SQL only.\n\n"
            f"Question: {question}\n\nTables:\n{_schema_cards_to_prompt(schema_cards)}\n\nSQL:"
        )
        resp = await llm_client.chat_completion(
            messages=[{"role": "system", "content": "You write safe read-only SQL for DuckDB."}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=300,
            enable_thinking=False,
        )
        sql = resp.content.strip().strip('')
        sql = re.sub(r"^sql\s*", "", sql, flags=re.IGNORECASE).strip()
        try:
            result = self.execute_read_only(sql)
            return {"ok": True, "sql": sql, "result": result, "attempts": 1}
        except Exception as e:
            fix_prompt = (
                f"The previous SQL failed with error: {e}\n"
                f"Question: {question}\nTables:\n{_schema_cards_to_prompt(schema_cards)}\nPrevious SQL:\n{sql}\n"
                "Return corrected read-only SQL only."
            )
            resp2 = await llm_client.chat_completion(
                messages=[{"role": "system", "content": "Fix DuckDB SQL. Return SQL only."}, {"role": "user", "content": fix_prompt}],
                temperature=0.0,
                max_tokens=300,
                enable_thinking=False,
            )
            sql2 = resp2.content.strip().strip('')
            sql2 = re.sub(r"^sql\s*", "", sql2, flags=re.IGNORECASE).strip()
            result2 = self.execute_read_only(sql2)
            return {"ok": True, "sql": sql2, "result": result2, "attempts": 2, "first_error": str(e)}
