from __future__ import annotations

import asyncio
import re
from typing import Any, Callable

from backend.rag.sql_prompt import _format_sql_value
from backend.rag.sql_tool import dedupe_result_rows

_CITATION_RE = re.compile(r"\[\[cite:[^\]]+\]\]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_REFUSAL_RE = re.compile(
    r"^\s*(?:i\s+(?:can't|cannot|could not|am unable)|sorry\b|unable to\b)",
    re.IGNORECASE,
)
_CLEANUP_TIMEOUT_S = 30.0
_SINGLE_ROW_CLEANUP_MAX_TOKENS = 128
_MULTI_ROW_CLEANUP_MAX_TOKENS = 320
_CLEANUP_SYSTEM_PROMPT = (
    "You convert a computed result from the user's local files into a concise, plain-language answer. "
    "Reply with only the answer to the question, in 1 to 3 short sentences of plain English. "
    "Use only the question, source file, column labels, and result values provided. "
    "Preserve every number, date, name, unit, and value exactly; never round, estimate, add, or change values. "
    "Never mention SQL, queries, databases, tables, columns, rows, or how the result was computed unless "
    "the question itself asks about those. Say 'not available' instead of NULL. "
    "If a citation marker is provided, keep it unchanged at the end of the answer."
)
_SINGLE_ROW_CLEANUP_SYSTEM_PROMPT = (
    "You turn one computed local result row into one concise plain-language answer. "
    "Reply with a single short sentence, or a compact list if the question asks for several values. "
    "Use only the question, source file, column labels, and result values provided. "
    "Preserve every number, date, name, unit, and value exactly; never round, estimate, add, or change values. "
    "Never mention SQL, queries, databases, tables, columns, rows, or how the result was computed. "
    "Say 'not available' instead of NULL. Keep any citation marker unchanged at the end of the answer."
)


def _citation_marker(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return ""
    citation = citations[0]
    return f"[[cite:{citation.get('file_id')}:{citation.get('page_number', 0)}:{citation.get('chunk_id')}]]"


def _source_name(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return ""
    raw = str(citations[0].get("file_path") or "").strip()
    if not raw:
        return ""
    return raw.replace("\\", "/").rstrip("/").split("/")[-1]


def _humanize_column(column: Any) -> str:
    text = str(column or "").strip()
    if not text:
        return "result"
    text = re.sub(r"^(?:tbl_\d+_)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text or "result"


def _sentence_label(label: str) -> str:
    return label[:1].upper() + label[1:] if label else "Result"


def _preview_rows(columns: list[str], rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    unique = dedupe_result_rows(list(rows or []))
    return unique[:10], len(unique)


def format_sql_result(
    *,
    question: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> str:
    marker = _citation_marker(citations)
    cite = f" {marker}" if marker else ""
    if not rows:
        return f"No matching rows were found for that query.{cite}"
    preview, total = _preview_rows(columns, rows)
    source = _source_name(citations)
    labels = {column: _humanize_column(column) for column in columns}

    def render_row(row: dict[str, Any]) -> str:
        return "; ".join(
            f"{labels[column]}: {_format_sql_value(row.get(column), str(column), question)}"
            for column in columns
        )

    if len(preview) == 1:
        row = preview[0]
        if len(columns) == 1:
            column = columns[0]
            value = _format_sql_value(row.get(column), str(column), question)
            label = _humanize_column(column)
            if source:
                return f"{_sentence_label(label)} is {value} in {source}.{cite}"
            return f"{_sentence_label(label)}: {value}.{cite}"
        values = render_row(row)
        if source:
            return f"From {source}: {values}.{cite}"
        return f"{_sentence_label(values)}.{cite}"

    header = f"From {source} ({total} results):" if source else f"Results ({total} rows):"
    lines = [f"{header}{cite}"]
    for row in preview:
        lines.append(f"- {render_row(row)}")
    if total > len(preview):
        lines.append(f"(Showing {len(preview)} of {total} rows)")
    return "\n".join(lines)


def _eligible_numbers(text: str) -> set[float]:
    values: set[float] = set()
    for match in _NUMBER_RE.finditer(str(text or "")):
        raw = match.group(0).replace(",", "")
        try:
            values.add(round(float(raw), 6))
        except ValueError:
            continue
    return values


def _normalize_candidate(raw: str, citations: list[dict[str, Any]]) -> str:
    text = str(raw or "").strip()
    text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    text = re.sub(r"^(?:final\s+)?answer\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    marker = _citation_marker(citations)
    found = [item.strip() for item in _CITATION_RE.findall(text)]
    if found and any(item != marker for item in found):
        return ""
    body = _CITATION_RE.sub(" ", text)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\s+([.,;:!?])", r"\1", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if not body:
        return ""
    return f"{body} {marker}" if marker else body


def _cleanup_answer_valid(
    answer: str,
    *,
    question: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> bool:
    body = _CITATION_RE.sub(" ", answer).strip()
    if not body or len(body) > 1500:
        return False
    lowered = body.lower()
    if re.match(r"^(?:select|with)\b", lowered):
        return False
    if "sql result" in lowered or re.search(r"\bcolumns?\s*:", lowered):
        return False
    if _REFUSAL_RE.search(body):
        return False
    if re.search(r"\b(?:sql|duckdb)\b", lowered):
        return False

    preview, _ = _preview_rows(columns, rows)
    allowed = _eligible_numbers(question)
    allowed |= _eligible_numbers(" ".join(str(c) for c in columns))
    allowed |= _eligible_numbers(_source_name(citations))
    for row in preview:
        for column in columns:
            value = row.get(column)
            rendered = _format_sql_value(value, str(column), question)
            allowed |= _eligible_numbers(rendered)
            allowed |= _eligible_numbers(str(value))
    answer_numbers = _eligible_numbers(body)
    if not answer_numbers.issubset(allowed):
        return False

    if len(preview) == 1 and len(columns) == 1:
        column = columns[0]
        value = preview[0].get(column)
        if value is None:
            return "not available" in lowered or "no value" in lowered or "none" in lowered
        if isinstance(value, bool):
            return str(value).lower() in lowered
        if isinstance(value, (int, float)):
            target = _eligible_numbers(_format_sql_value(value, str(column), question))
            return target.issubset(answer_numbers)
        text = str(value).strip()
        if not text:
            return True
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}(?:[ T].*)?", text):
            return _eligible_numbers(text).issubset(answer_numbers)
        if len(text) <= 120:
            return text.casefold() in body.casefold()
    return True


def _cleanup_user_prompt(
    *,
    question: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> str:
    preview, total = _preview_rows(columns, rows)
    source = _source_name(citations)
    lines = [f"Question: {question}"]
    if source:
        lines.append(f"Source file: {source}")
    lines.append("Result values:")
    for row in preview:
        parts = []
        for column in columns:
            label = _humanize_column(column)
            value = _format_sql_value(row.get(column), str(column), question)
            if len(value) > 240:
                value = value[:240] + "..."
            parts.append(f"{label} [{column}]: {value}")
        lines.append("- " + "; ".join(parts))
    if total > len(preview):
        lines.append(f"(Showing {len(preview)} of {total} result rows.)")
    marker = _citation_marker(citations)
    if marker:
        lines.append(f"Citation marker to keep at the end: {marker}")
    return "\n".join(lines)


async def _call_llm_with_cancel(
    llm,
    *,
    messages: list[dict[str, str]],
    max_tokens: int,
    cancel_check: Callable[[], bool],
):
    task = asyncio.create_task(
        llm.chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            enable_thinking=False,
        )
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _CLEANUP_TIMEOUT_S
    try:
        while not task.done():
            if cancel_check():
                task.cancel()
                return None
            remaining = deadline - loop.time()
            if remaining <= 0:
                task.cancel()
                return None
            await asyncio.wait({task}, timeout=min(0.25, remaining))
        return task.result()
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        if not task.done():
            task.cancel()
        elif not task.cancelled():
            task.exception()


async def cleanup_sql_answer(
    *,
    question: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    llm: Any = None,
    cancel_check: Callable[[], bool] = lambda: False,
) -> str:
    fallback = format_sql_result(
        question=question,
        columns=columns,
        rows=rows,
        citations=citations,
    )
    if not rows or not columns or llm is None or not getattr(llm, "enabled", False):
        return fallback
    preview, total = _preview_rows(columns, rows)
    single_row = total <= 1
    if cancel_check():
        return fallback
    messages = [
        {
            "role": "system",
            "content": _SINGLE_ROW_CLEANUP_SYSTEM_PROMPT if single_row else _CLEANUP_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": _cleanup_user_prompt(
                question=question,
                columns=columns,
                rows=rows,
                citations=citations,
            ),
        },
    ]
    try:
        response = await _call_llm_with_cancel(
            llm,
            messages=messages,
            max_tokens=_SINGLE_ROW_CLEANUP_MAX_TOKENS if single_row else _MULTI_ROW_CLEANUP_MAX_TOKENS,
            cancel_check=cancel_check,
        )
    except Exception:
        return fallback
    if response is None or cancel_check():
        return fallback
    raw = getattr(response, "content", None)
    if raw is None and isinstance(response, dict):
        raw = response.get("content", "")
    candidate = _normalize_candidate(str(raw or ""), citations)
    if candidate and _cleanup_answer_valid(
        candidate,
        question=question,
        columns=columns,
        rows=rows,
        citations=citations,
    ):
        return candidate
    return fallback
