from __future__ import annotations

import math
import re
from typing import Any

from backend.rag.sql_tool import SQL_SYSTEM_PROMPT

_PERCENT_QUESTION_RE = re.compile(r"\b(?:percent\w*|percentage)\b", re.IGNORECASE)
_MAGNITUDE_QUESTION_RE = re.compile(
    r"\b(?:increase|decrease|decline|grow|growth)\b.{0,80}\bby\b"
    r"|\bhow much\b.{0,120}\b(?:increase|decrease|grow|decline)\b",
    re.IGNORECASE,
)


_NUMERIC_STRING_RE = re.compile(
    r"^(?P<prefix>[£$€¥]\s*)?(?P<sign>[-+])?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<suffix>%?)$"
)


def _format_numeric_value(number: float, column: str, question: str, *, prefix: str = "", percent_suffix: bool = False) -> str:
    if not math.isfinite(number):
        return str(number)
    if number < 0 and _MAGNITUDE_QUESTION_RE.search(str(question or "")):
        number = abs(number)
    if number.is_integer():
        text = f"{int(number):,}"
    else:
        rounded = round(number, 6)
        text = f"{rounded:,.6f}".rstrip("0").rstrip(".")
    percent_column = bool(re.search(r"percent|pct|ratio|rate|share|proportion", str(column or ""), re.IGNORECASE))
    show_percent = percent_suffix or (
        bool(_PERCENT_QUESTION_RE.search(str(question or "")))
        and (percent_column or str(column or "").strip().lower() in {"value", "result"})
    )
    if show_percent:
        text += "%"
    return f"{prefix}{text}"


def _format_sql_value(value: Any, column: str, question: str) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return str(value)
        return _format_numeric_value(number, column, question)
    text = str(value)
    stripped = text.strip()
    if stripped.lower() in {"inf", "-inf", "nan", "+inf", "infinity", "-infinity"}:
        return text
    match = _NUMERIC_STRING_RE.match(stripped)
    if match:
        numeric_text = match.group("num").replace(",", "")
        try:
            number = float(numeric_text)
        except ValueError:
            return text
        if match.group("sign") == "-":
            number = -number
        return _format_numeric_value(
            number,
            column,
            question,
            prefix=match.group("prefix") or "",
            percent_suffix=bool(match.group("suffix")),
        )
    return text


def _profile_summary(profile: dict[str, Any]) -> str:
    if not isinstance(profile, dict) or not profile:
        return ""
    parts: list[str] = []
    distinct = profile.get("distinct_count")
    if distinct is not None:
        parts.append(f"distinct={int(distinct)}")
    nulls = profile.get("null_count")
    if nulls:
        parts.append(f"nulls={int(nulls)}")
    top_values = profile.get("top_values")
    if isinstance(top_values, list) and top_values:
        rendered = []
        for item in top_values[:6]:
            if isinstance(item, dict):
                rendered.append(f"{str(item.get('value'))[:40]}({item.get('count')})")
            else:
                rendered.append(str(item)[:40])
        parts.append("values=[" + ", ".join(rendered) + "]")
    else:
        samples = profile.get("sample_values")
        if isinstance(samples, list) and samples:
            parts.append("sample=[" + ", ".join(str(v)[:40] for v in samples[:3]) + "]")
    if profile.get("min") is not None and profile.get("max") is not None:
        parts.append(f"range=[{str(profile.get('min'))[:30]}..{str(profile.get('max'))[:30]}]")
    return ("; " + "; ".join(parts)) if parts else ""


_SQL_PROMPT_CHARS_PER_TOKEN = 2.7


def _prompt_token_estimate(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / _SQL_PROMPT_CHARS_PER_TOKEN))


def _trim_prompt_text(text: str, max_tokens: int) -> str:
    if not text or max_tokens <= 0:
        return ""
    if _prompt_token_estimate(text) <= max_tokens:
        return text
    max_chars = max(0, int(max_tokens * _SQL_PROMPT_CHARS_PER_TOKEN))
    if max_chars <= 0:
        return ""
    suffix = "\n[...trimmed for context window...]"
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)].rstrip() + suffix


def _compact_sql_schema_card(card: dict[str, Any]) -> str:
    table_name = str(card.get("table_name") or "")
    column_names = [str(name) for name in (card.get("column_names") or []) if str(name)]
    if not column_names:
        raw = str(card.get("text") or "")
        if table_name and f"DuckDB table: {table_name}" not in raw:
            raw = f"DuckDB table: {table_name}\n{raw}"
        return raw
    column_types = card.get("column_types") if isinstance(card.get("column_types"), dict) else {}
    headers = [str(h) for h in (card.get("column_headers") or [])]
    header_aligned = len(headers) == len(column_names)
    columns: list[str] = []
    for index, name in enumerate(column_names[:120]):
        original = headers[index] if header_aligned else ""
        col_type = column_types.get(name) or "VARCHAR"
        if original and original != name:
            safe_original = original.replace('"', "'")
            columns.append(f'{name} ({col_type}, source header "{safe_original}")')
        else:
            columns.append(f"{name} ({col_type})")
    lines = [
        f"Source file: {card.get('file_path') or ''}",
        f"DuckDB table: {table_name}",
        f"Table: {card.get('sheet_name') or ''}",
        f"Rows: {int(card.get('row_count') or 0)}",
        "Columns: " + ", ".join(columns),
    ]
    return "\n".join(lines)


def _sql_schema_card_details(card: dict[str, Any]) -> str:
    parts: list[str] = []
    context_text = str(card.get("context_text") or "").strip()
    if context_text:
        parts.append("Context: " + context_text[:300])
    row_labels = [str(label) for label in (card.get("row_labels") or []) if str(label).strip()]
    if row_labels:
        parts.append("Row labels: " + "; ".join(row_labels[:15])[:500])
    profiles = card.get("profiles") if isinstance(card.get("profiles"), dict) else {}
    profile_parts: list[str] = []
    for name in card.get("column_names") or []:
        profile = profiles.get(str(name))
        if isinstance(profile, dict):
            summary = _profile_summary(profile).lstrip("; ").strip()
            if summary:
                profile_parts.append(f"{name}: {summary}")
    if profile_parts:
        parts.append("Profiles: " + "; ".join(profile_parts)[:800])
    samples = [str(row) for row in (card.get("sample_rows") or []) if str(row).strip()]
    if samples:
        parts.append("Sample rows:\n- " + "\n- ".join(sample[:300] for sample in samples[:2]))
    return "\n".join(parts)


def _fit_sql_schema_text(schema_cards: list[dict[str, Any]], max_tokens: int) -> str:
    if not schema_cards or max_tokens <= 0:
        return ""
    briefs = [_compact_sql_schema_card(card) for card in schema_cards]
    total_tokens = sum(_prompt_token_estimate(brief) for brief in briefs)
    remaining = max_tokens
    blocks: list[str] = []
    if total_tokens <= max_tokens:
        detail_remaining = max(20, max_tokens - total_tokens - 20)
        for brief, card in zip(briefs, schema_cards):
            if not brief:
                continue
            blocks.append(brief)
            details = _sql_schema_card_details(card)
            if details and detail_remaining > 60:
                detail_budget = min(detail_remaining - 20, 260)
                piece = _trim_prompt_text(details, detail_budget)
                if piece:
                    blocks.append(piece)
                    detail_remaining -= _prompt_token_estimate(piece)
        return "\n\n".join(blocks)
    per_card = max(0, (max_tokens - 20) // len(briefs))
    if per_card >= 60:
        for brief in briefs:
            if remaining <= 0:
                break
            piece = _trim_prompt_text(brief, min(per_card, remaining))
            if not piece:
                continue
            blocks.append(piece)
            remaining -= _prompt_token_estimate(piece) + 2
        return "\n\n".join(blocks)
    for brief in briefs:
        if remaining <= 20:
            break
        piece = _trim_prompt_text(brief, remaining)
        if not piece:
            continue
        blocks.append(piece)
        remaining -= _prompt_token_estimate(piece) + 2
    return "\n\n".join(blocks)


def build_sql_user_prompt(
    *,
    message: str,
    dataset_root: str,
    schema_cards: list[dict[str, Any]],
    rel_text: str,
    entity_hints: str,
    guidance: str,
    n_ctx: int,
    max_tokens: int,
    extra_tail: str = "",
) -> str:
    prefix = (
        f"Question:\n{message}\n\nSelected dataset: {dataset_root or 'unknown'}"
        "\n\nAvailable table schemas:\n"
    )
    tail = "\n\nSQL:"
    available = max(
        256,
        int(n_ctx or 8192)
        - _prompt_token_estimate(SQL_SYSTEM_PROMPT)
        - max(int(max_tokens), int((n_ctx or 8192) * 0.10))
        - 256,
    )
    entity_text = _trim_prompt_text(entity_hints, min(1100, int(available * 0.22))) if entity_hints else ""
    joins_text = _trim_prompt_text(rel_text, min(650, int(available * 0.14))) if rel_text else ""
    guidance_text = _trim_prompt_text(guidance, min(320, int(available * 0.07))) if guidance else ""
    extra_text = _trim_prompt_text(extra_tail, min(1400, int(available * 0.30))) if extra_tail else ""

    def fixed_sections() -> str:
        sections = []
        if joins_text:
            sections.append("\n\nLikely joins (only use joins implied by the question):\n" + joins_text)
        if entity_text:
            sections.append("\n\nResolved entity matches (authoritative; use these exact stored values):\n" + entity_text)
        if guidance_text:
            sections.append("\n\nCalculation guidance:\n" + guidance_text)
        if extra_text:
            sections.append(extra_text)
        return "".join(sections) + tail

    suffix = fixed_sections()
    schema_budget = available - _prompt_token_estimate(prefix) - _prompt_token_estimate(suffix)
    if schema_budget < 320:
        entity_text = ""
        joins_text = ""
        guidance_text = ""
        suffix = fixed_sections()
        schema_budget = available - _prompt_token_estimate(prefix) - _prompt_token_estimate(suffix)
    schema_text = _fit_sql_schema_text(schema_cards, max(160, schema_budget)) if schema_budget > 0 else ""
    return prefix + schema_text + suffix
