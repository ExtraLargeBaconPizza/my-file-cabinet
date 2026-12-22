from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable

from backend.rag.agent import AgenticMultihop
from backend.rag.context_manager import ContextManager
from backend.rag.entity_resolver import build_entity_hints
from backend.rag.grounding import AnswerVerifier, compute_answer_confidence, trim_citations
from backend.rag.llm_client import LlamaCppClient
from backend.rag.prompts import build_system_prompt, get_domain_preset, grounded_refusal
from backend.rag.retriever import HybridRetriever
from backend.rag.router import IntentRouter
from backend.rag.sql_tool import (
    SQL_SYSTEM_PROMPT,
    DuckDBSQLTool,
    classify_result_problem,
    relationships_prompt,
    sql_semantic_issue,
    validate_read_only_sql,
)
from backend.storage.lancedb_store import open_chunks_table, table_to_rows
from backend.storage.sqlite_store import (
    get_chat_session,
    get_connection,
    list_chat_messages,
    update_chat_session_title,
)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _table_name_for(file_id: Any, sheet_name: Any) -> str:
    from backend.storage.tabular_catalog import legacy_table_name

    return legacy_table_name(file_id, sheet_name)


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


def list_indexed_table_cards(*, duckdb_path=None, limit: int = 500, include_samples: bool = True) -> list[dict[str, Any]]:
    """Return schema, provenance, and profile metadata for indexed DuckDB tables."""
    from backend.storage.duckdb_store import open_duckdb
    from backend.storage.tabular_catalog import (
        collection_label_for_root,
        dataset_id_for_root,
        dataset_root_for_file,
        legacy_table_name,
    )

    cards: list[dict[str, Any]] = []
    try:
        with open_duckdb(duckdb_path) as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT file_id, file_path, sheet_name, row_count, column_headers_json,
                           table_name, dataset_id, dataset_root, folder_id,
                           content_hash, columns_json, profiles_json
                    FROM tabular_files
                    ORDER BY file_path, sheet_name
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
            except Exception:
                try:
                    legacy_rows = conn.execute(
                        """
                        SELECT file_id, file_path, sheet_name, row_count, column_headers_json
                        FROM tabular_files
                        ORDER BY file_path, sheet_name
                        LIMIT ?
                        """,
                        (max(1, int(limit)),),
                    ).fetchall()
                except Exception:
                    legacy_rows = conn.execute(
                        """
                        SELECT file_id, file_path, sheet_name, row_count
                        FROM tabular_files
                        ORDER BY file_path, sheet_name
                        LIMIT ?
                        """,
                        (max(1, int(limit)),),
                    ).fetchall()
                rows = [tuple(r) + (None, None, None, None, None, None, None) for r in legacy_rows]
            all_relationships: list[dict[str, Any]] = []
            try:
                rel_rows = conn.execute(
                    """
                    SELECT dataset_id, from_table, from_column, to_table, to_column, confidence, reason
                    FROM tabular_relationships
                    """
                ).fetchall()
                for row in rel_rows:
                    all_relationships.append({
                        "dataset_id": row[0],
                        "from_table": row[1],
                        "from_column": row[2],
                        "to_table": row[3],
                        "to_column": row[4],
                        "confidence": float(row[5] or 0.0),
                        "reason": str(row[6] or ""),
                    })
            except Exception:
                all_relationships = []
            for (file_id, file_path, sheet_name, row_count, headers_json,
                 stored_table_name, stored_dataset_id, stored_dataset_root, folder_id,
                 content_hash, columns_json, profiles_json) in rows:
                if file_id is None:
                    continue
                table_name = str(stored_table_name or legacy_table_name(file_id, sheet_name))
                dataset_root = str(stored_dataset_root or dataset_root_for_file(str(file_path or "")))
                dataset_id = str(stored_dataset_id or dataset_id_for_root(dataset_root))
                try:
                    header_map = json.loads(headers_json or "{}") or {}
                except Exception:
                    header_map = {}
                try:
                    profiles = json.loads(profiles_json or "{}") or {}
                except Exception:
                    profiles = {}
                if not isinstance(profiles, dict):
                    profiles = {}
                try:
                    stored_columns = json.loads(columns_json or "{}") or {}
                except Exception:
                    stored_columns = {}
                if isinstance(stored_columns, list):
                    stored_column_types = {
                        str(item.get("name")): str(item.get("type"))
                        for item in stored_columns
                        if isinstance(item, dict) and item.get("name")
                    }
                elif isinstance(stored_columns, dict):
                    stored_column_types = {
                        str(name): str(meta.get("type"))
                        for name, meta in stored_columns.items()
                        if isinstance(meta, dict) and meta.get("type")
                    }
                else:
                    stored_column_types = {}
                display_cols: list[str] = []
                column_names: list[str] = []
                column_headers: list[str] = []
                column_types: dict[str, str] = {}
                try:
                    safe_table = table_name.replace('"', '""')
                    col_rows = conn.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
                    for col in col_rows[:200]:
                        name = str(col[1])
                        col_type = str(col[2] or stored_column_types.get(name) or "VARCHAR").upper()
                        column_names.append(name)
                        column_types[name] = col_type
                        original = header_map.get(name) if isinstance(header_map, dict) else None
                        if original is not None and str(original).strip():
                            column_headers.append(str(original))
                        label = f"{original} [{name}]" if original and str(original) != name else name
                        display_cols.append(
                            f"{label} ({col_type}){_profile_summary(profiles.get(name) or {})}"
                        )
                except Exception:
                    pass
                sample_lines: list[str] = []
                if include_samples:
                    try:
                        safe_table = table_name.replace('"', '""')
                        rel = conn.execute(f'SELECT * FROM "{safe_table}" LIMIT 2')
                        sample_cols = [str(d[0]) for d in rel.description] if rel.description else column_names
                        for sample_row in rel.fetchall():
                            record = {str(col): str(value)[:120] for col, value in zip(sample_cols, sample_row)}
                            sample_lines.append(json.dumps(record, ensure_ascii=False, default=str)[:500])
                    except Exception:
                        sample_lines = []
                dataset_label = collection_label_for_root(dataset_root)
                table_relationships = [
                    rel for rel in all_relationships
                    if str(rel.get("from_table") or "").lower() == table_name.lower()
                    or str(rel.get("to_table") or "").lower() == table_name.lower()
                ]
                text = (
                    f"Source file: {file_path}\n"
                    f"Dataset: {dataset_label} ({dataset_root})\n"
                    f"DuckDB table: {table_name}\nTable: {sheet_name}\nRows: {int(row_count or 0)}"
                )
                if display_cols:
                    text += "\nColumns:\n- " + "\n- ".join(display_cols)
                if sample_lines:
                    text += "\nSample rows:\n- " + "\n- ".join(sample_lines)
                cards.append({
                    "file_id": file_id,
                    "file_path": str(file_path or ""),
                    "section_header": f"Table Schema: {sheet_name}",
                    "text": text,
                    "table_name": table_name,
                    "sheet_name": str(sheet_name),
                    "row_count": int(row_count or 0),
                    "dataset_id": dataset_id,
                    "dataset_root": dataset_root,
                    "dataset_label": dataset_label,
                    "folder_id": folder_id,
                    "column_names": column_names,
                    "column_headers": column_headers,
                    "column_types": column_types,
                    "profiles": profiles,
                    "relationships": table_relationships,
                    "sample_rows": sample_lines,
                })
    except Exception:
        pass
    return cards


def find_schema_cards(query: str, *, lancedb_dir=None, duckdb_path=None, limit: int = 6) -> list[dict[str, Any]]:
    """Return canonical DuckDB catalog cards, falling back to legacy LanceDB cards."""
    db_cards = list_indexed_table_cards(duckdb_path=duckdb_path, limit=max(int(limit), 500))
    if db_cards:
        relevant = _pick_relevant_schema_cards(query, db_cards)
        if relevant:
            return relevant[:limit]
        return db_cards[:limit]
    try:
        table = open_chunks_table(lancedb_dir) if lancedb_dir else open_chunks_table()
    except Exception:
        return []
    cards: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    ql = (query or "").lower()
    wants_tabular = any(k in ql for k in ("excel", "xlsx", "xls", "csv", "tsv", "spreadsheet", "workbook", "sheet", "tabular", "table"))
    try:
        rows = table.search(query, query_type="fts").limit(80).to_list()
    except Exception:
        pass
    if not rows or wants_tabular:
        try:
            rows = rows + table_to_rows(
                table,
                columns=["file_id", "file_path", "file_type", "section_header", "text"],
            )
        except Exception:
            pass
    seen: set[tuple[Any, str]] = set()
    for r in rows:
        header = str(r.get("section_header", "") or "")
        text = str(r.get("text", "") or "")
        file_type = str(r.get("file_type", "") or "").lower()
        fpath = str(r.get("file_path") or "")
        ext = Path(fpath).suffix.lower().lstrip(".")
        looks_like_schema = header.startswith("Table Schema:") or "Table Schema:" in text[:60] or (file_type in {"xlsx", "xls", "ods", "csv", "tsv", "parquet", "json", "jsonl", "schema_card"} and ("Columns:" in text and "Rows:" in text)) or (ext in {"xlsx", "xls", "ods", "csv", "tsv", "parquet"} and ("Columns:" in text and "Rows:" in text))
        if not looks_like_schema:
            continue
        key = (r.get("file_id"), header or Path(fpath).name or text[:120])
        if key in seen:
            continue
        seen.add(key)
        sheet_name = header.replace("Table Schema:", "").strip() if header.startswith("Table Schema:") else ""
        if not sheet_name:
            m_table = re.search(r"^Table:\s*(.+)$", text, re.MULTILINE)
            if m_table:
                sheet_name = m_table.group(1).strip()
        table_name = _infer_table_name(text)
        if r.get("file_id") is not None and sheet_name:
            from backend.storage.tabular_catalog import legacy_table_name

            table_name = legacy_table_name(r.get("file_id"), sheet_name)
        card_text = f"DuckDB table: {table_name}\n{text}" if table_name else text
        if fpath and fpath not in card_text:
            card_text = f"Source file: {fpath}\n{card_text}"
        cards.append({
            "file_id": r.get("file_id"),
            "file_path": fpath,
            "section_header": header or f"Table Schema: {sheet_name or Path(fpath).stem}",
            "text": card_text,
            "table_name": table_name,
            "sheet_name": sheet_name,
        })
    return cards[: max(1, int(limit))]


_FILTER_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for",
    "from", "by", "with", "and", "or", "what", "which", "who", "when", "where", "why",
    "how", "did", "does", "do", "at", "as", "it", "its", "that", "this", "has", "have",
    "had", "will", "would", "should", "can", "could", "about", "there", "their",
}
_TABULAR_KEYWORDS = ("excel", "xlsx", "xls", "csv", "tsv", "spreadsheet", "workbook", "sheet", "tabular", "table")
_TABULAR_QUESTION_CUE_RE = re.compile(
    r"\b(totals?|sums?|averages?|avg|means?|counts?|how many|number of|max(?:imum)?|min(?:imum)?|group by|top\s+\d+|"
    r"highest|lowest|largest|smallest|percent(?:age)?|ratios?|proportions?|rates?|increases?|decreases?|changes?|"
    r"differences?|rank|order|sort|compare|most recent|latest|earliest|aggregate|combined|"
    r"summ?(?:ed|ing)?|median|mode|stddev|variance|trend|breakdown|distribution)\b",
    re.IGNORECASE,
)


def _is_analytical_question(question: str) -> bool:
    """Return True when a prose-only fallback must not stand in for SQL."""
    from backend.rag.answer_policy import detect_question_shape

    if detect_question_shape(question) == "quantitative":
        return True
    return bool(_TABULAR_QUESTION_CUE_RE.search(str(question or "")))
_SCHEMA_BOILERPLATE_TOKENS = {
    "duckdb", "table", "tables", "source", "header", "headers", "rows", "columns", "column",
    "sample", "schema", "min", "max", "object", "int64", "float64", "unknown",
}
_SCHEMA_META_STOPTOKENS = {
    "sample", "data", "dataset", "file", "files", "sheet", "table", "tables", "csv", "tsv",
    "xlsx", "xls", "json", "jsonl", "parquet", "source", "docs", "document", "documents",
    "index", "export", "report", "reports", "tbl",
}
_SCHEMA_GENERIC_TOKENS = {
    "address", "addres", "city", "state", "county", "zip", "country",
    "date", "dates", "day", "month", "year", "time", "recorded", "contained",
    "id", "ids", "code", "codes", "type", "types", "status", "description", "desc",
    "value", "values", "number", "numbers", "num", "name", "names", "first", "last", "middle",
    "gender", "birthdate", "deathdate", "subject", "sender", "recipient", "email", "mail",
    "patient", "patients", "person", "people", "condition", "conditions",
    "medication", "medications", "encounter", "encounters", "entry", "entries",
    "record", "records", "row", "rows", "item", "items", "data", "info",
    "detail", "details", "note", "notes", "total", "count", "amount", "price",
    "open", "sample", "report", "reports", "document", "documents", "doc", "docs",
    "file", "files", "table", "tables", "sheet", "sheets", "list", "field", "fields",
}
_CHUNK_TAG_RE = re.compile(r"^\[[^\]]+\]\s*", re.MULTILINE)


def _is_distinctive_schema_token(token: str) -> bool:
    token = str(token or "").lower()
    return (
        len(token) >= 2
        and token not in _SCHEMA_GENERIC_TOKENS
        and token not in _SCHEMA_META_STOPTOKENS
        and token not in _SCHEMA_BOILERPLATE_TOKENS
        and not any(ch.isdigit() for ch in token)
    )


def _distinctive_schema_tokens(text: str) -> set[str]:
    return {tok for tok in _query_tokens(text) if _is_distinctive_schema_token(tok)}


def _identity_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-/.]+", " ", str(value or "").lower())).strip()


def _references_table_identity(query: str, card: dict[str, Any]) -> bool:
    q = _identity_text(query)
    file_path = str(card.get("file_path") or "")
    candidates = [
        Path(file_path).name,
        Path(file_path).stem,
        str(card.get("table_name") or ""),
        str(card.get("sheet_name") or ""),
    ]
    trailing_generic = {"sample", "table", "data", "dataset", "file", "report", "sheet"}
    for raw_name in candidates:
        name = _identity_text(raw_name)
        variants = [name]
        parts = name.split()
        while len(parts) > 2 and parts[-1] in trailing_generic:
            parts = parts[:-1]
            variants.append(" ".join(parts))
        for variant in variants:
            if len(variant) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", q):
                return True
    return False


def _table_sample_tokens(card: dict[str, Any]) -> set[str]:
    parts: list[str] = []
    for row in (card.get("sample_rows") or [])[:5]:
        if isinstance(row, dict):
            parts.append(" ".join(f"{k} {v}" for k, v in row.items()))
        else:
            parts.append(str(row))
    if not parts:
        text = str(card.get("text") or "")
        if "Sample rows:" in text:
            parts.append(text.split("Sample rows:", 1)[1])
    if not parts:
        return set()
    return _distinctive_schema_tokens(" ".join(parts))


_UNCOUNTABLE_SCHEMA_TOKENS = {"series", "species", "news", "analysis", "basis", "thesis", "axis"}


def _canonical_schema_token(token: str) -> str:
    tok = str(token or "").lower()
    if tok in _UNCOUNTABLE_SCHEMA_TOKENS:
        return tok
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("sses", "ches", "shes", "xes", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _query_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", str(text or "").lower()):
        if len(tok) < 2 or tok in _FILTER_STOPWORDS or tok.isdigit():
            continue
        canonical = _canonical_schema_token(tok)
        if len(canonical) >= 2:
            out.add(canonical)
    return out


def _looks_like_table_ref(query: str, table_name: str, sheet_name: str, file_path: str) -> bool:
    q = query.lower()
    hay = " ".join([table_name, sheet_name, file_path]).lower()
    tokens = [t for t in re.split(r"[^a-z0-9_]+", hay) if len(t) >= 4]
    return any(t in q for t in tokens)


def _has_tabular_cue(query: str) -> bool:
    ql = str(query or "").lower()
    return any(k in ql for k in _TABULAR_KEYWORDS) or bool(_TABULAR_QUESTION_CUE_RE.search(ql))


def _card_column_metadata(card: dict[str, Any]) -> tuple[list[str], list[str], set[str]]:
    names = [str(x) for x in (card.get("column_names") or []) if str(x).strip()]
    headers = [str(x) for x in (card.get("column_headers") or []) if str(x).strip()]
    if names or headers:
        tokens = _query_tokens(" ".join([*names, *headers])) - _SCHEMA_BOILERPLATE_TOKENS
        return names, headers, tokens
    text = str(card.get("text") or "")
    block = text.split("Sample rows:", 1)[0]
    if "Columns:" in block:
        block = block.split("Columns:", 1)[1]
    for line in block.splitlines():
        item = line.strip()
        if not item.startswith("- "):
            continue
        item = item[2:].strip()
        if not item:
            continue
        first = item.split()[0]
        if first and len(first) < 80:
            names.append(first)
        m_hdr = re.search(r"source header:\s*([^)]+)\)", item, re.IGNORECASE)
        if m_hdr:
            headers.append(m_hdr.group(1).strip())
    tokens = _query_tokens(block) - _SCHEMA_BOILERPLATE_TOKENS
    return names, headers, tokens


_QUERY_IDENTIFIER_RE = re.compile(
    r"\b(?:"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|(?=[A-Za-z0-9_-]{5,}\b)(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+"
    r"|\d{5,}"
    r")\b"
)
_RECORD_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "for", "to", "from", "by", "as",
    "is", "are", "was", "were", "be", "been", "being", "what", "which", "who", "whom", "whose",
    "where", "when", "why", "how", "many", "much", "does", "do", "did", "has", "have", "had",
    "will", "would", "should", "can", "could", "about", "there", "their", "them", "they", "we",
    "you", "your", "our", "it", "its", "this", "that", "these", "those", "with", "under", "within",
    "sample", "dataset", "data", "file", "files", "table", "tables", "sheet", "csv", "tsv", "json",
    "jsonl", "geojson", "report", "reports", "document", "documents", "row", "rows", "entry",
    "entries", "value", "values", "recorded", "feature", "features", "field", "fields", "column",
    "columns", "list", "show", "give", "find", "total", "number", "numbers", "record", "records",
}


_QUOTED_SPAN_RE = re.compile(r'"[^"]*"|\x27[^\x27]*\x27')


def _query_identifiers(query: str) -> list[str]:
    seen: list[str] = []
    cleaned = _QUOTED_SPAN_RE.sub(" ", str(query or ""))
    for match in _QUERY_IDENTIFIER_RE.finditer(cleaned):
        value = match.group(0).strip()
        low = value.lower()
        if low in {"yyyy-mm-dd", "yyyy", "mm-dd"}:
            continue
        if value not in seen:
            seen.append(value)
    return seen[:12]


def _record_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in re.findall(r"[a-z0-9]+", str(text or "").lower()):
        if len(raw) < 2 or raw in _RECORD_STOPWORDS:
            continue
        canonical = _canonical_schema_token(raw)
        if len(canonical) >= 2 and canonical not in _RECORD_STOPWORDS:
            tokens.add(canonical)
    return tokens


def _record_token_hits(query_tokens: set[str], hay_words: set[str]) -> set[str]:
    hits: set[str] = set()
    for token in query_tokens:
        if token in hay_words:
            hits.add(token)
            continue
        if len(token) < 4:
            continue
        if any(token in word or word in token for word in hay_words if len(word) >= 4):
            hits.add(token)
    return hits


def _card_record_details(query: str, card: dict[str, Any]) -> dict[str, Any]:
    query_tokens = _record_tokens(query)
    identity = " ".join([
        Path(str(card.get("file_path") or "")).stem,
        str(card.get("file_path") or ""),
        str(card.get("sheet_name") or ""),
        str(card.get("table_name") or ""),
        str(card.get("dataset_label") or ""),
    ])
    columns = " ".join(
        [str(x) for x in (card.get("column_names") or [])]
        + [str(x) for x in (card.get("column_headers") or [])]
    )
    meta_words = _record_tokens(identity)
    col_words = _record_tokens(columns)
    meta_hits = _record_token_hits(query_tokens, meta_words)
    col_hits = _record_token_hits(query_tokens, col_words)
    identifiers = _query_identifiers(query)
    return {
        "meta_hits": meta_hits,
        "col_hits": col_hits,
        "identifiers": identifiers,
        "score": 3 * len(meta_hits) + len(col_hits) + (2 if identifiers else 0),
    }


def _card_match_details(query: str, card: dict[str, Any]) -> dict[str, Any] | None:
    q_tokens = _distinctive_schema_tokens(query)
    if not q_tokens:
        return None
    q_lower = str(query or "").lower()
    file_name = Path(str(card.get("file_path") or "")).name
    meta_tokens = _distinctive_schema_tokens(
        " ".join([file_name, str(card.get("table_name") or ""), str(card.get("sheet_name") or "")])
    )
    names, headers, column_tokens = _card_column_metadata(card)
    column_tokens = {
        tok
        for tok in column_tokens
        if _is_distinctive_schema_token(tok)
    }
    meta_overlap = q_tokens & meta_tokens
    col_overlap = q_tokens & (column_tokens - meta_tokens)
    phrase_hits: set[str] = set()
    for label in [*names, *headers]:
        value = str(label).strip().lower()
        if len(value) < 3 or not _distinctive_schema_tokens(value):
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])", q_lower):
            phrase_hits.add(value)
    sample_tokens = _table_sample_tokens(card)
    sample_overlap = (q_tokens & sample_tokens) - meta_overlap - col_overlap
    score = 3 * len(meta_overlap) + len(col_overlap) + 3 * len(phrase_hits) + 2 * min(4, len(sample_overlap))
    return {
        "score": score,
        "meta_overlap": meta_overlap,
        "col_overlap": col_overlap,
        "phrase_hits": phrase_hits,
        "sample_overlap": sample_overlap,
    }


def _schema_card_score(query: str, card: dict[str, Any]) -> int:
    details = _card_match_details(query, card)
    return int(details["score"]) if details else 0


def match_indexed_tabular_tables(
    query: str,
    *,
    duckdb_path=None,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Find indexed tables whose file/sheet/column metadata matches a question."""
    from backend.rag.answer_policy import detect_question_shape

    if detect_question_shape(query) == "classification":
        return []
    cards = list_indexed_table_cards(duckdb_path=duckdb_path, include_samples=False)
    if not cards:
        return []
    has_cue = _has_tabular_cue(query)
    matches: list[tuple[int, dict[str, Any]]] = []
    record_cue = bool(re.search(
        r"\b(?:dataset|feature|uniqueid|records?|rows?|permit|building|patient|job)\b",
        str(query or "").lower(),
    ))
    for card in cards:
        details = _card_match_details(query, card)
        record = _card_record_details(query, card)
        record_accepted = bool(
            record["identifiers"]
            and (record["meta_hits"] or record["col_hits"])
        ) or bool(
            len(record["col_hits"]) >= 2
            and len(record["meta_hits"]) >= 1
            and record_cue
        )
        legacy_accepted = False
        if details is not None:
            meta_overlap = details["meta_overlap"]
            col_overlap = details["col_overlap"]
            phrase_hits = details["phrase_hits"]
            explicit_ref = _references_table_identity(query, card)
            suffix = Path(str(card.get("file_path") or "")).suffix.lower()
            native_table = suffix in {".csv", ".tsv", ".xlsx", ".xls", ".ods", ".parquet", ".json", ".jsonl", ".ndjson", ".geojson"}
            explicit_ok = explicit_ref and (native_table or has_cue or record_accepted)
            legacy_accepted = bool(
                explicit_ok
                or (has_cue and (meta_overlap or col_overlap or phrase_hits))
            )
        if legacy_accepted or record_accepted:
            match_score = max(
                int(details["score"]) if details else 0,
                int(record["score"]) if record_accepted else 0,
            )
            if match_score > 0:
                matches.append((match_score, card))
    if not matches:
        return []
    matches.sort(key=lambda item: item[0], reverse=True)
    top_score = matches[0][0]
    threshold = max(2, (top_score * 2 + 2) // 3)
    return [card for score, card in matches if score >= threshold][: max(1, int(limit))]


def _pick_relevant_schema_cards(query: str, schema_cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    has_tabular_intent = _has_tabular_cue(query)
    scored = [(_schema_card_score(query, card), card) for card in schema_cards]
    scored = [(score, card) for score, card in scored if score > 0]
    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        top_score = scored[0][0]
        if top_score >= 2:
            threshold = max(2, (top_score * 2 + 2) // 3)
            return [card for score, card in scored if score >= threshold][:4]
        if top_score >= 1 and has_tabular_intent:
            return [card for _, card in scored[:2]]
    if has_tabular_intent and len(schema_cards) <= 3:
        return schema_cards[:3]
    return []


def _normalize_card_scope(card: dict[str, Any]) -> dict[str, Any]:
    from backend.storage.tabular_catalog import dataset_id_for_root, dataset_root_for_file

    out = dict(card)
    file_path = str(out.get("file_path") or "")
    root = str(out.get("dataset_root") or dataset_root_for_file(file_path) if file_path else out.get("dataset_root") or "")
    if root:
        from backend.storage.tabular_catalog import collection_label_for_root

        out["dataset_root"] = root
        out["dataset_label"] = str(out.get("dataset_label") or collection_label_for_root(root))
        out["dataset_id"] = str(out.get("dataset_id") or dataset_id_for_root(root))
    else:
        out.setdefault("dataset_id", f"file:{out.get('file_id')}")
        out.setdefault("dataset_root", "")
        out.setdefault("dataset_label", Path(file_path).name if file_path else "dataset")
    return out


def _card_matches_file_type(card: dict[str, Any], file_type: str) -> bool:
    normalized = str(file_type or "").strip().lower().lstrip(".")
    if not normalized:
        return True
    ext = Path(str(card.get("file_path") or "")).suffix.lower().lstrip(".")
    aliases = {
        "excel": {"xlsx", "xls", "ods"},
        "spreadsheet": {"xlsx", "xls", "ods"},
        "workbook": {"xlsx", "xls", "ods"},
        "csv": {"csv"},
        "tsv": {"tsv"},
    }
    allowed = aliases.get(normalized, {normalized})
    return ext in allowed


def _apply_card_scope(
    cards: list[dict[str, Any]],
    *,
    filters: dict[str, Any] | None = None,
    dataset_id: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    filters = filters or {}
    folder = str(filters.get("folder") or "").strip().lower()
    file_type = str(filters.get("file_type") or "").strip().lower()
    for raw in cards:
        card = _normalize_card_scope(raw)
        if dataset_id and str(card.get("dataset_id")) != str(dataset_id):
            continue
        if folder:
            root = str(card.get("dataset_root") or "").lower()
            fpath = str(card.get("file_path") or "").lower()
            label = str(card.get("dataset_label") or "").lower()
            if folder not in root and folder not in fpath and folder not in label:
                continue
        if file_type and not _card_matches_file_type(card, file_type):
            continue
        out.append(card)
    return out


def _tabular_card_score(query: str, card: dict[str, Any]) -> int:
    query_tokens = _query_tokens(query)
    identity = " ".join(
        [
            Path(str(card.get("file_path") or "")).stem,
            str(card.get("sheet_name") or ""),
            str(card.get("table_name") or ""),
            str(card.get("dataset_label") or ""),
        ]
    )
    id_tokens = _query_tokens(identity)
    columns = [str(x) for x in (card.get("column_names") or [])] + [
        str(x) for x in (card.get("column_headers") or [])
    ]
    col_tokens = _query_tokens(" ".join(columns))
    score = 3 * len(query_tokens & id_tokens) + len(query_tokens & col_tokens)
    score += 2 * min(4, len(_distinctive_schema_tokens(query) & _table_sample_tokens(card)))
    if _references_table_identity(query, card):
        score += 10
    return score


def _order_cards_in_dataset(
    cards: list[dict[str, Any]],
    scores: dict[int, int],
    *,
    has_cue: bool,
    limit: int,
) -> list[dict[str, Any]]:
    limit = max(1, int(limit))
    if not cards:
        return []
    positive = sorted((c for c in cards if scores.get(id(c), 0) > 0), key=lambda c: (-scores.get(id(c), 0), str(c.get("file_path") or ""), str(c.get("sheet_name") or "")))
    if not positive:
        if has_cue and len(cards) <= limit:
            return sorted(cards, key=lambda c: (str(c.get("file_path") or ""), str(c.get("sheet_name") or "")))
        return []
    if len(cards) <= limit:
        # A single dataset is joinable as a unit; include all of its tables but keep
        # the positively matched tables first for citations and prompt attention.
        ordered = list(positive)
        seen = {id(c) for c in ordered}
        for c in sorted(cards, key=lambda c: (str(c.get("file_path") or ""), str(c.get("sheet_name") or ""))):
            if id(c) not in seen:
                ordered.append(c)
                seen.add(id(c))
        return ordered
    by_table = {str(c.get("table_name") or "").lower(): c for c in cards if c.get("table_name")}
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    queue = list(positive)
    while queue and len(selected) < limit:
        card = queue.pop(0)
        if id(card) in seen:
            continue
        seen.add(id(card))
        selected.append(card)
        for rel in card.get("relationships") or []:
            other_name = ""
            if str(rel.get("from_table") or "").lower() == str(card.get("table_name") or "").lower():
                other_name = str(rel.get("to_table") or "").lower()
            elif str(rel.get("to_table") or "").lower() == str(card.get("table_name") or "").lower():
                other_name = str(rel.get("from_table") or "").lower()
            other = by_table.get(other_name)
            if other is not None and id(other) not in seen:
                queue.append(other)
    # Only join-connected/positively matching tables are included when over budget.
    return selected


def select_tabular_schema_cards(
    query: str,
    *,
    schema_cards: list[dict[str, Any]] | None = None,
    duckdb_path=None,
    limit: int = 24,
    filters: dict[str, Any] | None = None,
    dataset_id: str | None = None,
    use_provided_cards: bool = False,
) -> list[dict[str, Any]]:
    """Select tables from one coherent dataset, never mixing unrelated sources."""
    cards = [] if use_provided_cards else list_indexed_table_cards(
        duckdb_path=duckdb_path,
        limit=max(int(limit), 500),
        include_samples=True,
    )
    if not cards:
        cards = list(schema_cards or [])
    if not cards:
        return []
    cards = _apply_card_scope(cards, filters=filters, dataset_id=dataset_id)
    if not cards:
        return []
    scores = {id(card): _tabular_card_score(query, card) for card in cards}
    has_cue = _has_tabular_cue(query)
    if not dataset_id:
        positive_datasets: dict[str, int] = {}
        for card in cards:
            score = scores.get(id(card), 0)
            if score <= 0:
                continue
            ds = str(card.get("dataset_id") or "")
            positive_datasets[ds] = positive_datasets.get(ds, 0) + score
        if positive_datasets:
            best_score = max(positive_datasets.values())
            tied = sorted(ds for ds, score in positive_datasets.items() if score == best_score)
            dataset_id = tied[0]
        elif has_cue:
            all_datasets = {str(c.get("dataset_id") or "") for c in cards}
            if len(all_datasets) == 1:
                dataset_id = next(iter(all_datasets))
            else:
                return []
        else:
            return []
    dataset_cards = [c for c in cards if str(c.get("dataset_id") or "") == str(dataset_id)]
    return _order_cards_in_dataset(dataset_cards, scores, has_cue=has_cue, limit=limit)


_DOC_QUOTE_EXT_RE = re.compile(r"\.(?:pdf|docx?|txt|csv|tsv|xlsx?|jsonl?|ndjson|geojson|eml|md)\b", re.IGNORECASE)


def _named_document_paths(query: str, hits: list[Any]) -> set[str]:
    phrases = re.findall(r'"([^"]+)"', query or "") + re.findall(r"'([^']+)'", query or "")
    doc_phrases = [
        raw.strip().lower()
        for raw in phrases
        if len(raw.strip()) >= 8 and (_DOC_QUOTE_EXT_RE.search(raw.strip()) or "_" in raw.strip())
    ]
    for phrase in doc_phrases:
        matched_paths: set[str] = set()
        for h in hits:
            text = str(getattr(h, "text", "") or "").lower()
            raw_fpath = str(getattr(h, "file_path", "") or "")
            if phrase in text or phrase in raw_fpath.lower():
                matched_paths.add(raw_fpath)
        if matched_paths:
            return matched_paths
    return set()


def _scope_hits_to_named_document(query: str, hits: list[Any]) -> list[Any]:
    if not hits:
        return hits
    matched_paths = _named_document_paths(query, hits)
    if matched_paths:
        matched_lower = {p.lower() for p in matched_paths}
        scoped = [h for h in hits if str(getattr(h, "file_path", "") or "").lower() in matched_lower]
        if scoped:
            return scoped
    return hits


_FILE_TYPE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "pdf": ("pdf",),
    "xlsx": ("xlsx", "excel", "spreadsheet", "workbook"),
    "xls": ("xls", "excel", "spreadsheet", "workbook"),
    "csv": ("csv",),
    "tsv": ("tsv",),
    "json": ("json", "geojson"),
    "jsonl": ("jsonl", "ndjson"),
    "ndjson": ("ndjson", "jsonl"),
    "geojson": ("geojson", "json"),
    "eml": ("eml", "email", "mail"),
    "msg": ("msg", "email", "mail"),
    "docx": ("docx", "word"),
    "doc": ("doc", "word"),
    "txt": ("txt", "text file"),
    "md": ("md", "markdown"),
    "png": ("png", "image"),
    "jpg": ("jpg", "jpeg", "image"),
    "jpeg": ("jpeg", "jpg", "image"),
}


def _sanitize_route_filters(filters: dict[str, Any] | None, *, sqlite_path=None, query: str = "") -> dict[str, Any]:
    out = dict(filters or {})
    ql = str(query or "").lower()
    ql_plain = re.sub(r'"[^"]*"|\'[^\']*\'', " ", ql)
    folder = out.get("folder")
    if folder:
        needle = str(folder).strip().lower()
        watched: list[str] = []
        try:
            conn = get_connection(sqlite_path) if sqlite_path else get_connection()
            try:
                watched = [str(row["path"]) for row in conn.execute("SELECT path FROM watched_folders WHERE enabled=1").fetchall()]
            finally:
                conn.close()
        except Exception:
            watched = []
        matched = False
        for path in watched:
            p = Path(path)
            if needle and (needle in p.as_posix().lower() or needle in p.name.lower() or p.name.lower() in needle):
                matched = True
                break
        if not matched:
            out.pop("folder", None)
    file_type = out.get("file_type")
    if file_type:
        normalized = str(file_type).strip().lower().lstrip(".")
        synonyms = _FILE_TYPE_SYNONYMS.get(normalized, (normalized,))
        if normalized and not any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", ql_plain) for term in synonyms):
            out.pop("file_type", None)
    if out.get("date_range"):
        from backend.rag.retriever import parse_date_range

        start, end = parse_date_range(out.get("date_range"))
        file_date_cue = re.search(
            r"\b(?:modified|updated|added|created|ingested|indexed|dated|file\s+date|effective\s+date|date\s+(?:of|on)\s+(?:the\s+)?files?)\b",
            ql,
        )

        def _valid_iso_date(value: str | None) -> bool:
            if not value:
                return True
            text = str(value).strip()
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
                return False
            try:
                date.fromisoformat(text)
                return True
            except ValueError:
                return False

        if file_date_cue and (start or end) and _valid_iso_date(start) and _valid_iso_date(end):
            out["date_range"] = {k: v for k, v in (("start", start), ("end", end)) if v}
        else:
            out.pop("date_range", None)
    return out


def _infer_table_name(text: str) -> str:
    m = re.search(r"Table:\s*([A-Za-z0-9_]+)", text)
    if m:
        name = m.group(1)
        return "tbl_" + re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()[:40]
    return "unknown_table"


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


class RAGService:
    def __init__(
        self,
        *,
        llm: LlamaCppClient | None = None,
        sqlite_path=None,
        lancedb_dir=None,
        duckdb_path=None,
        verifier: AnswerVerifier | None = None,
    ):
        self.llm = llm or LlamaCppClient()
        self.sqlite_path = sqlite_path
        self.lancedb_dir = lancedb_dir
        self.duckdb_path = duckdb_path
        self.router = IntentRouter(llm_client=self.llm)
        self.retriever = HybridRetriever(sqlite_path=sqlite_path, lancedb_dir=lancedb_dir)
        self.agent = AgenticMultihop(llm_client=self.llm, retriever=self.retriever)
        self.context_manager = ContextManager(sqlite_path=sqlite_path, llm=self.llm)
        self.verifier = verifier or AnswerVerifier.from_config(self.llm)

    async def _verify_document_answer(
        self,
        *,
        question: str,
        answer: str,
        hits: list[Any],
        citations: list[dict[str, Any]],
    ) -> tuple[Any, str, list[dict[str, Any]]]:
        outcome = await self.verifier.verify(question=question, answer=answer, chunks=hits, citations=citations)
        final_answer = answer.strip()
        final_citations = trim_citations(final_answer, citations, hits, question=question)
        return outcome, final_answer, final_citations

    @staticmethod
    def _citations_from_hits(hits: list[Any], limit: int) -> list[dict[str, Any]]:
        return [
            {
                "file_id": h.file_id,
                "file_path": h.file_path,
                "page_number": h.page_number,
                "chunk_id": h.chunk_id,
                "section_header": h.section_header,
                "snippet": h.text[:220],
                "chunk_text": h.text,
                "bbox_json": getattr(h, "bbox_json", "[]"),
                "score": h.rerank_score,
            }
            for h in hits[:limit]
        ]

    async def _finalize_document_answer(
        self,
        *,
        question: str,
        answer: str,
        hits: list[Any],
        citations: list[dict[str, Any]],
        best_rerank: float | None,
        rerank_threshold: float | None,
    ) -> tuple[str, list[dict[str, Any]], list[str]]:
        original_citation_count = len(citations)
        outcome, final_answer, final_citations = await self._verify_document_answer(
            question=question, answer=answer, hits=hits, citations=citations
        )
        events: list[str] = []
        if self.verifier.mode != "off":
            events.append(_sse("verification", outcome.telemetry()))
        if final_citations != citations:
            events.append(_sse("citations", {"citations": final_citations}))
        events.append(_sse("confidence", compute_answer_confidence(
            route="document",
            outcome=outcome,
            best_rerank_score=best_rerank,
            rerank_threshold=rerank_threshold,
            supporting_citations=len(final_citations),
            total_citations=original_citation_count,
            answer=final_answer,
            question=question,
        )))
        return final_answer, final_citations, events

    def _n_ctx(self) -> int:
        # Best-effort from inference manager; fallback default.
        try:
            from backend.inference.manager import get_inference_manager
            st = get_inference_manager().status()
            n = st.get("n_ctx")
            if isinstance(n, int) and n > 0:
                return n
        except Exception:
            pass
        return 8192

    def _connected_folder_paths(self) -> list[str]:
        try:
            conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
            try:
                rows = conn.execute("SELECT path FROM watched_folders WHERE enabled=1 ORDER BY path").fetchall()
                return [str(row["path"]) for row in rows]
            finally:
                conn.close()
        except Exception:
            return []

    def _refusal_answer(self) -> str:
        if not self._connected_folder_paths():
            return "No folders are connected yet. Add a folder in Settings, then ask a question about your files."
        return grounded_refusal()

    def _meta_answer(self, meta_kind: str) -> str:
        paths = self._connected_folder_paths()
        if meta_kind == "greeting":
            return "Hello. Ask a question about your connected files, and I'll answer from those files with citations."
        if meta_kind == "thanks":
            return "You're welcome. Ask another question about your connected files whenever you're ready."
        if meta_kind == "farewell":
            return "Goodbye. Your files stay local on this device."
        if meta_kind == "ack":
            return "Okay. Ask another question about your connected files whenever you're ready."
        if meta_kind == "connected_sources":
            if not paths:
                return "No folders are connected yet. Add a folder in Settings to start asking questions about your files."
            return (
                "Connected folders on this PC:\n"
                + "\n".join(f"- {path}" for path in paths)
                + "\n\nAsk a question about the files in these folders. I answer from those files only and cite the sources I use."
            )
        if meta_kind == "social":
            return "I'm here. Ask a question about your connected files and I'll answer from those files with citations."
        help_text = (
            "I answer questions using only the files in your connected folders. "
            "I search indexed content, cite the sources I use, and tell you when the files do not contain enough reliable evidence. "
            "This app runs locally on your PC."
        )
        if paths:
            help_text += "\n\nConnected folders:\n" + "\n".join(f"- {path}" for path in paths)
        else:
            help_text += "\n\nNo folders are connected yet. Add a folder in Settings to get started."
        return help_text

    async def ensure_chat_title(self, session_id: int, user_message: str) -> str | None:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            session = get_chat_session(conn, session_id)
            if not session:
                return None
            existing = str(session.get("title") or "").strip()
            messages = list_chat_messages(conn, session_id)
            lines = []
            for row in messages[-6:]:
                content = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()[:400]
                if content:
                    lines.append(f"{row.get('role')}: {content}")
            fallback_line = "user: " + re.sub(r"\s+", " ", user_message).strip()[:400]
            transcript = "\n".join(lines) or fallback_line
            title = ""
            if self.llm.enabled:
                try:
                    resp = await self.llm.chat_completion(
                        messages=[
                            {"role": "system", "content": "You create short, descriptive chat titles."},
                            {
                                "role": "user",
                                "content": (
                                    "Update the title of this conversation to a concise 2 to 6 word title. "
                                    "Keep it stable if the topic is the same, but refine it when the topic changes. "
                                    "Return only the title, without quotes or ending punctuation.\n\n"
                                    f"Current title: {existing or '(none)'}\n"
                                    f"Recent conversation:\n{transcript}\n\nTitle:"
                                ),
                            },
                        ],
                        temperature=0.2,
                        max_tokens=24,
                        enable_thinking=False,
                    )
                    candidate = (resp.content or "").strip()
                    candidate = candidate.splitlines()[0].strip() if candidate else ""
                    candidate = re.sub(r"^(title|chat title)\s*:\s*", "", candidate, flags=re.IGNORECASE)
                    candidate = candidate.strip(" \"'`“”‘’.,;:!?-")
                    if candidate:
                        title = re.sub(r"\s+", " ", candidate)[:80].strip()
                except Exception:
                    title = ""
            if not title:
                if existing and existing != "New chat":
                    return existing
                words = re.sub(r"\s+", " ", user_message.strip()).split()
                title = " ".join(words[:6])[:60].strip().rstrip(".,;:!?")
            if not title:
                title = "New chat"
            if title != existing:
                update_chat_session_title(conn, session_id, title)
            return title
        finally:
            conn.close()

    async def answer_stream(self, *, message: str, session_id: int | None = None, filters: dict[str, Any] | None = None, cancel_check: Callable[[], bool] | None = None) -> AsyncIterator[str]:
        cancelled = cancel_check or (lambda: False)
        try:
            route = await self.router.route(message, use_llm=self.llm.enabled)
            if cancelled():
                return
            preset = get_domain_preset(route.domain_hint)
            if filters:
                route.filters = {**route.filters, **filters}
            route.filters = _sanitize_route_filters(route.filters, sqlite_path=self.sqlite_path, query=message)
            if route.intent == "DIRECT_LOOKUP":
                from backend.rag.answer_policy import detect_question_shape as _question_shape

                matched_tables = [] if _question_shape(message) == "classification" else await asyncio.to_thread(
                    match_indexed_tabular_tables,
                    message,
                    duckdb_path=self.duckdb_path,
                )
                if matched_tables:
                    route.intent = "TABULAR_ANALYTICS"
                    route.thinking_enabled = True
                    matched_names = ", ".join(
                        str(card.get("sheet_name") or card.get("table_name") or "") for card in matched_tables[:2]
                    )
                    route.reason = (
                        f"{route.reason}; matched indexed table metadata: {matched_names}"
                        if route.reason
                        else f"indexed table metadata: {matched_names}"
                    )
            yield _sse("route", {"intent": route.intent, "thinking_enabled": route.thinking_enabled, "domain_hint": preset.key, "filters": {k: v for k, v in route.filters.items() if not str(k).startswith("_session_")}, "reason": route.reason, "meta_kind": route.meta_kind})

            if route.intent == "META":
                async for ev in self._stream_meta(message, preset, session_id=session_id, cancel_check=cancelled, meta_kind=route.meta_kind):
                    yield ev
                return
            if route.intent == "TABULAR_ANALYTICS":
                async for ev in self._stream_tabular(message, preset, route.filters, session_id=session_id, cancel_check=cancelled, enable_thinking=route.thinking_enabled):
                    yield ev
                return
            if route.intent == "MULTIHOP_REASONING":
                async for ev in self._stream_multihop(message, preset, route.filters, route.subqueries, session_id=session_id, cancel_check=cancelled, enable_thinking=route.thinking_enabled):
                    yield ev
                return
            async for ev in self._stream_direct_lookup(message, preset, route.filters, session_id=session_id, cancel_check=cancelled, enable_thinking=route.thinking_enabled):
                yield ev
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield _sse("status", {"message": "The local backend hit a temporary error. You can retry."})
            yield _sse("done", {"ok": False, "retryable": True, "error": str(e), "citations": [], "session_id": session_id})

    async def _stream_meta(
        self,
        message: str,
        preset,
        *,
        session_id: int | None,
        meta_kind: str = "",
        cancel_check: Callable[[], bool] = lambda: False,
    ) -> AsyncIterator[str]:
        """Answer only social/app-state turns without invoking the LLM."""
        if hasattr(self.context_manager, "ensure_session"):
            sid = self.context_manager.ensure_session(session_id, domain_profile=preset.key)
        else:
            ctx = await self.context_manager.build_prompt_messages(
                system_prompt="",
                user_message=message,
                session_id=session_id,
                domain_profile=preset.key,
                n_ctx=self._n_ctx(),
                evidence_hits=[],
            )
            sid = ctx.session_id
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": sid, "meta": True})
            return
        answer = self._meta_answer(meta_kind)
        yield _sse("token", {"text": answer})
        self.context_manager.persist_turn(session_id=sid, user_message=message, assistant_message=answer, citations=[])
        yield _sse("done", {"ok": True, "citations": [], "session_id": sid, "meta": True, "meta_kind": meta_kind})

    async def _rewrite_followup_query(self, message: str, session_id: int | None, cancel_check: Callable[[], bool]) -> str:
        """Resolve conversational follow-ups into a standalone retrieval query."""
        original = str(message or "").strip()
        if not original or session_id is None or not getattr(self.llm, "enabled", False):
            return original
        try:
            conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
            try:
                rows = list_chat_messages(conn, int(session_id), limit=8)
            finally:
                conn.close()
        except Exception:
            return original
        if not rows:
            return original
        history_lines = []
        for row in rows[-6:]:
            role = str(row.get("role") or "user")
            content = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()[:700]
            if content:
                history_lines.append(f"{role}: {content}")
        if not history_lines:
            return original
        transcript = "\n".join(history_lines)
        system = (
            "Rewrite the latest user question into one standalone search query for retrieving evidence from local documents. "
            "Resolve pronouns and references using the conversation history. Preserve names, dates, numbers, identifiers, and quoted text. "
            "If the question is already standalone, return it unchanged. Return only the query text—no quotes, bullets, or explanation."
        )
        user = f"Conversation:\n{transcript}\n\nLatest user question:\n{original}\n\nStandalone retrieval query:"
        try:
            if cancel_check():
                return original
            resp = await self.llm.chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=90,
                enable_thinking=False,
            )
        except Exception:
            return original
        candidate = str(getattr(resp, "content", "") or "").strip()
        candidate = candidate.splitlines()[0].strip() if candidate else ""
        candidate = re.sub(r"^(?:standalone\s+)?(?:retrieval\s+)?query\s*:\s*", "", candidate, flags=re.IGNORECASE)
        candidate = candidate.strip(" \"'`“”‘’")
        if not candidate or len(candidate) > 320:
            return original
        return candidate

    @staticmethod
    def _retrieval_payload(
        query: str,
        hits: list[Any],
        *,
        refused: bool,
        best_rerank_score: float | None,
        threshold: float | None,
        limit: int = 16,
    ) -> dict[str, Any]:
        file_paths: list[str] = []
        chunk_ids: list[str] = []
        for hit in hits[:limit]:
            chunk_id = str(getattr(hit, "chunk_id", "") or "")
            if chunk_id:
                chunk_ids.append(chunk_id)
            path = str(getattr(hit, "file_path", "") or "")
            if path and path not in file_paths:
                file_paths.append(path)
        return {
            "query": query,
            "chunk_ids": chunk_ids,
            "file_paths": file_paths,
            "refused": bool(refused),
            "best_rerank_score": round(float(best_rerank_score), 4) if isinstance(best_rerank_score, (int, float)) else None,
            "threshold": round(float(threshold), 4) if isinstance(threshold, (int, float)) else None,
        }

    def _tabular_schema_hits(self, query: str, limit: int = 6) -> list[Any]:
        cards = find_schema_cards(query, lancedb_dir=self.lancedb_dir, duckdb_path=self.duckdb_path, limit=limit)
        hits: list[Any] = []
        for c in cards:
            hits.append(type("SchemaHit", (), {
                "chunk_id": f"schema:{c.get('file_id')}:{c.get('sheet_name')}",
                "file_id": int(c.get("file_id") or 0),
                "file_path": str(c.get("file_path") or ""),
                "folder_tag": "",
                "file_type": Path(str(c.get("file_path") or "")).suffix.lower().lstrip("."),
                "page_number": 0,
                "section_header": str(c.get("section_header") or "Table Schema"),
                "effective_date": "",
                "entities_json": "[]",
                "text": str(c.get("text") or ""),
                "bbox_json": "[]",
                "score": 1.0,
                "vector_score": 0.0,
                "bm25_score": 0.0,
                "rerank_score": 1.0,
                "source": "schema_card",
            })())
        return hits

    async def _stream_direct_lookup(self, message: str, preset, filters: dict[str, Any], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, enable_thinking: bool = False) -> AsyncIterator[str]:
        yield _sse("status", {"message": "Searching local documents..."})
        retrieval_query = await self._rewrite_followup_query(message, session_id, cancel_check)
        result = await asyncio.to_thread(self.retriever.retrieve, retrieval_query, filters=filters, preset=preset, top_k=16, candidate_k=45)
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
            return
        hits = result.get("chunks", [])
        named_paths = _named_document_paths(retrieval_query, hits) | _named_document_paths(message, hits)
        if named_paths:
            scoped_result = await asyncio.to_thread(
                self.retriever.retrieve_document_chunks,
                retrieval_query,
                sorted(named_paths),
                filters=filters,
                preset=preset,
                top_k=16,
            )
            if scoped_result.get("chunks"):
                result = scoped_result
                hits = scoped_result["chunks"]
        hits = _scope_hits_to_named_document(message, hits)
        citations = self._citations_from_hits(hits, 16)
        best_rerank = result.get("best_rerank_score")
        if best_rerank is None and hits:
            best_rerank = max(float(getattr(h, "rerank_score", 0.0) or 0.0) for h in hits)
        rerank_threshold = result.get("threshold", getattr(preset, "refusal_threshold", 0.18))
        yield _sse("retrieval", self._retrieval_payload(
            retrieval_query,
            hits,
            refused=bool(result.get("refused") or not hits),
            best_rerank_score=best_rerank,
            threshold=rerank_threshold,
        ))
        from backend.rag.answer_policy import detect_question_shape
        from backend.rag.synthesis import select_target_document_paths

        if detect_question_shape(message) == "summarization" and hits:
            target_paths = select_target_document_paths(message, hits, named_paths)
            if target_paths:
                async for ev in self._stream_synthesis(
                    message,
                    preset,
                    filters,
                    session_id=session_id,
                    cancel_check=cancel_check,
                    enable_thinking=enable_thinking,
                    target_paths=target_paths,
                    seed_hits=hits,
                    best_rerank=best_rerank,
                    rerank_threshold=rerank_threshold,
                ):
                    yield ev
                return
        if result.get("refused") or not hits:
            answer = self._refusal_answer()
            checked_citations = trim_citations(answer, citations, hits, question=message)
            yield _sse("token", {"text": answer})
            yield _sse("citations", {"citations": checked_citations})
            yield _sse("confidence", compute_answer_confidence(
                route="document",
                outcome=None,
                best_rerank_score=best_rerank,
                rerank_threshold=rerank_threshold,
                supporting_citations=len(checked_citations),
                total_citations=len(citations),
                answer=answer,
                refused=True,
                question=message,
            ))
            # persist no bulky chunks
            ctx = await self.context_manager.build_prompt_messages(system_prompt=build_system_prompt(preset), user_message=message, session_id=session_id, domain_profile=preset.key, n_ctx=self._n_ctx(), evidence_hits=[])
            self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=checked_citations)
            yield _sse("done", {"ok": True, "refused": True, "citations": checked_citations, "session_id": ctx.session_id})
            return
        from backend.rag.evidence_gate import evaluate_evidence_gate

        gate = await evaluate_evidence_gate(
            question=message,
            chunks=hits[:12],
            llm=self.llm,
            best_rerank_score=best_rerank,
            threshold=rerank_threshold,
        )
        yield _sse("evidence_gate", gate.telemetry())
        if not gate.sufficient:
            async for ev in self._stream_evidence_gate_refusal(
                message, preset, session_id=session_id, gate=gate,
                best_rerank=best_rerank, rerank_threshold=rerank_threshold,
            ):
                yield ev
            return
        yield _sse("citations", {"citations": citations})
        sys = build_system_prompt(preset, question=message)
        used_hits = hits[:16]
        ctx = await self.context_manager.build_prompt_messages(system_prompt=sys, user_message=message, session_id=session_id, domain_profile=preset.key, n_ctx=self._n_ctx(), evidence_hits=used_hits)
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        if ctx.summary_updated:
            yield _sse("status", {"message": "Updated running case brief to keep this conversation fast."})
        if ctx.overflow_reduced:
            yield _sse("status", {"message": "Large evidence was compacted to fit the active context window."})
        if not self.llm.enabled:
            answer = "Top matching local evidence:\n" + "\n".join(f"- {c['snippet']}" for c in citations[:3])
            yield _sse("token", {"text": answer})
            yield _sse("confidence", compute_answer_confidence(
                route="document",
                outcome=None,
                best_rerank_score=best_rerank,
                rerank_threshold=rerank_threshold,
                supporting_citations=len(citations),
                total_citations=len(citations),
                answer=answer,
                question=message,
            ))
            self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
            yield _sse("done", {"ok": True, "citations": citations, "session_id": ctx.session_id})
            return
        answer_parts: list[str] = []
        was_cancelled = False
        try:
            async for ev in self.llm.stream_chat(messages=ctx.messages, temperature=preset.temperature, max_tokens=1024, enable_thinking=enable_thinking):
                if cancel_check():
                    was_cancelled = True
                    break
                if ev["type"] == "token":
                    answer_parts.append(ev["text"])
                    yield _sse("token", {"text": ev["text"]})
                elif ev["type"] == "done" and ev.get("meta", {}).get("thinking_fallback"):
                    yield _sse("status", {"message": "Thinking control fallback used for model compatibility."})
        except Exception as e:
            yield _sse("status", {"message": "The local model failed to answer. You can retry."})
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "session_id": ctx.session_id, "error": str(e)})
            return
        if was_cancelled:
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        answer = "".join(answer_parts).strip()
        retry_error: Exception | None = None
        if not answer:
            yield _sse("status", {"message": "The first pass produced no answer; retrying..."})
            try:
                async for ev in self.llm.stream_chat(messages=ctx.messages, temperature=preset.temperature, max_tokens=1024, enable_thinking=False):
                    if cancel_check():
                        was_cancelled = True
                        break
                    if ev["type"] == "token":
                        answer_parts.append(ev["text"])
                        yield _sse("token", {"text": ev["text"]})
            except Exception as e:
                retry_error = e
                yield _sse("status", {"message": f"Retry failed: {type(e).__name__}"})
            if was_cancelled:
                yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
                return
            answer = "".join(answer_parts).strip()
        if not answer and retry_error is not None:
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "session_id": ctx.session_id, "error": str(retry_error)})
            return
        if not answer:
            answer = grounded_refusal()
        answer, citations, final_events = await self._finalize_document_answer(
            question=message,
            answer=answer,
            hits=used_hits,
            citations=citations,
            best_rerank=best_rerank,
            rerank_threshold=rerank_threshold,
        )
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        for event in final_events:
            yield event
        self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
        yield _sse("done", {"ok": True, "citations": citations, "session_id": ctx.session_id})

    async def _stream_evidence_gate_refusal(
        self,
        message: str,
        preset,
        *,
        session_id: int | None,
        gate,
        best_rerank: float | None,
        rerank_threshold: float | None,
    ) -> AsyncIterator[str]:
        answer = self._refusal_answer()
        yield _sse("token", {"text": answer})
        yield _sse("citations", {"citations": []})
        yield _sse("confidence", compute_answer_confidence(
            route="document",
            outcome=None,
            best_rerank_score=best_rerank,
            rerank_threshold=rerank_threshold,
            supporting_citations=0,
            total_citations=0,
            answer=answer,
            refused=True,
            question=message,
        ))
        ctx = await self.context_manager.build_prompt_messages(
            system_prompt=build_system_prompt(preset),
            user_message=message,
            session_id=session_id,
            domain_profile=preset.key,
            n_ctx=self._n_ctx(),
            evidence_hits=[],
        )
        self.context_manager.persist_turn(
            session_id=ctx.session_id,
            user_message=message,
            assistant_message=answer,
            citations=[],
        )
        yield _sse("done", {
            "ok": True,
            "refused": True,
            "citations": [],
            "session_id": ctx.session_id,
            "evidence_gate": gate.telemetry(),
        })

    @staticmethod
    def _extractive_section_digest(chunks: list[Any], *, max_chars: int = 900) -> str:
        lines: list[str] = []
        used = 0
        for chunk in chunks:
            text = re.sub(r"\s+", " ", str(getattr(chunk, "text", "") or "")).strip()
            if not text:
                continue
            sentence = re.split(r"(?<=[.!?])\s+", text)[0].strip()
            if not sentence:
                continue
            cite = (
                f" [[cite:{getattr(chunk, 'file_id', 0)}:{getattr(chunk, 'page_number', 0)}:"
                f"{getattr(chunk, 'chunk_id', '')}]]"
            )
            line = f"- {sentence[:600]}{cite}"
            if lines and used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        return "\n".join(lines)

    def _extractive_summary_answer(self, hits: list[Any], message: str) -> str:
        sections: dict[str, list[Any]] = {}
        for hit in hits:
            key = str(getattr(hit, "section_header", "") or getattr(hit, "file_path", "") or "Document")
            sections.setdefault(key, []).append(hit)
        parts = ["Document summary:"]
        for idx, (header, chunks) in enumerate(list(sections.items())[:10]):
            digest = self._extractive_section_digest(chunks, max_chars=500)
            if not digest:
                continue
            label = header or f"Section {idx + 1}"
            parts.append(f"**{label}**\n{digest}")
        if len(parts) == 1:
            parts.append("No extractable summary content was found in the selected documents.")
        return "\n\n".join(parts)

    async def _stream_synthesis(
        self,
        message: str,
        preset,
        filters: dict[str, Any],
        *,
        session_id: int | None,
        cancel_check: Callable[[], bool] = lambda: False,
        enable_thinking: bool = False,
        target_paths: list[str],
        seed_hits: list[Any],
        best_rerank: float | None,
        rerank_threshold: float | None,
    ) -> AsyncIterator[str]:
        from backend.ingestion.hierarchy import build_document_sections
        from backend.rag.context_manager import estimate_tokens
        from backend.rag.synthesis import (
            format_source_chunks,
            is_whole_document_request,
            question_content_tokens,
            section_map_prompt,
            summary_model_key,
        )
        from backend.storage.sqlite_store import (
            get_cached_section_summary,
            get_connection,
            list_document_sections,
            store_section_summary,
        )

        yield _sse("status", {"message": "Reading the selected document sections for synthesis..."})
        full_chunks = await asyncio.to_thread(
            self.retriever.fetch_full_document_chunks,
            target_paths,
            filters=filters,
            limit_per_path=200,
        )
        if not full_chunks:
            allowed = set(target_paths)
            full_chunks = [h for h in seed_hits if str(getattr(h, "file_path", "")) in allowed] or list(seed_hits)
        if not full_chunks:
            answer = self._refusal_answer()
            yield _sse("token", {"text": answer})
            yield _sse("citations", {"citations": []})
            yield _sse("confidence", compute_answer_confidence(
                route="document", outcome=None, best_rerank_score=best_rerank,
                rerank_threshold=rerank_threshold, supporting_citations=0, total_citations=0,
                answer=answer, refused=True, question=message,
            ))
            ctx = await self.context_manager.build_prompt_messages(
                system_prompt=build_system_prompt(preset), user_message=message,
                session_id=session_id, domain_profile=preset.key, n_ctx=self._n_ctx(), evidence_hits=[],
            )
            self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=[])
            yield _sse("done", {"ok": True, "refused": True, "citations": [], "session_id": ctx.session_id})
            return

        n_ctx = self._n_ctx()
        evidence_budget = max(1024, int(n_ctx * 0.62))
        single_pass_limit = max(512, evidence_budget - 700)
        total_tokens = sum(estimate_tokens(str(getattr(c, "text", "") or "")) + 24 for c in full_chunks)
        mode = "single_pass" if total_tokens <= single_pass_limit else "map_reduce"
        raw_used: list[Any] = list(full_chunks)
        prompt_hits: list[Any] = list(full_chunks)
        map_calls = 0
        cached_summaries = 0
        mapped_sections = 0

        if mode == "map_reduce":
            chunks_by_id = {str(getattr(c, "chunk_id", "")): c for c in full_chunks}
            chunks_by_file: dict[int, list[Any]] = {}
            for chunk in full_chunks:
                chunks_by_file.setdefault(int(getattr(chunk, "file_id", 0) or 0), []).append(chunk)
            conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
            try:
                model_key = summary_model_key(self.sqlite_path)
                hashes: dict[int, str] = {}
                try:
                    for row in conn.execute("SELECT file_id, sha256 FROM file_inventory").fetchall():
                        hashes[int(row["file_id"])] = str(row["sha256"] or "")
                except Exception:
                    hashes = {}
                whole_doc = is_whole_document_request(message)
                q_tokens = question_content_tokens(message)
                seed_ids = {str(getattr(h, "chunk_id", "")) for h in seed_hits[:8]}
                candidates: list[dict[str, Any]] = []
                def _ordinal(chunk: Any) -> int:
                    parts = str(getattr(chunk, "chunk_id", "") or "").split(":")
                    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

                for file_id, file_chunks in chunks_by_file.items():
                    file_chunks.sort(key=_ordinal)
                    content_hash = hashes.get(file_id, "")
                    stored = list_document_sections(conn, file_id)
                    sections: list[dict[str, Any]] = []
                    for row in stored:
                        cids = [str(x) for x in (row.get("chunk_ids") or []) if str(x) in chunks_by_id]
                        if not cids:
                            continue
                        sections.append({
                            "file_id": file_id,
                            "content_hash": str(row.get("content_hash") or content_hash),
                            "section_index": int(row.get("section_index") or 0),
                            "section_header": str(row.get("section_header") or ""),
                            "chunk_ids": cids,
                        })
                    if not sections:
                        built = build_document_sections(file_chunks)
                        for row in built:
                            sections.append({
                                "file_id": file_id,
                                "content_hash": content_hash,
                                "section_index": int(row.get("section_index") or 0),
                                "section_header": str(row.get("section_header") or ""),
                                "chunk_ids": [str(x) for x in (row.get("chunk_ids") or []) if str(x) in chunks_by_id],
                            })
                    for sec in sections:
                        sec_chunks = [chunks_by_id[cid] for cid in sec["chunk_ids"] if cid in chunks_by_id]
                        if not sec_chunks:
                            continue
                        hay = " ".join(
                            [sec["section_header"]]
                            + [str(getattr(c, "text", "") or "")[:1200] for c in sec_chunks[:3]]
                        ).lower()
                        score = len(q_tokens & set(re.findall(r"[a-z0-9]+", hay)))
                        if any(str(getattr(c, "chunk_id", "")) in seed_ids for c in sec_chunks):
                            score += 4
                        candidates.append({**sec, "chunks": sec_chunks, "score": score, "order": len(candidates)})
                if not whole_doc and len(candidates) > 1:
                    positive = [s for s in candidates if s["score"] > 0]
                    if positive:
                        candidates = sorted(positive, key=lambda s: (-s["score"], s["order"]))[:12]
                    else:
                        candidates = candidates[:12]
                else:
                    candidates = candidates[:18]
                candidates.sort(key=lambda s: s["order"])
                selected_chunks = {str(getattr(c, "chunk_id", "")): c for sec in candidates for c in sec["chunks"]}
                raw_used = list(selected_chunks.values())
                if not raw_used:
                    raw_used = list(full_chunks)
                summaries: list[Any] = []
                if candidates:
                    yield _sse("status", {"message": f"Summarizing {len(candidates)} document sections..."})
                for sec in candidates:
                    if cancel_check():
                        yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                        return
                    sec_header = sec["section_header"]
                    sec_chunks = sec["chunks"]
                    digest = get_cached_section_summary(
                        conn,
                        file_id=int(sec["file_id"]),
                        content_hash=str(sec["content_hash"] or ""),
                        model_key=model_key,
                        section_index=int(sec["section_index"]),
                    )
                    if digest:
                        cached_summaries += 1
                    else:
                        if self.llm.enabled:
                            map_sys, map_user = section_map_prompt(message, sec_header, sec_chunks)
                            try:
                                resp = await self.llm.chat_completion(
                                    messages=[{"role": "system", "content": map_sys}, {"role": "user", "content": map_user}],
                                    temperature=preset.temperature,
                                    max_tokens=300,
                                    enable_thinking=False,
                                )
                                digest = str(getattr(resp, "content", "") or "").strip()
                            except Exception:
                                digest = ""
                            if digest:
                                map_calls += 1
                                try:
                                    store_section_summary(
                                        conn,
                                        file_id=int(sec["file_id"]),
                                        content_hash=str(sec["content_hash"] or ""),
                                        model_key=model_key,
                                        section_index=int(sec["section_index"]),
                                        section_header=sec_header,
                                        chunk_ids=sec["chunk_ids"],
                                        summary_text=digest,
                                    )
                                except Exception:
                                    pass
                        if not digest:
                            digest = self._extractive_section_digest(sec_chunks)
                    if not digest:
                        continue
                    first = sec_chunks[0]
                    summary_text = (
                        f"[Section summary: {sec_header or 'Section ' + str(sec['section_index'])}]\n"
                        f"{digest}\nSource chunks: {', '.join(sec['chunk_ids'])}"
                    )
                    summaries.append(SimpleNamespace(
                        chunk_id=str(getattr(first, "chunk_id", "")),
                        file_id=int(getattr(first, "file_id", 0) or 0),
                        file_path=str(getattr(first, "file_path", "") or ""),
                        folder_tag=str(getattr(first, "folder_tag", "") or ""),
                        file_type=str(getattr(first, "file_type", "") or ""),
                        page_number=int(getattr(first, "page_number", 0) or 0),
                        section_header=sec_header,
                        effective_date=str(getattr(first, "effective_date", "") or ""),
                        entities_json="[]",
                        text=summary_text,
                        bbox_json="[]",
                        score=float(getattr(first, "score", 0.0) or 0.0),
                        rerank_score=float(getattr(first, "rerank_score", 0.0) or 0.0),
                        vector_score=0.0,
                        bm25_score=0.0,
                        source="section_summary",
                    ))
                mapped_sections = len(summaries)
                if summaries:
                    seed_prompt_hits = [h for h in seed_hits[:4] if str(getattr(h, "chunk_id", "")) not in {s.chunk_id for s in summaries}]
                    prompt_hits = summaries + seed_prompt_hits
                else:
                    prompt_hits = raw_used
            finally:
                conn.close()

        yield _sse("synthesis", {
            "mode": mode,
            "documents": target_paths,
            "chunk_count": len(raw_used),
            "mapped_sections": mapped_sections,
            "map_calls": map_calls,
            "cached_summaries": cached_summaries,
        })
        citations = self._citations_from_hits(raw_used, 120)
        yield _sse("citations", {"citations": citations})
        sys = build_system_prompt(preset, question=message)
        if mode == "single_pass":
            sys += (
                "\nThis is a whole-document synthesis over all supplied source chunks in source order. "
                "Cover every major section and speaker viewpoint; do not omit sections. Cite every factual claim with exact "
                "[[cite:FILE_ID:PAGE:CHUNK_ID]] tags copied from evidence headers."
            )
        else:
            sys += (
                "\nThis is a map-reduce synthesis over section digests plus supporting source chunks. "
                "Cover every selected section, preserve speaker/source attribution, and cite every factual claim with exact "
                "[[cite:FILE_ID:PAGE:CHUNK_ID]] tags from the supplied sources/digests."
            )
        ctx = await self.context_manager.build_synthesis_messages(
            system_prompt=sys,
            user_message=message,
            session_id=session_id,
            domain_profile=preset.key,
            n_ctx=n_ctx,
            evidence_hits=prompt_hits,
            evidence_token_budget=evidence_budget,
        )
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        if ctx.overflow_reduced:
            yield _sse("status", {"message": "Large synthesis evidence was compacted to fit the active context window."})
        if not self.llm.enabled:
            answer = self._extractive_summary_answer(raw_used, message)
            yield _sse("token", {"text": answer})
            yield _sse("confidence", compute_answer_confidence(
                route="document", outcome=None, best_rerank_score=best_rerank,
                rerank_threshold=rerank_threshold, supporting_citations=len(citations),
                total_citations=len(citations), answer=answer, question=message,
            ))
            self.context_manager.persist_turn(
                session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations,
            )
            yield _sse("done", {"ok": True, "citations": citations, "session_id": ctx.session_id})
            return
        answer_parts: list[str] = []
        was_cancelled = False
        try:
            async for ev in self.llm.stream_chat(
                messages=ctx.messages,
                temperature=preset.temperature,
                max_tokens=2600,
                enable_thinking=enable_thinking,
            ):
                if cancel_check():
                    was_cancelled = True
                    break
                if ev["type"] == "token":
                    answer_parts.append(ev["text"])
                    yield _sse("token", {"text": ev["text"]})
                elif ev["type"] == "thinking":
                    yield _sse("thinking", {"text": ev["text"]})
                elif ev["type"] == "done" and ev.get("meta", {}).get("thinking_fallback"):
                    yield _sse("status", {"message": "Thinking control fallback used for model compatibility."})
        except Exception as e:
            yield _sse("status", {"message": "The local model failed to finish the synthesis. You can retry."})
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "session_id": ctx.session_id, "error": str(e)})
            return
        if was_cancelled:
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        answer = "".join(answer_parts).strip()
        retry_error: Exception | None = None
        if not answer:
            yield _sse("status", {"message": "The first synthesis pass produced no answer; retrying..."})
            try:
                async for ev in self.llm.stream_chat(
                    messages=ctx.messages,
                    temperature=preset.temperature,
                    max_tokens=1800,
                    enable_thinking=False,
                ):
                    if cancel_check():
                        was_cancelled = True
                        break
                    if ev["type"] == "token":
                        answer_parts.append(ev["text"])
                        yield _sse("token", {"text": ev["text"]})
            except Exception as e:
                retry_error = e
                yield _sse("status", {"message": f"Retry failed: {type(e).__name__}"})
            if was_cancelled:
                yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
                return
            answer = "".join(answer_parts).strip()
        if not answer and retry_error is not None:
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "session_id": ctx.session_id, "error": str(retry_error)})
            return
        if not answer:
            answer = grounded_refusal()
        answer, citations, final_events = await self._finalize_document_answer(
            question=message,
            answer=answer,
            hits=raw_used[:80],
            citations=citations,
            best_rerank=best_rerank,
            rerank_threshold=rerank_threshold,
        )
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        for event in final_events:
            yield event
        self.context_manager.persist_turn(
            session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations,
        )
        yield _sse("done", {"ok": True, "citations": citations, "session_id": ctx.session_id})

    async def _stream_multihop(self, message: str, preset, filters: dict[str, Any], subqueries: list[str], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, enable_thinking: bool = True) -> AsyncIterator[str]:
        yield _sse("status", {"message": "Decomposing query and running multihop retrieval..."})
        if subqueries:
            yield _sse("status", {"message": f"Searching {min(len(subqueries),4)} sub-questions in parallel..."})
        retrieval_query = await self._rewrite_followup_query(message, session_id, cancel_check)
        result = await self.agent.run(query=retrieval_query, filters=filters, preset=preset, seed_subqueries=subqueries)
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
            return
        hits = result.get("chunks", [])
        citations = self._citations_from_hits(hits, 12)
        best_rerank = max((float(getattr(h, "rerank_score", 0.0) or 0.0) for h in hits), default=0.0)
        rerank_threshold = getattr(preset, "refusal_threshold", 0.18)
        refused = (not hits) or best_rerank < rerank_threshold
        yield _sse("retrieval", self._retrieval_payload(
            retrieval_query,
            hits,
            refused=refused,
            best_rerank_score=best_rerank,
            threshold=rerank_threshold,
            limit=12,
        ))
        if refused:
            answer = self._refusal_answer()
            checked_citations = trim_citations(answer, citations, hits, question=message)
            yield _sse("token", {"text": answer})
            yield _sse("citations", {"citations": checked_citations})
            yield _sse("confidence", compute_answer_confidence(
                route="document",
                outcome=None,
                best_rerank_score=best_rerank,
                rerank_threshold=rerank_threshold,
                supporting_citations=len(checked_citations),
                total_citations=len(citations),
                answer=answer,
                refused=True,
                question=message,
            ))
            ctx = await self.context_manager.build_prompt_messages(system_prompt=build_system_prompt(preset), user_message=message, session_id=session_id, domain_profile=preset.key, n_ctx=self._n_ctx(), evidence_hits=[])
            self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=checked_citations)
            yield _sse("done", {"ok": True, "refused": True, "citations": checked_citations, "subqueries": result.get("subqueries",[]), "session_id": ctx.session_id})
            return
        from backend.rag.evidence_gate import evaluate_evidence_gate

        gate = await evaluate_evidence_gate(
            question=message,
            chunks=hits[:12],
            llm=self.llm,
            best_rerank_score=best_rerank,
            threshold=rerank_threshold,
        )
        yield _sse("evidence_gate", gate.telemetry())
        if not gate.sufficient:
            async for ev in self._stream_evidence_gate_refusal(
                message, preset, session_id=session_id, gate=gate,
                best_rerank=best_rerank, rerank_threshold=rerank_threshold,
            ):
                yield ev
            return
        yield _sse("status", {"message": f"Retrieved {len(citations)} evidence chunks; synthesizing with thinking enabled..."})
        yield _sse("citations", {"citations": citations})
        sys = build_system_prompt(preset, question=message) + "\nFor multihop questions: resolve intermediate entities step by step across the evidence, reason across documents, flag contradictions, and cite every claim."
        used_hits = hits[:12]
        ctx = await self.context_manager.build_prompt_messages(system_prompt=sys, user_message=message, session_id=session_id, domain_profile=preset.key, n_ctx=self._n_ctx(), evidence_hits=used_hits)
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
            return
        if ctx.summary_updated:
            yield _sse("status", {"message": "Updated running case brief to keep this conversation fast."})
        if ctx.overflow_reduced:
            yield _sse("status", {"message": "Large evidence was compacted to fit the active context window."})
        if not self.llm.enabled:
            answer = "I found relevant sources but the local model server is not configured for synthesis."
            yield _sse("token", {"text": answer})
            yield _sse("confidence", compute_answer_confidence(
                route="document",
                outcome=None,
                best_rerank_score=best_rerank,
                rerank_threshold=rerank_threshold,
                supporting_citations=len(citations),
                total_citations=len(citations),
                answer=answer,
                question=message,
            ))
            self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
            yield _sse("done", {"ok": True, "citations": citations, "subqueries": result.get("subqueries", []), "session_id": ctx.session_id})
            return
        answer_parts: list[str] = []
        was_cancelled = False
        try:
            async for ev in self.llm.stream_chat(messages=ctx.messages, temperature=preset.temperature, max_tokens=3600, enable_thinking=enable_thinking):
                if cancel_check():
                    was_cancelled = True
                    break
                if ev["type"] == "thinking":
                    yield _sse("thinking", {"text": ev["text"]})
                elif ev["type"] == "token":
                    answer_parts.append(ev["text"])
                    yield _sse("token", {"text": ev["text"]})
                elif ev["type"] == "done":
                    yield _sse("status", {"message": "Synthesis complete."})
        except Exception as e:
            yield _sse("status", {"message": "The local model failed to finish the answer. You can retry."})
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "subqueries": result.get("subqueries", []), "session_id": ctx.session_id, "error": str(e)})
            return
        if was_cancelled:
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "subqueries": result.get("subqueries", []), "session_id": ctx.session_id})
            return
        answer = "".join(answer_parts).strip()
        retry_error: Exception | None = None
        if not answer:
            yield _sse("status", {"message": "The first synthesis pass produced no answer; retrying without thinking..."})
            try:
                async for ev in self.llm.stream_chat(messages=ctx.messages, temperature=preset.temperature, max_tokens=1400, enable_thinking=False):
                    if cancel_check():
                        was_cancelled = True
                        break
                    if ev["type"] == "token":
                        answer_parts.append(ev["text"])
                        yield _sse("token", {"text": ev["text"]})
                    elif ev["type"] == "thinking":
                        yield _sse("thinking", {"text": ev["text"]})
            except Exception as e:
                retry_error = e
                yield _sse("status", {"message": f"Retry failed: {type(e).__name__}"})
            if was_cancelled:
                yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "subqueries": result.get("subqueries", []), "session_id": ctx.session_id})
                return
            answer = "".join(answer_parts).strip()
        if not answer and retry_error is not None:
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "subqueries": result.get("subqueries", []), "session_id": ctx.session_id, "error": str(retry_error)})
            return
        if not answer:
            answer = grounded_refusal()
        answer, citations, final_events = await self._finalize_document_answer(
            question=message,
            answer=answer,
            hits=used_hits,
            citations=citations,
            best_rerank=best_rerank,
            rerank_threshold=rerank_threshold,
        )
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": citations, "subqueries": result.get("subqueries", []), "session_id": ctx.session_id})
            return
        for event in final_events:
            yield event
        self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
        yield _sse("done", {"ok": True, "citations": citations, "subqueries": result.get("subqueries", []), "session_id": ctx.session_id})

    @staticmethod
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

    @staticmethod
    def _phrase_present(haystack: str, phrase: str) -> bool:
        needle = str(phrase or "").strip().lower()
        if not needle or not haystack:
            return False
        return bool(re.search(
            rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])",
            haystack,
        ))

    async def _dataset_evidence_scores(
        self,
        message: str,
        preset,
        filters: dict[str, Any],
        candidate_roots: dict[str, str],
    ) -> dict[str, float]:
        token_weights: dict[str, float] = {
            str(token): float(weight) for token, weight in self._disambiguation_tokens(message)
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
                self.retriever.retrieve,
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
                if self._phrase_present(haystack, token)
            )
            if matched <= 0:
                continue
            rank_signal = 0.5 + max(0.0, min(1.0, float(getattr(hit, "rerank_score", 0.0) or 0.0)))
            scores[ds] = min(8.0, scores.get(ds, 0.0) + min(2.0, matched) * rank_signal)
        return scores

    @staticmethod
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
        self,
        message: str,
        preset,
        filters: dict[str, Any],
    ) -> dict[str, Any]:
        found = await asyncio.to_thread(
            find_schema_cards,
            message,
            lancedb_dir=self.lancedb_dir,
            duckdb_path=self.duckdb_path,
            limit=24,
        )
        all_cards = await asyncio.to_thread(
            list_indexed_table_cards,
            duckdb_path=self.duckdb_path,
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
        if not scoped:
            return {"cards": [], "dataset_root": None, "reason": "no_tables"}

        groups: dict[str, list[dict[str, Any]]] = {}
        for card in scoped:
            groups.setdefault(str(card.get("dataset_id") or ""), []).append(card)

        forced_dataset = str((filters or {}).get("dataset_id") or "")
        if forced_dataset:
            if forced_dataset in groups:
                selected = select_tabular_schema_cards(
                    message,
                    schema_cards=found_cards,
                    duckdb_path=self.duckdb_path,
                    limit=24,
                    filters=filters,
                    dataset_id=forced_dataset,
                    use_provided_cards=bool(found_cards and not catalog_matches_found),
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
            if _references_table_identity(message, card):
                dist_score += 15
            sample_hits = query_distinct & _table_sample_tokens(card)
            dist_score += min(4, len(sample_hits)) * 2
            broad_score = _tabular_card_score(message, card)
            rank_score = dist_score * 3.0 + broad_score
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
        if not candidate_ids and has_cue and _has_tabular_cue(message):
            candidate_ids = list(groups.keys())

        if not candidate_ids:
            return {"cards": [], "dataset_root": None, "reason": "no_match"}

        mention_scores = self._collection_mention_scores(message, {ds: groups[ds] for ds in candidate_ids})
        candidate_roots = {
            ds: str(groups[ds][0].get("dataset_root") or "")
            for ds in candidate_ids
            if groups[ds]
        }
        evidence_scores = await self._dataset_evidence_scores(
            message, preset, filters, candidate_roots
        ) if len(candidate_ids) > 1 else {}

        def rank_value(ds: str) -> float:
            return (
                float(schema_scores.get(ds, 0.0))
                + float(mention_scores.get(ds, 0.0)) * 5.0
                + min(8.0, float(evidence_scores.get(ds, 0.0))) * 1.0
            )

        ranked = sorted(candidate_ids, key=lambda ds: (-rank_value(ds), ds))
        chosen: str | None = None
        if len(ranked) == 1:
            chosen = ranked[0]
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
                    and top_evidence >= 3.0
                    and (second_val == 0.0 or top_evidence >= second_val * 1.5)
                ):
                    chosen = evidence_leaders[0]
            if chosen is None:
                first_score = rank_value(ranked[0])
                second_score = rank_value(ranked[1])
                if (
                    first_score >= 6.0
                    and (second_score <= 0.0 or first_score >= second_score * 1.6)
                ):
                    chosen = ranked[0]
        auto_picked = False
        if chosen is None:
            chosen = ranked[0]
            auto_picked = True

        selected = select_tabular_schema_cards(
            message,
            schema_cards=found_cards,
            duckdb_path=self.duckdb_path,
            limit=24,
            filters=filters,
            dataset_id=chosen,
            use_provided_cards=bool(found_cards and not catalog_matches_found),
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
        self,
        message: str,
        preset,
        filters: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Resolve one coherent dataset and return its candidate tables."""
        result = await self._resolve_tabular_scope(message, preset, filters)
        return result["cards"], result["dataset_root"]

    async def _stream_tabular_unavailable(
        self,
        message: str,
        preset,
        *,
        session_id: int | None,
        reason: str = "sql_unavailable",
    ) -> AsyncIterator[str]:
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
        yield _sse("token", {"text": answer})
        yield _sse("citations", {"citations": []})
        yield _sse("confidence", compute_answer_confidence(
            route="sql",
            outcome=None,
            supporting_citations=0,
            total_citations=0,
            answer=answer,
            sql_rows=None,
            refused=True,
            question=message,
        ))
        ctx = await self.context_manager.build_prompt_messages(
            system_prompt=build_system_prompt(preset),
            user_message=message,
            session_id=session_id,
            domain_profile=preset.key,
            n_ctx=self._n_ctx(),
            evidence_hits=[],
        )
        self.context_manager.persist_turn(
            session_id=ctx.session_id,
            user_message=message,
            assistant_message=answer,
            citations=[],
        )
        yield _sse("done", {
            "ok": True,
            "refused": True,
            "fallback_blocked": True,
            "reason": reason,
            "citations": [],
            "session_id": ctx.session_id,
        })

    async def _stream_tabular(self, message: str, preset, filters: dict[str, Any], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, enable_thinking: bool = True) -> AsyncIterator[str]:
        yield _sse("status", {"message": "Selecting relevant tables and generating read-only SQL..."})
        scope = await self._resolve_tabular_scope(message, preset, filters)
        schema_cards = scope.get("cards") or []
        dataset_root = scope.get("dataset_root")
        fallback_filters = dict(filters or {})
        if dataset_root:
            fallback_filters["dataset_root"] = dataset_root
        if not schema_cards:
            yield _sse("status", {"message": "No tabular schemas matched; searching local documents instead..."})
            async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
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
                duckdb_path=self.duckdb_path,
                schema_cards=schema_cards,
                query=message,
                entity_names=entity_names,
            )
        except Exception:
            entity_hints = ""
        yield _sse("scope", {
            "dataset_id": selected_dataset_id,
            "dataset_root": selected_dataset_root,
            "dataset_label": selected_dataset_label,
            "selection_reason": str(scope.get("reason") or ""),
            "tables": [str(c.get("table_name") or "") for c in schema_cards],
            "entity_hints": entity_hints,
        })
        allowed_tables = {str(c["table_name"]) for c in schema_cards if c.get("table_name")}
        schema_text = "\n\n".join(c["text"] for c in schema_cards)
        rel_text = relationships_prompt(schema_cards)
        sys = SQL_SYSTEM_PROMPT
        user = (
            f"Question:\n{message}\n\nSelected dataset: {selected_dataset_root or 'unknown'}\n\n"
            f"Available table schemas:\n{schema_text}"
            + (f"\n\nLikely joins (only use joins implied by the question):\n{rel_text}" if rel_text else "")
            + (f"\n\nResolved entity matches (authoritative; use these exact stored values):\n{entity_hints}" if entity_hints else "")
            + "\n\nSQL:"
        )
        sql_text = ""
        if self.llm.enabled:
            resp = await self.llm.chat_completion(messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}], temperature=0.0, max_tokens=1200, enable_thinking=False)
            if cancel_check():
                yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            raw_sql = (resp.content or "").strip()
            if _is_no_match_response(raw_sql):
                if _is_analytical_question(message):
                    async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason="no_match"):
                        yield ev
                    return
                yield _sse("status", {"message": "No relevant table matched; searching local documents instead..."})
                async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                    yield ev
                return
            sql_text = _extract_sql_from_text(resp.content)
        else:
            t = schema_cards[0]["table_name"]
            sql_text = f"SELECT COUNT(*) AS row_count FROM {t}"
        validation = validate_read_only_sql(sql_text, allowed_tables=allowed_tables)
        semantic_issue = sql_semantic_issue(validation.normalized_sql, message) if validation.ok else ""
        if (not validation.ok or semantic_issue) and self.llm.enabled:
            repair_reason = validation.reason if not validation.ok else semantic_issue
            yield _sse("sql_attempt", {
                "attempt": 0,
                "stage": "preflight",
                "sql": sql_text,
                "problem": repair_reason,
                "columns": [],
                "rows": [],
                "error": "",
            })
            repair_user = (
                user
                + f"\n\nPrevious SQL:\n{sql_text}\n\nIssue with previous SQL: {repair_reason}\n"
                "Return corrected SQL only, or NO_MATCH if no table fits."
            )
            resp2 = await self.llm.chat_completion(messages=[{"role": "system", "content": sys}, {"role": "user", "content": repair_user}], temperature=0.0, max_tokens=1200, enable_thinking=False)
            if cancel_check():
                yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            if _is_no_match_response(str(resp2.content or "")):
                if _is_analytical_question(message):
                    async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason="no_match"):
                        yield ev
                    return
                yield _sse("status", {"message": "No relevant table matched; searching local documents instead..."})
                async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                    yield ev
                return
            repaired_sql_text = _extract_sql_from_text(resp2.content)
            validation = validate_read_only_sql(repaired_sql_text, allowed_tables=allowed_tables)
            semantic_issue = sql_semantic_issue(validation.normalized_sql, message) if validation.ok else ""
            if not validation.ok or semantic_issue:
                yield _sse("sql_attempt", {
                    "attempt": 0,
                    "stage": "preflight_repair",
                    "sql": repaired_sql_text,
                    "problem": validation.reason if not validation.ok else semantic_issue,
                    "columns": [],
                    "rows": [],
                    "error": "",
                })
        if not validation.ok or semantic_issue:
            if _is_analytical_question(message):
                async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason="invalid_sql"):
                    yield ev
                return
            yield _sse("status", {"message": "Could not generate a safe tabular query; searching documents instead..."})
            async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                yield ev
            return
        sql = validation.normalized_sql
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
            return
        tool = DuckDBSQLTool(self.duckdb_path)
        result: dict[str, Any] | None = None
        exec_error = ""
        try:
            result = await asyncio.to_thread(tool.execute_read_only, sql, allowed_tables=allowed_tables)
        except Exception as exc:
            exec_error = str(exc)
        problem = "" if result is None else classify_result_problem(result, message)
        if result is None:
            problem = "execution_error"
        yield _sse("sql_attempt", {
            "attempt": 1,
            "sql": sql,
            "problem": problem,
            "columns": list((result or {}).get("columns") or []),
            "rows": list((result or {}).get("rows") or [])[:5],
            "error": exec_error,
        })
        if problem and self.llm.enabled and not cancel_check():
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
                yield _sse("sql_diagnostics", {"attempt": 1, "diagnostics": diagnostics})
            if problem == "execution_error":
                problem_detail = f"execution error: {exec_error}"
            elif problem == "empty_result":
                problem_detail = "the query returned 0 rows"
            elif problem == "all_null_result":
                problem_detail = "the query returned rows but every result value was NULL"
            elif problem == "zero_result":
                problem_detail = "every requested aggregate/result value was zero or NULL; check that filters and joins actually matched rows"
            elif problem == "missing_values":
                problem_detail = "a multi-part question returned NULL for one or more requested values"
            else:
                problem_detail = problem
            fix_user = (
                user
                + f"\n\nPrevious SQL:\n{sql}\n\nProblem: {problem_detail}\n"
                + (f"\nDiagnostics:\n{diagnostics}\n" if diagnostics else "")
                + "\nReturn corrected SQL only, or NO_MATCH if no table fits. "
                "Verify exact table and column names, null handling, join keys, and value formats against the profiles and diagnostics; "
                "when a unique identifier identifies the row, filter by it instead of extra descriptive conditions, and when a compound value is split across columns, match each component column separately. "
                "Return all requested facts in one row when possible."
            )
            resp3 = await self.llm.chat_completion(messages=[{"role": "system", "content": sys}, {"role": "user", "content": fix_user}], temperature=0.0, max_tokens=1200, enable_thinking=False)
            if cancel_check():
                yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
                return
            raw_fixed = (resp3.content or "").strip()
            if _is_no_match_response(raw_fixed):
                if _is_analytical_question(message):
                    async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason="no_match"):
                        yield ev
                    return
                yield _sse("status", {"message": "No relevant table matched; searching local documents instead..."})
                async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                    yield ev
                return
            fixed_validation = validate_read_only_sql(_extract_sql_from_text(raw_fixed), allowed_tables=allowed_tables)
            if fixed_validation.ok:
                try:
                    fixed_result = await asyncio.to_thread(tool.execute_read_only, fixed_validation.normalized_sql, allowed_tables=allowed_tables)
                    fixed_problem = classify_result_problem(fixed_result, message)
                    yield _sse("sql_attempt", {
                        "attempt": 2,
                        "sql": fixed_validation.normalized_sql,
                        "problem": fixed_problem,
                        "columns": list(fixed_result.get("columns") or []),
                        "rows": list(fixed_result.get("rows") or [])[:5],
                        "error": "",
                    })
                    if fixed_problem in ("", "zero_result") or result is None:
                        result = fixed_result
                        sql = fixed_validation.normalized_sql
                except Exception as exc:
                    yield _sse("sql_attempt", {
                        "attempt": 2,
                        "sql": fixed_validation.normalized_sql,
                        "problem": "execution_error",
                        "columns": [],
                        "rows": [],
                        "error": str(exc),
                    })
        if result is None:
            if _is_analytical_question(message):
                async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason="execution_failed"):
                    yield ev
                return
            yield _sse("status", {"message": "The tabular query failed; searching local documents instead..."})
            async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                yield ev
            return
        post_problem = classify_result_problem(result, message)
        if post_problem and post_problem != "zero_result" and _is_analytical_question(message):
            reason = "execution_failed" if post_problem == "execution_error" else post_problem
            async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason=reason):
                yield ev
            return
        result_sql = str(result.get("sql") or sql)
        columns = list(result.get("columns") or [])
        rows = list(result.get("rows") or [])
        if not rows:
            try:
                strong_matches = await asyncio.to_thread(
                    match_indexed_tabular_tables,
                    message,
                    duckdb_path=self.duckdb_path,
                )
            except Exception:
                strong_matches = []
            if not strong_matches:
                yield _sse("status", {"message": "No rows matched the selected table; searching local documents instead..."})
                async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                    yield ev
                return
        if rows and len(rows) == 1 and columns and all(str(rows[0].get(c) or "").strip().upper() == "NO_MATCH" for c in columns):
            if _is_analytical_question(message):
                async for ev in self._stream_tabular_unavailable(message, preset, session_id=session_id, reason="no_match"):
                    yield ev
                return
            yield _sse("status", {"message": "No matching table row found; searching local documents instead..."})
            async for ev in self._stream_direct_lookup(message, preset, fallback_filters, session_id=session_id, cancel_check=cancel_check, enable_thinking=enable_thinking):
                yield ev
            return
        row_count = int(result.get("row_count") or len(rows))
        yield _sse("sql", {"sql": result_sql})
        payload = {"sql": result_sql, "columns": columns, "rows": rows, "row_count": row_count, "truncated": bool(result.get("truncated"))}
        if cancel_check():
            yield _sse("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
            return
        yield _sse("sql_result", payload)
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
                "page_number": 0,
                "chunk_id": f"schema:{c.get('table_name') or c.get('file_id')}",
                "section_header": c["section_header"],
                "snippet": c["text"][:220],
                "chunk_text": c["text"],
                "bbox_json": "[]",
                "score": 1.0,
            }
            for c in referenced_cards[:3]
        ]
        yield _sse("citations", {"citations": citations})
        answer = self._format_sql_answer(message, columns, rows, citations)
        yield _sse("token", {"text": answer})
        if self.verifier.mode != "off":
            yield _sse("verification", {
                "mode": self.verifier.mode,
                "stage": "skipped",
                "verdict": "deterministic_sql",
                "escalated": False,
                "reasons": ["sql_result"],
                "llm_verdict": "",
                "supporting_chunk_ids": [],
            })
        yield _sse("confidence", compute_answer_confidence(
            route="sql",
            outcome=None,
            supporting_citations=len(citations),
            total_citations=len(citations),
            answer=answer,
            sql_rows=row_count,
            question=message,
        ))
        # Persist only Q/A citation IDs (no raw rows/chunks in history)
        ctx = await self.context_manager.build_prompt_messages(system_prompt=build_system_prompt(preset), user_message=message, session_id=session_id, domain_profile=preset.key, n_ctx=self._n_ctx(), evidence_hits=[])
        self.context_manager.persist_turn(session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
        yield _sse("done", {
            "ok": True,
            "citations": citations,
            "sql": result_sql,
            "session_id": ctx.session_id,
            "dataset_id": selected_dataset_id,
            "dataset_label": selected_dataset_label,
        })

    def _format_sql_answer(self, question: str, columns: list[str], rows: list[dict[str, Any]], citations: list[dict[str, Any]]) -> str:
        cite = ""
        if citations:
            c = citations[0]
            cite = f" [[cite:{c['file_id']}:{c['page_number']}:{c['chunk_id']}]]"
        if not rows:
            return f"No matching rows were found for that query.{cite}"
        preview = rows[:10]
        lines = [f"SQL result for: {question}{cite}", "Columns: " + ", ".join(columns)]
        for r in preview:
            lines.append("- " + ", ".join(f"{k}={r.get(k)}" for k in columns))
        if len(rows) > len(preview):
            lines.append(f"(Showing {len(preview)} of {len(rows)} rows)")
        return "\n".join(lines)



