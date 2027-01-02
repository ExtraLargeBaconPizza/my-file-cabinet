from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from backend.rag.sql_prompt import _profile_summary

logger = logging.getLogger(__name__)


def list_indexed_table_cards(*, duckdb_path=None, limit: int = 500, include_samples: bool = True, dataset_id: str | None = None) -> list[dict[str, Any]]:
    """Return schema, provenance, and profile metadata for indexed DuckDB tables."""
    from backend.storage.duckdb_store import open_duckdb
    from backend.storage.tabular_catalog import (
        collection_label_for_root,
        dataset_id_for_root,
        dataset_root_for_file,
        make_table_name,
    )

    cards: list[dict[str, Any]] = []
    select_sql = """
        SELECT file_id, file_path, sheet_name, row_count, column_headers_json,
               table_name, dataset_id, dataset_root, folder_id,
               content_hash, columns_json, profiles_json,
               source_kind, extraction_method, page_number, page_end,
               table_index, bbox_json, context_text, row_labels_json
        FROM tabular_files
    """
    try:
        with open_duckdb(duckdb_path) as conn:
            try:
                if dataset_id:
                    rows = conn.execute(
                        select_sql + " WHERE dataset_id = ? ORDER BY file_path, sheet_name LIMIT ?",
                        (str(dataset_id), max(1, int(limit))),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        select_sql + " ORDER BY file_path, sheet_name LIMIT ?",
                        (max(1, int(limit)),),
                    ).fetchall()
            except Exception as exc:
                logger.warning("Could not read tabular catalog rows: %s", exc)
                return []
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
            except Exception as exc:
                logger.debug("Could not read tabular relationships: %s", exc)
                all_relationships = []
            for (file_id, file_path, sheet_name, row_count, headers_json,
                 stored_table_name, stored_dataset_id, stored_dataset_root, folder_id,
                 content_hash, columns_json, profiles_json,
                 stored_source_kind, stored_extraction_method, stored_page_number,
                 stored_page_end, stored_table_index, stored_bbox_json, stored_context_text,
                 stored_row_labels_json) in rows:
                if file_id is None:
                    continue
                table_name = str(stored_table_name or make_table_name(int(file_id), str(sheet_name or ""), 0))
                dataset_root = str(stored_dataset_root or dataset_root_for_file(str(file_path or "")))
                dataset_id = str(stored_dataset_id or dataset_id_for_root(dataset_root))
                source_kind = str(stored_source_kind or "native")
                extraction_method = str(stored_extraction_method or source_kind)
                page_number = int(stored_page_number or 0)
                page_end = int(stored_page_end or page_number)
                table_index = int(stored_table_index or 0)
                bbox_json = str(stored_bbox_json or "[]")
                context_text = str(stored_context_text or "")
                try:
                    parsed_row_labels = json.loads(stored_row_labels_json or "[]") or []
                except Exception:
                    parsed_row_labels = []
                row_labels = [str(label) for label in parsed_row_labels if str(label).strip()][:120]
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
                stored_column_types = {
                    str(name): str(meta.get("type"))
                    for name, meta in stored_columns.items()
                    if isinstance(meta, dict) and meta.get("type")
                } if isinstance(stored_columns, dict) else {}
                display_cols: list[str] = []
                column_names: list[str] = []
                column_headers: list[str] = []
                column_types: dict[str, str] = {}
                def _append_column(name: str, col_type: str) -> None:
                    column_names.append(name)
                    column_types[name] = col_type
                    original = header_map.get(name) if isinstance(header_map, dict) else None
                    if original is not None and str(original).strip():
                        column_headers.append(str(original))
                    if original is not None and str(original).strip() and str(original) != name:
                        safe_original = str(original).replace('"', "'")
                        label = f'{name} ({col_type}, source header "{safe_original}")'
                    else:
                        label = f"{name} ({col_type})"
                    display_cols.append(
                        f"{label}{_profile_summary(profiles.get(name) or {})}"
                    )

                try:
                    safe_table = table_name.replace('"', '""')
                    col_rows = conn.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
                    for col in col_rows[:200]:
                        name = str(col[1])
                        col_type = str(col[2] or stored_column_types.get(name) or "VARCHAR").upper()
                        _append_column(name, col_type)
                except Exception:
                    for name, col_type in list(stored_column_types.items())[:200]:
                        _append_column(str(name), str(col_type or "VARCHAR").upper())
                sample_lines: list[str] = []
                if include_samples:
                    try:
                        safe_table = table_name.replace('"', '""')
                        rel = conn.execute(f'SELECT * FROM "{safe_table}" LIMIT 8')
                        sample_cols = [str(d[0]) for d in rel.description] if rel.description else column_names
                        for sample_row in rel.fetchall():
                            record = {str(col): str(value)[:120] for col, value in zip(sample_cols, sample_row)}
                            sample_lines.append(json.dumps(record, ensure_ascii=False, default=str)[:500])
                    except Exception:
                        sample_lines = []
                prompt_sample_lines = sample_lines[:2]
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
                if page_number:
                    text += f"\nPage: {page_number}" + (f"-{page_end}" if page_end and page_end != page_number else "")
                if context_text:
                    text += f"\nContext: {context_text[:500]}"
                if row_labels:
                    label_text = "; ".join(row_labels[:30])
                    text += f"\nRow labels: {label_text[:800]}"
                if display_cols:
                    text += "\nColumns:\n- " + "\n- ".join(display_cols)
                if prompt_sample_lines:
                    text += "\nSample rows:\n- " + "\n- ".join(prompt_sample_lines)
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
                    "source_kind": source_kind,
                    "extraction_method": extraction_method,
                    "page_number": page_number,
                    "page_end": page_end,
                    "table_index": table_index,
                    "bbox_json": bbox_json,
                    "context_text": context_text,
                    "row_labels": row_labels,
                })
    except Exception as exc:
        logger.warning("Could not load tabular catalog cards: %s", exc)
    return cards


def find_schema_cards(query: str, *, duckdb_path=None, limit: int = 6) -> list[dict[str, Any]]:
    """Return canonical DuckDB catalog cards relevant to the query."""
    db_cards = list_indexed_table_cards(duckdb_path=duckdb_path, limit=max(int(limit), 500))
    if not db_cards:
        return []
    relevant = _pick_relevant_schema_cards(query, db_cards)
    if relevant:
        return relevant[:limit]
    return db_cards[:limit]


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
    from backend.rag.answer_policy import detect_question_shape, is_definitional_question

    if is_definitional_question(question):
        return False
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


_YEAR_TOKEN_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_IDENTITY_GENERIC_TOKENS = _SCHEMA_GENERIC_TOKENS | {
    "permit", "permits", "job", "jobs", "work", "works", "project", "projects",
    "application", "applications", "inspection", "inspections", "issuance",
    "issued", "dataset", "datasets", "open", "sample", "samples", "structure",
    "structures", "builder", "builders", "contractor", "contractors",
}


def _identity_tokens(text: str) -> set[str]:
    return {
        token for token in _query_tokens(text)
        if token not in _IDENTITY_GENERIC_TOKENS and not any(ch.isdigit() for ch in token)
    }


def _year_tokens(text: str) -> set[str]:
    return set(_YEAR_TOKEN_RE.findall(str(text or "")))


def _card_year_tokens(card: dict[str, Any]) -> set[str]:
    parts = [
        " ".join(str(x) for x in (card.get("column_names") or [])),
        " ".join(str(x) for x in (card.get("column_headers") or [])),
        str(card.get("context_text") or ""),
    ]
    return _year_tokens(" ".join(parts))


def _table_sample_tokens(card: dict[str, Any]) -> set[str]:
    parts: list[str] = []
    for row in (card.get("sample_rows") or [])[:8]:
        if isinstance(row, dict):
            parts.append(" ".join(f"{k} {v}" for k, v in row.items()))
        else:
            parts.append(str(row))
    row_labels = [str(label) for label in (card.get("row_labels") or []) if str(label).strip()]
    if row_labels:
        parts.append(" ".join(row_labels[:120]))
    if not parts:
        text = str(card.get("text") or "")
        if "Sample rows:" in text:
            parts.append(text.split("Sample rows:", 1)[1])
    if not parts:
        return set()
    return _distinctive_schema_tokens(" ".join(parts))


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
    query_tokens = _identity_tokens(query)
    if not query_tokens:
        return False
    identity_tokens = _identity_tokens(" ".join(candidates))
    return bool(query_tokens & identity_tokens)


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
        m_hdr = re.search(r'source header:\s*([^)]+)\)|source header\s+"([^"]+)"', item, re.IGNORECASE)
        if m_hdr:
            headers.append((m_hdr.group(1) or m_hdr.group(2) or "").strip())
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
        if len(raw) < 2 or raw in _RECORD_STOPWORDS or raw.isdigit():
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
        + [str(x) for x in (card.get("row_labels") or [])]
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
    year_overlap = _year_tokens(query) & _card_year_tokens(card)
    score = (
        3 * len(meta_overlap)
        + len(col_overlap)
        + 3 * len(phrase_hits)
        + 2 * min(4, len(sample_overlap))
        + 2 * min(4, len(year_overlap))
    )
    return {
        "score": score,
        "meta_overlap": meta_overlap,
        "col_overlap": col_overlap,
        "phrase_hits": phrase_hits,
        "sample_overlap": sample_overlap,
        "year_overlap": year_overlap,
    }


def _schema_card_score(query: str, card: dict[str, Any]) -> int:
    details = _card_match_details(query, card)
    return int(details["score"]) if details else 0


_EXPLANATORY_QUESTION_RE = re.compile(
    r"^\s*(?:why\b|how\s+(?:does|do|did|is|are|would|should)\b|explain\b|describe\b|summarize\b|summary\b)|"
    r"\b(?:in your own words|what does .{0,80}\b(?:say|mean|state)\b)\b",
    re.IGNORECASE,
)


def match_indexed_tabular_tables(
    query: str,
    *,
    duckdb_path=None,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Find indexed tables whose file/sheet/column metadata matches a question."""
    from backend.rag.answer_policy import detect_question_shape

    if detect_question_shape(query) == "classification" or _EXPLANATORY_QUESTION_RE.search(str(query or "")):
        return []
    cards = list_indexed_table_cards(duckdb_path=duckdb_path, include_samples=False)
    if not cards:
        return []
    has_cue = _has_tabular_cue(query)
    analytical = _is_analytical_question(query)
    matches: list[tuple[int, dict[str, Any]]] = []
    record_cue = bool(re.search(
        r"\b(?:dataset|feature|uniqueid|records?|rows?|permit|building|patient|job)\b",
        str(query or "").lower(),
    ))
    for card in cards:
        details = _card_match_details(query, card)
        record = _card_record_details(query, card)
        explicit_ref = _references_table_identity(query, card)
        strong_record = bool(
            record["identifiers"]
            and (record["meta_hits"] or record["col_hits"])
        )
        record_accepted = strong_record or bool(
            analytical
            and len(record["col_hits"]) >= 2
            and len(record["meta_hits"]) >= 1
            and record_cue
        )
        metadata_accepted = explicit_ref
        if not metadata_accepted and details is not None:
            meta_overlap = details["meta_overlap"]
            col_overlap = details["col_overlap"]
            phrase_hits = details["phrase_hits"]
            sample_overlap = details.get("sample_overlap") or set()
            year_overlap = details.get("year_overlap") or set()
            evidence_hits = (
                len(meta_overlap) + len(col_overlap) + len(phrase_hits)
                + len(sample_overlap) + len(year_overlap)
            )
            if phrase_hits and (analytical or strong_record or has_cue):
                metadata_accepted = True
            elif analytical and evidence_hits >= 3 and (meta_overlap or col_overlap) and (sample_overlap or year_overlap):
                metadata_accepted = True
        if metadata_accepted or record_accepted:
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


def _is_extracted_card(card: dict[str, Any]) -> bool:
    return str(card.get("source_kind") or "native") == "document_extracted"


def _tabular_card_score(query: str, card: dict[str, Any]) -> int:
    query_tokens = _query_tokens(query)
    identity = " ".join(
        [
            Path(str(card.get("file_path") or "")).stem,
            str(card.get("sheet_name") or ""),
            str(card.get("table_name") or ""),
            str(card.get("dataset_label") or ""),
            str(card.get("context_text") or ""),
        ]
    )
    id_tokens = _query_tokens(identity)
    columns = [str(x) for x in (card.get("column_names") or [])] + [
        str(x) for x in (card.get("column_headers") or [])
    ]
    col_tokens = _query_tokens(" ".join(columns))
    score = 3 * len(query_tokens & id_tokens) + len(query_tokens & col_tokens)
    score += 2 * min(4, len(_distinctive_schema_tokens(query) & _table_sample_tokens(card)))
    score += 2 * min(4, len(_year_tokens(query) & _card_year_tokens(card)))
    if _references_table_identity(query, card):
        score += 10
    return score


def _order_cards_in_dataset(
    cards: list[dict[str, Any]],
    scores: dict[int, int],
    *,
    query: str,
    has_cue: bool,
    limit: int,
) -> list[dict[str, Any]]:
    limit = max(1, int(limit))
    if not cards:
        return []
    positive = sorted(
        (c for c in cards if scores.get(id(c), 0) > 0),
        key=lambda c: (-scores.get(id(c), 0), str(c.get("file_path") or ""), str(c.get("sheet_name") or "")),
    )
    if not positive:
        if has_cue and len(cards) <= limit:
            return sorted(cards, key=lambda c: (str(c.get("file_path") or ""), str(c.get("sheet_name") or "")))
        return []
    if not any(card.get("relationships") for card in cards) and len(cards) <= limit:
        ordered = list(positive)
        seen = {id(c) for c in ordered}
        for card in sorted(cards, key=lambda c: (str(c.get("file_path") or ""), str(c.get("sheet_name") or ""))):
            if id(card) not in seen:
                ordered.append(card)
                seen.add(id(card))
        return ordered
    explicit = [c for c in cards if _references_table_identity(query, c)]
    top_score = scores.get(id(positive[0]), 0)
    threshold = max(2, (top_score + 1) // 2)
    strong_positive = [c for c in positive if scores.get(id(c), 0) >= threshold]
    seeds = [c for c in explicit] if explicit else strong_positive
    if not seeds:
        seeds = positive[:1]
    by_table = {str(c.get("table_name") or "").lower(): c for c in cards if c.get("table_name")}
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    queue = list(seeds)
    if explicit:
        for card in strong_positive:
            if card not in queue:
                queue.append(card)
    while queue and len(selected) < limit:
        card = queue.pop(0)
        if id(card) in seen:
            continue
        seen.add(id(card))
        selected.append(card)
        for rel in card.get("relationships") or []:
            try:
                confidence = float(rel.get("confidence") or 0.0)
            except Exception:
                confidence = 0.0
            if confidence < 0.75:
                continue
            other_name = ""
            if str(rel.get("from_table") or "").lower() == str(card.get("table_name") or "").lower():
                other_name = str(rel.get("to_table") or "").lower()
            elif str(rel.get("to_table") or "").lower() == str(card.get("table_name") or "").lower():
                other_name = str(rel.get("from_table") or "").lower()
            other = by_table.get(other_name)
            if other is not None and id(other) not in seen:
                queue.append(other)
    return selected


_PRIORITY_COLUMN_NAMES = {
    "id", "patient", "encounter", "provider", "organization", "organisation", "payer",
    "code", "description", "reasondescription", "first", "last", "name", "title",
    "city", "state", "category", "units", "unit", "date", "start", "stop",
    "birthdate", "deathdate", "gender", "race", "ethnicity", "marital", "address", "zip",
}
_ALWAYS_KEEP_COLUMNS = {
    "id", "patient", "encounter", "provider", "organization", "organisation", "payer",
    "description", "reasondescription", "first", "last", "name", "title",
    "city", "state", "date", "start", "stop", "value", "amount", "base_cost",
    "birthdate", "deathdate", "gender", "race", "ethnicity",
}


def _trim_card_columns(query: str, card: dict[str, Any], *, max_columns: int = 30) -> dict[str, Any]:
    names = [str(name) for name in (card.get("column_names") or card.get("columns") or []) if str(name).strip()]
    if len(names) <= max_columns:
        return card
    headers = [str(h) for h in (card.get("column_headers") or [])]
    aligned_headers = len(headers) == len(names)
    column_types = card.get("column_types") if isinstance(card.get("column_types"), dict) else {}
    profiles = card.get("profiles") if isinstance(card.get("profiles"), dict) else {}
    query_text = str(query or "").lower()
    query_tokens = _query_tokens(query)
    distinctive = _distinctive_schema_tokens(query)
    query_numbers = {num for num in re.findall(r"\d+(?:\.\d+)?", query_text)}
    relationship_columns: set[str] = set()
    for rel in card.get("relationships") or []:
        for key in ("from_column", "to_column"):
            value = str(rel.get(key) or "").strip().lower()
            if value:
                relationship_columns.add(value)

    scored: list[tuple[float, int, str]] = []
    for idx, name in enumerate(names):
        low = name.lower()
        header = headers[idx] if aligned_headers else ""
        label_tokens = _query_tokens(f"{low} {header}")
        score = 6.0 * len(label_tokens & query_tokens)
        score += 3.0 * len(label_tokens & distinctive)
        if low in query_tokens:
            score += 4.0
        if low in _PRIORITY_COLUMN_NAMES:
            score += 2.0
        if low in relationship_columns:
            score += 3.0
        if re.search(r"(?:^|_)(?:id|patient|encounter|provider|organization|payer)(?:_|$)", low):
            score += 4.0
        elif re.search(r"id$", low):
            score += 1.5
        if header and header.lower() in query_text:
            score += 4.0
        profile = profiles.get(name) if isinstance(profiles, dict) else {}
        sample_values: list[str] = []
        if isinstance(profile, dict):
            for item in [*(profile.get("sample_values") or []), *(profile.get("top_values") or [])]:
                value = item.get("value") if isinstance(item, dict) else item
                if value is not None:
                    sample_values.append(str(value).lower())
        def _value_matches_query(value: str) -> bool:
            if len(value) >= 3 and re.search(
                rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])",
                query_text,
            ):
                return True
            return any(
                len(number) >= 3
                and re.search(rf"(?<![a-z0-9]){re.escape(number)}(?![a-z0-9])", value)
                for number in query_numbers
            )

        if any(_value_matches_query(value) for value in sample_values[:20]):
            score += 5.0
        scored.append((score, idx, name))

    always_indices = [idx for idx, name in enumerate(names) if name.lower() in _ALWAYS_KEEP_COLUMNS]
    scored.sort(key=lambda item: (-item[0], item[1]))
    keep_indices = list(always_indices[:max_columns])
    for _score, idx, _name in scored:
        if idx not in keep_indices:
            keep_indices.append(idx)
        if len(keep_indices) >= max_columns:
            break
    minimum_columns = min(6, max_columns, len(names))
    if len(keep_indices) < minimum_columns:
        for _score, idx, _name in scored:
            if idx not in keep_indices:
                keep_indices.append(idx)
            if len(keep_indices) >= minimum_columns:
                break
    keep_indices = sorted(set(keep_indices))
    keep_names = [names[idx] for idx in keep_indices]
    keep_set = set(keep_names)
    out = dict(card)
    out["column_names"] = keep_names
    out["column_headers"] = [headers[idx] for idx in keep_indices] if aligned_headers else []
    out["column_types"] = {
        str(key): value for key, value in column_types.items() if str(key) in keep_set
    }
    out["profiles"] = {
        str(key): value for key, value in profiles.items() if str(key) in keep_set
    }
    trimmed_samples: list[str] = []
    for sample in card.get("sample_rows") or []:
        try:
            parsed = json.loads(str(sample))
            if isinstance(parsed, dict):
                filtered = {key: value for key, value in parsed.items() if key in keep_set}
                trimmed_samples.append(json.dumps(filtered, ensure_ascii=False, default=str)[:500])
            else:
                trimmed_samples.append(str(sample)[:500])
        except Exception:
            trimmed_samples.append(str(sample)[:500])
    out["sample_rows"] = trimmed_samples
    return out


def select_tabular_schema_cards(
    query: str,
    *,
    schema_cards: list[dict[str, Any]] | None = None,
    duckdb_path=None,
    limit: int = 24,
    filters: dict[str, Any] | None = None,
    dataset_id: str | None = None,
    use_provided_cards: bool = False,
    loader=None,
) -> list[dict[str, Any]]:
    """Select tables from one coherent dataset, never mixing unrelated sources."""
    load_cards = loader or list_indexed_table_cards
    cards = [] if use_provided_cards else load_cards(
        duckdb_path=duckdb_path,
        limit=max(int(limit), 500),
        include_samples=True,
        dataset_id=dataset_id,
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
    ordered = _order_cards_in_dataset(
        dataset_cards,
        scores,
        query=query,
        has_cue=has_cue,
        limit=limit,
    )
    return [_trim_card_columns(query, card) for card in ordered]
