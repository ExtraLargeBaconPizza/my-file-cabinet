from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.rag.sql_prompt import _profile_summary
from backend.storage.lancedb_store import open_chunks_table, table_to_rows


def list_indexed_table_cards(*, duckdb_path=None, limit: int = 500, include_samples: bool = True, dataset_id: str | None = None) -> list[dict[str, Any]]:
    """Return schema, provenance, and profile metadata for indexed DuckDB tables."""
    from backend.storage.duckdb_store import open_duckdb
    from backend.storage.tabular_catalog import (
        collection_label_for_root,
        dataset_id_for_root,
        dataset_root_for_file,
        legacy_table_name,
    )

    cards: list[dict[str, Any]] = []
    filter_in_python = False
    try:
        with open_duckdb(duckdb_path) as conn:
            try:
                if dataset_id:
                    rows = conn.execute(
                        """
                        SELECT file_id, file_path, sheet_name, row_count, column_headers_json,
                               table_name, dataset_id, dataset_root, folder_id,
                               content_hash, columns_json, profiles_json,
                               source_kind, extraction_method, page_number, page_end,
                               table_index, bbox_json, context_text, row_labels_json
                        FROM tabular_files
                        WHERE dataset_id = ?
                        ORDER BY file_path, sheet_name
                        LIMIT ?
                        """,
                        (str(dataset_id), max(1, int(limit))),
                    ).fetchall()
                    if not rows:
                        filter_in_python = True
                        rows = conn.execute(
                            """
                            SELECT file_id, file_path, sheet_name, row_count, column_headers_json,
                                   table_name, dataset_id, dataset_root, folder_id,
                                   content_hash, columns_json, profiles_json,
                                   source_kind, extraction_method, page_number, page_end,
                                   table_index, bbox_json, context_text, row_labels_json
                            FROM tabular_files
                            ORDER BY file_path, sheet_name
                            LIMIT ?
                            """,
                            (max(1, int(limit), 5000),),
                        ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT file_id, file_path, sheet_name, row_count, column_headers_json,
                               table_name, dataset_id, dataset_root, folder_id,
                               content_hash, columns_json, profiles_json,
                               source_kind, extraction_method, page_number, page_end,
                               table_index, bbox_json, context_text, row_labels_json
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
                rows = [tuple(r) + (None,) * 15 for r in legacy_rows]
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
                 content_hash, columns_json, profiles_json,
                 stored_source_kind, stored_extraction_method, stored_page_number,
                 stored_page_end, stored_table_index, stored_bbox_json, stored_context_text,
                 stored_row_labels_json) in rows:
                if file_id is None:
                    continue
                table_name = str(stored_table_name or legacy_table_name(file_id, sheet_name))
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
    except Exception:
        pass
    if dataset_id and filter_in_python:
        cards = [card for card in cards if str(card.get("dataset_id") or "") == str(dataset_id)]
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
    return False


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
            sample_overlap = details.get("sample_overlap") or set()
            year_overlap = details.get("year_overlap") or set()
            explicit_ref = _references_table_identity(query, card)
            evidence_hits = (
                len(meta_overlap) + len(col_overlap) + len(phrase_hits)
                + len(sample_overlap) + len(year_overlap)
            )
            if _is_extracted_card(card):
                legacy_accepted = bool(
                    explicit_ref
                    or (has_cue and phrase_hits)
                    or (has_cue and evidence_hits >= 3)
                )
            else:
                legacy_accepted = bool(
                    explicit_ref
                    or (has_cue and (evidence_hits >= 2 or phrase_hits))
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
    return _order_cards_in_dataset(dataset_cards, scores, has_cue=has_cue, limit=limit)


def _infer_table_name(text: str) -> str:
    m = re.search(r"Table:\s*([A-Za-z0-9_]+)", text)
    if m:
        name = m.group(1)
        return "tbl_" + re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()[:40]
    return "unknown_table"
