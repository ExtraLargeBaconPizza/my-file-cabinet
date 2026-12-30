from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")
_YEAR_HEADER_RE = re.compile(r"^(?:19|20)\d{2}(?:\s*\([^)]*\))?$")
_CURRENCY_RE = re.compile(r"^[\s$€£¥]+|[\s$€£¥]+$")


def max_table_rows() -> int:
    try:
        return max(1, int(os.environ.get("BRIEFCASE_MAX_TABLE_ROWS", "10000")))
    except Exception:
        return 10000


def max_table_columns() -> int:
    try:
        return max(2, int(os.environ.get("BRIEFCASE_MAX_TABLE_COLUMNS", "128")))
    except Exception:
        return 128


def max_tables_per_document() -> int:
    try:
        return max(1, int(os.environ.get("BRIEFCASE_MAX_TABLES_PER_DOC", "50")))
    except Exception:
        return 50


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _coerce_cell(value: Any) -> Any:
    text = _cell_text(value)
    if not text:
        return ""
    negative = False
    body = text
    if body.startswith("(") and body.endswith(")"):
        negative = True
        body = body[1:-1].strip()
    percent = body.endswith("%")
    if percent:
        body = body[:-1].strip()
    body = _CURRENCY_RE.sub("", body).strip()
    if negative and body.startswith(("-", "+")):
        return text
    if not re.fullmatch(r"[+-]?\d[\d,]*(?:\.\d+)?", body):
        return text
    integer_part = body.split(".", 1)[0].lstrip("+-").replace(",", "")
    if len(integer_part) > 1 and integer_part.startswith("0"):
        return text
    try:
        number_text = body.replace(",", "")
        value_number: int | float
        if "." in number_text or percent or negative:
            value_number = float(number_text)
            if negative:
                value_number = -value_number
            if not percent and "." not in number_text and float(value_number).is_integer():
                value_number = int(value_number)
        else:
            value_number = int(number_text)
        return value_number
    except Exception:
        return text


def _clean_matrix(rows: list[list[Any]]) -> list[list[str]]:
    cleaned: list[list[str]] = []
    for row in rows:
        if row is None:
            continue
        if isinstance(row, str):
            values = [_cell_text(cell) for cell in row.split("|")]
        else:
            try:
                values = [_cell_text(cell) for cell in row]
            except TypeError:
                values = [_cell_text(row)]
        if any(values):
            cleaned.append(values)
    if not cleaned:
        return []
    width = max(len(row) for row in cleaned)
    normalized = [row + [""] * (width - len(row)) for row in cleaned]
    keep_columns = [
        index for index in range(width)
        if any(row[index] for row in normalized)
    ]
    if len(keep_columns) < 2:
        return []
    return [[row[index] for index in keep_columns] for row in normalized]


def _header_names(header: list[str]) -> list[str]:
    names = [_cell_text(cell) for cell in header]
    year_like = sum(1 for name in names[1:] if _YEAR_HEADER_RE.match(name))
    out: list[str] = []
    for index, name in enumerate(names):
        if name:
            out.append(name)
        elif index == 0 and year_like:
            out.append("item")
        else:
            out.append(f"column_{index + 1}")
    return out


def _is_sparse_row(row: list[str]) -> bool:
    return sum(1 for cell in row if cell) < 2


def _quality_ok(rows: list[list[str]], *, min_data_rows: int = 1, require_numeric: bool = False) -> bool:
    if len(rows) < min_data_rows + 1:
        return False
    header = rows[0]
    data = rows[1:]
    if len(header) < 2:
        return False
    non_empty = sum(1 for row in data for cell in row if cell)
    if non_empty == 0:
        return False
    filled_rows = sum(1 for row in data if any(cell for cell in row))
    if filled_rows < min_data_rows:
        return False
    if require_numeric:
        numeric_cells = 0
        total_cells = 0
        for row in data:
            for cell in row:
                if not cell:
                    continue
                total_cells += 1
                if isinstance(_coerce_cell(cell), (int, float)):
                    numeric_cells += 1
        if total_cells == 0 or numeric_cells < max(1, total_cells // 4):
            return False
    width = len(header)
    data_rows = [tuple(row) for row in data if any(cell for cell in row)]
    if len(data_rows) >= 4 and len(set(data_rows)) == 1:
        return False
    if width > max_table_columns() or len(data) > max_table_rows():
        return False
    return True


def rows_to_table(
    rows: list[list[Any]],
    sheet_name: str,
    *,
    source_kind: str = "document_extracted",
    extraction_method: str = "",
    page_number: int = 0,
    page_end: int | None = None,
    context_text: str = "",
    bbox_json: str = "[]",
    table_index: int = 0,
    min_data_rows: int = 1,
    require_numeric: bool = False,
    trim_sparse: bool = True,
) -> dict[str, Any] | None:
    normalized = _clean_matrix(rows)
    if not normalized or len(normalized[0]) < 2:
        return None
    if trim_sparse:
        while len(normalized) > 2 and _is_sparse_row(normalized[0]):
            normalized.pop(0)
        while len(normalized) > 2 and _is_sparse_row(normalized[-1]):
            normalized.pop()
    if not _quality_ok(normalized, min_data_rows=min_data_rows, require_numeric=require_numeric):
        return None
    header = _header_names(normalized[0])
    data_rows: list[list[Any]] = []
    for row in normalized[1:]:
        data_rows.append([_coerce_cell(cell) for cell in row])
    if not data_rows:
        return None
    frame = pd.DataFrame(data_rows, columns=header)
    from backend.ingestion.parsers.tabular_parser import TabularParser

    table = TabularParser()._df_to_table(frame, sheet_name)
    table["source_kind"] = source_kind
    table["extraction_method"] = extraction_method or source_kind
    table["page_number"] = int(page_number or 0)
    table["page_end"] = int(page_end if page_end is not None else page_number or 0)
    table["table_index"] = int(table_index or 0)
    table["context_text"] = _cell_text(context_text)[:1000]
    table["bbox_json"] = bbox_json if isinstance(bbox_json, str) else "[]"
    return table


def _split_pipe_row(line: str, *, strip_outer: bool) -> list[str] | None:
    raw = _cell_text(line)
    if "|" not in raw:
        return None
    if strip_outer and raw.startswith("|") and raw.endswith("|"):
        raw = raw[1:-1]
    cells = [_cell_text(cell) for cell in raw.split("|")]
    if len(cells) < 2:
        return None
    return cells


def extract_pipe_tables(text: str, *, name_prefix: str = "table") -> list[dict[str, Any]]:
    lines = str(text or "").splitlines()
    tables: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, ...], ...]] = set()
    idx = 0
    table_no = 0
    while idx < len(lines):
        if "|" not in lines[idx]:
            idx += 1
            continue
        run: list[str] = []
        end = idx
        while end < len(lines):
            current = lines[end].strip()
            if not current or "|" not in current:
                break
            run.append(lines[end])
            end += 1
        if len(run) < 2:
            idx = end if end > idx else idx + 1
            continue
        strip_outer = all(
            row.strip().startswith("|") and row.strip().endswith("|") for row in run
        )
        parsed_rows: list[list[str]] = []
        for row in run:
            cells = _split_pipe_row(row, strip_outer=strip_outer)
            if cells is None:
                continue
            if cells and all(_SEPARATOR_CELL_RE.match(cell or "") for cell in cells if cell):
                continue
            parsed_rows.append(cells)
        if len(parsed_rows) >= 2 and max(len(row) for row in parsed_rows) >= 2:
            width = max(len(row) for row in parsed_rows)
            normalized = [row + [""] * (width - len(row)) for row in parsed_rows]
            signature = tuple(tuple(row) for row in normalized)
            if signature not in seen:
                seen.add(signature)
                table_no += 1
                table = rows_to_table(
                    normalized,
                    f"{name_prefix}_table_{table_no}",
                    extraction_method="text_pipe",
                    table_index=table_no,
                )
                if table:
                    tables.append(table)
        idx = end if end > idx else idx + 1
    return tables


def table_schema_block(table: dict[str, Any], *, page_number: int = 0):
    from backend.ingestion.parsers.base import ParseBlock
    from backend.ingestion.parsers.tabular_parser import TabularParser

    block = TabularParser()._schema_card_block(table)
    block.page_number = int(page_number or table.get("page_number") or 0)
    prefix: list[str] = []
    if table.get("context_text"):
        prefix.append(f"Context: {str(table.get('context_text'))[:500]}")
    if block.page_number:
        page_end = int(table.get("page_end") or block.page_number)
        prefix.append(f"Page: {block.page_number}" + (f"-{page_end}" if page_end != block.page_number else ""))
    if prefix:
        block.text = "\n".join(prefix) + "\n" + block.text
    block.metadata = {
        **(block.metadata or {}),
        "source_kind": str(table.get("source_kind") or "document_extracted"),
        "extraction_method": str(table.get("extraction_method") or ""),
    }
    return block


def extract_pipe_tables_from_blocks(
    blocks: list[Any],
    *,
    name_prefix: str,
    start_index: int = 0,
) -> tuple[list[dict[str, Any]], list[Any]]:
    tables: list[dict[str, Any]] = []
    schema_blocks: list[Any] = []
    seen_signatures: set[str] = set()
    count = start_index
    for block in blocks:
        block_tables = extract_pipe_tables(
            str(getattr(block, "text", "") or ""),
            name_prefix=name_prefix,
        )
        page_number = int(getattr(block, "page_number", 0) or 0)
        context = str(getattr(block, "section_header", "") or "")
        for table in block_tables:
            signature = repr(table.get("columns")) + repr(table.get("rows"))
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            count += 1
            table["sheet_name"] = f"{name_prefix}_table_{count}"
            table["page_number"] = page_number
            table["page_end"] = page_number
            table["table_index"] = count
            table["context_text"] = table.get("context_text") or context
            tables.append(table)
            schema_blocks.append(table_schema_block(table, page_number=page_number))
    return tables, schema_blocks


def _row_group_header_signature(rows: list[list[Any]]) -> tuple[tuple[str, ...], int] | None:
    normalized = _clean_matrix(rows)
    if not normalized:
        return None
    for row in normalized:
        if not _is_sparse_row(row):
            return tuple(_cell_text(cell).lower() for cell in row), len(row)
    return None


def tables_from_row_groups(
    row_groups: list[Any],
    *,
    name_prefix: str,
    extraction_method: str = "",
    source_kind: str = "document_extracted",
    merge_continuations: bool = False,
) -> tuple[list[dict[str, Any]], list[Any]]:
    groups: list[dict[str, Any]] = []
    for entry in row_groups:
        if isinstance(entry, dict):
            groups.append({
                "rows": entry.get("rows") or [],
                "page_number": int(entry.get("page_number") or 0),
                "page_end": int(entry.get("page_end") or entry.get("page_number") or 0),
                "label": str(entry.get("label") or ""),
                "context_text": str(entry.get("context_text") or ""),
                "bbox_json": entry.get("bbox_json") or "[]",
                "extraction_method": str(entry.get("extraction_method") or extraction_method),
            })
        else:
            rows, page_number, label = entry
            groups.append({
                "rows": rows or [],
                "page_number": int(page_number or 0),
                "page_end": int(page_number or 0),
                "label": str(label or ""),
                "context_text": "",
                "bbox_json": "[]",
                "extraction_method": extraction_method,
            })
    if merge_continuations:
        merged: list[dict[str, Any]] = []
        for group in groups:
            signature = _row_group_header_signature(group["rows"])
            if (
                merged
                and signature is not None
                and merged[-1].get("_signature") == signature
                and group["page_number"] > merged[-1]["page_end"]
                and group["page_number"] <= merged[-1]["page_end"] + 1
            ):
                prev_rows = list(merged[-1]["rows"])
                new_rows = list(group["rows"])
                if new_rows:
                    prev_rows.extend(new_rows[1:])
                merged[-1]["rows"] = prev_rows
                merged[-1]["page_end"] = max(merged[-1]["page_end"], group["page_number"])
                if not merged[-1]["context_text"] and group["context_text"]:
                    merged[-1]["context_text"] = group["context_text"]
                continue
            item = dict(group)
            item["_signature"] = signature
            merged.append(item)
        groups = merged

    tables: list[dict[str, Any]] = []
    schema_blocks: list[Any] = []
    seen: set[str] = set()
    cap = max_tables_per_document()
    for index, group in enumerate(groups, start=1):
        if len(tables) >= cap:
            break
        rows = group["rows"]
        if not rows:
            continue
        label = re.sub(r"[^A-Za-z0-9_]+", "_", group["label"] or "").strip("_") or f"table_{index}"
        sheet_name = f"{name_prefix}_{label}"
        table = rows_to_table(
            rows,
            sheet_name,
            source_kind=source_kind,
            extraction_method=group.get("extraction_method") or extraction_method,
            page_number=int(group.get("page_number") or 0),
            page_end=int(group.get("page_end") or group.get("page_number") or 0),
            context_text=str(group.get("context_text") or ""),
            bbox_json=group.get("bbox_json") or "[]",
            table_index=len(tables) + 1,
        )
        if not table:
            continue
        signature = repr(table.get("columns")) + repr(table.get("rows"))
        if signature in seen:
            continue
        seen.add(signature)
        tables.append(table)
        schema_blocks.append(table_schema_block(table, page_number=int(table.get("page_number") or 0)))
    return tables, schema_blocks


def sanitize_sheet_prefix(path: str | Path) -> str:
    stem = Path(str(path)).stem
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
    return (cleaned or "table")[:40]
