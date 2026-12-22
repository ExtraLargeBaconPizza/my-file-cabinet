from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


def _table_from_dataframe(df: pd.DataFrame, sheet_name: str) -> dict[str, Any] | None:
    if df is None or len(df.columns) < 2 or len(df) < 1:
        return None
    from .tabular_parser import TabularParser

    parser = TabularParser()
    table = parser._df_to_table(df, sheet_name)
    table["extracted_table"] = True
    return table


def _rows_to_table(rows: list[list[Any]], sheet_name: str) -> dict[str, Any] | None:
    cleaned: list[list[str]] = []
    for row in rows:
        if row is None:
            continue
        values = ["" if cell is None else str(cell).strip() for cell in row]
        if any(values):
            cleaned.append(values)
    if len(cleaned) < 2:
        return None
    width = max(len(row) for row in cleaned)
    if width < 2:
        return None
    normalized = [row + [""] * (width - len(row)) for row in cleaned]
    header = normalized[0]
    data = normalized[1:]
    if not data:
        return None
    df = pd.DataFrame(data, columns=header)
    return _table_from_dataframe(df, sheet_name)


def _split_pipe_row(line: str, *, strip_outer: bool) -> list[str] | None:
    raw = str(line or "").strip()
    if "|" not in raw:
        return None
    if strip_outer and raw.startswith("|") and raw.endswith("|"):
        raw = raw[1:-1]
    cells = [cell.strip() for cell in raw.split("|")]
    if len(cells) < 2:
        return None
    return cells


def extract_pipe_tables(text: str, *, name_prefix: str = "table") -> list[dict[str, Any]]:
    """Extract GFM or plain pipe-grid tables from text blocks.

    Supports both standard Markdown separator tables and delimiter-free pipe
    grids (such as converted financial statement tables).
    """
    lines = str(text or "").splitlines()
    tables: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, ...], ...]] = set()
    idx = 0
    table_no = 0
    while idx < len(lines):
        line = lines[idx]
        if "|" not in line:
            idx += 1
            continue
        # Collect the maximal run of non-empty pipe-bearing lines.
        run: list[str] = []
        j = idx
        while j < len(lines):
            current = lines[j].strip()
            if not current or "|" not in current:
                break
            run.append(lines[j])
            j += 1
        if len(run) < 2:
            idx = j if j > idx else idx + 1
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
        # Drop trailing/leading rows that have only one non-empty cell.
        while parsed_rows and sum(1 for c in parsed_rows[0] if c) < 2:
            parsed_rows.pop(0)
        while parsed_rows and sum(1 for c in parsed_rows[-1] if c) < 2:
            parsed_rows.pop()
        if len(parsed_rows) >= 2 and max(len(r) for r in parsed_rows) >= 2:
            width = max(len(r) for r in parsed_rows)
            normalized = [r + [""] * (width - len(r)) for r in parsed_rows]
            if sum(1 for c in normalized[1] if c) >= 1:
                signature = tuple(tuple(r) for r in normalized)
                if signature not in seen:
                    seen.add(signature)
                    table_no += 1
                    table = _rows_to_table(normalized, f"{name_prefix}_table_{table_no}")
                    if table:
                        tables.append(table)
        idx = j if j > idx else idx + 1
    return tables


def table_schema_block(table: dict[str, Any], *, page_number: int = 0):
    from .tabular_parser import TabularParser
    from .base import ParseBlock

    block = TabularParser()._schema_card_block(table)
    block.page_number = int(page_number or 0)
    return block


def extract_pipe_tables_from_blocks(
    blocks: list[Any],
    *,
    name_prefix: str,
    start_index: int = 0,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Return extracted tables and schema-card blocks for parsed text blocks."""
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
        for table in block_tables:
            signature = repr(table.get("columns")) + repr(table.get("rows"))
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            count += 1
            table["sheet_name"] = f"{name_prefix}_table_{count}"
            tables.append(table)
            schema_blocks.append(table_schema_block(table, page_number=page_number))
    return tables, schema_blocks


def tables_from_row_groups(
    row_groups: list[tuple[list[list[Any]] | None, int, str]],
    *,
    name_prefix: str,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Convert (rows, page_number, label) table groups into tables + schema cards."""
    tables: list[dict[str, Any]] = []
    schema_blocks: list[Any] = []
    seen: set[str] = set()
    for index, (rows, page_number, label) in enumerate(row_groups, start=1):
        if not rows:
            continue
        sheet_suffix = re.sub(r"[^A-Za-z0-9_]+", "_", label or "").strip("_") or f"table_{index}"
        table = _rows_to_table(rows, f"{name_prefix}_{sheet_suffix}")
        if not table:
            continue
        signature = repr(table.get("columns")) + repr(table.get("rows"))
        if signature in seen:
            continue
        seen.add(signature)
        tables.append(table)
        schema_blocks.append(table_schema_block(table, page_number=page_number))
    return tables, schema_blocks


def sanitize_sheet_prefix(path: str | Path) -> str:
    stem = Path(str(path)).stem
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
    return (cleaned or "table")[:40]
