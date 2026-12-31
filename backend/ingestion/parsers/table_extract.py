from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")
_YEAR_HEADER_RE = re.compile(r"^(?:19|20)\d{2}(?:\s*\([^)]*\))?$")
_CURRENCY_RE = re.compile(r"^[\s$€£¥]+|[\s$€£¥]+$")
_UNIT_NOTE_RE = re.compile(
    r"\(\s*in\s+(?:millions|thousands|billions|dollars|euros|pounds)"
    r"|except (?:per share|share)|amounts?\s+in\b",
    re.IGNORECASE,
)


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
        if index == 0 and (not name or (year_like and _UNIT_NOTE_RE.search(name))):
            out.append("item")
        elif index == 1 and len(names) == 2 and _UNIT_NOTE_RE.search(name):
            out.append("value")
        elif name:
            out.append(name)
        else:
            out.append(f"column_{index + 1}")
    return out


def _is_sparse_row(row: list[str]) -> bool:
    return sum(1 for cell in row if cell) < 2


def _is_value_header_row(row: list[str]) -> bool:
    return len(row) == 2 and not row[0] and bool(row[1]) and bool(_UNIT_NOTE_RE.search(row[1]))


def _looks_like_units_row(row: list[str]) -> bool:
    values = [cell for cell in row if cell]
    if len(values) < 2:
        return False
    if not all(re.fullmatch(r"[\s$€£¥()%A-Za-z]{1,16}", value) for value in values):
        return False
    return any(re.search(r"[$€£¥%]", value) for value in values)


def _row_looks_numeric_data(row: list[str]) -> bool:
    for cell in row:
        coerced = _coerce_cell(cell)
        if not isinstance(coerced, (int, float)):
            continue
        if isinstance(coerced, int) and 1900 <= coerced <= 2100:
            continue
        return True
    return False


def _is_leading_title_row(row: list[str]) -> bool:
    nonempty = [index for index, cell in enumerate(row) if cell]
    return len(nonempty) == 1 and nonempty[0] == 0


def _combine_header_rows(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    if len(rows) < 3 or _is_value_header_row(rows[0]):
        return rows[0], rows[1:]
    first = rows[0]
    second = rows[1]
    if _row_looks_numeric_data(second) or _looks_like_units_row(second):
        return first, rows[1:]
    first_filled = sum(1 for cell in first if cell)
    second_filled = sum(1 for cell in second if cell)
    if not any(not cell for cell in first) or second_filled <= first_filled:
        return first, rows[1:]
    merged: list[str] = []
    for left, right in zip(first, second):
        left_text = _cell_text(left)
        right_text = _cell_text(right)
        if left_text and right_text and left_text.lower() != right_text.lower():
            merged.append(f"{left_text} {right_text}")
        elif left_text:
            merged.append(left_text)
        else:
            merged.append(right_text)
    return merged, rows[2:]


def _extract_row_labels(data_rows: list[list[Any]]) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    for row in data_rows:
        if not row:
            continue
        text = _cell_text(row[0])
        if not text or text in seen:
            continue
        if re.fullmatch(r"\d+", text) and not re.fullmatch(r"(?:19|20)\d{2}", text):
            continue
        seen.add(text)
        labels.append(text[:120])
        if len(labels) >= 120:
            break
    return labels


def _context_before_table(lines: list[str], start: int) -> str:
    index = start - 1
    while index >= 0:
        line = _cell_text(lines[index])
        if not line or line.lower().startswith("table:"):
            index -= 1
            continue
        if "|" in lines[index]:
            index -= 1
            continue
        if len(line) < 8:
            index -= 1
            continue
        return line[:300]
    return ""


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
    min_numeric_columns: int = 0,
    trim_sparse: bool = True,
) -> dict[str, Any] | None:
    normalized = _clean_matrix(rows)
    if not normalized or len(normalized[0]) < 2:
        return None
    if trim_sparse:
        while len(normalized) > 2 and _is_leading_title_row(normalized[0]):
            normalized.pop(0)
        while len(normalized) > 2 and _is_sparse_row(normalized[-1]) and not _is_value_header_row(normalized[-1]):
            normalized.pop()
    raw_header, data_source = _combine_header_rows(normalized)
    working = [raw_header] + data_source
    if not _quality_ok(working, min_data_rows=min_data_rows, require_numeric=require_numeric):
        return None
    if _UNIT_NOTE_RE.search(raw_header[0] or "") and any(_YEAR_HEADER_RE.match(cell) for cell in raw_header[1:]):
        context_text = f"{raw_header[0]} {context_text}".strip()
    elif len(raw_header) == 2 and _UNIT_NOTE_RE.search(raw_header[1] or ""):
        context_text = f"{raw_header[1]} {context_text}".strip()
    header = _header_names(raw_header)
    data_rows: list[list[Any]] = []
    for row in data_source:
        data_rows.append([_coerce_cell(cell) for cell in row])
    if not data_rows:
        return None
    frame = pd.DataFrame(data_rows, columns=header)
    from backend.ingestion.parsers.tabular_parser import TabularParser

    table = TabularParser()._df_to_table(frame, sheet_name)
    if min_numeric_columns:
        numeric_columns = sum(
            1 for value in (table.get("duckdb_types") or {}).values()
            if str(value).upper() in {"BIGINT", "DOUBLE", "FLOAT", "INTEGER", "DECIMAL"}
        )
        if numeric_columns < min_numeric_columns:
            return None
    table["source_kind"] = source_kind
    table["extraction_method"] = extraction_method or source_kind
    table["page_number"] = int(page_number or 0)
    table["page_end"] = int(page_end if page_end is not None else page_number or 0)
    table["table_index"] = int(table_index or 0)
    table["context_text"] = _cell_text(context_text)[:1000]
    table["bbox_json"] = bbox_json if isinstance(bbox_json, str) else "[]"
    table["row_labels"] = _extract_row_labels(data_source)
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
                    context_text=_context_before_table(lines, idx),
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
    min_data_rows: int = 1,
    min_numeric_columns: int = 0,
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
            min_data_rows=min_data_rows,
            min_numeric_columns=min_numeric_columns,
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


def _ocr_line_bounds(line: dict[str, Any]) -> tuple[float, float, float, float] | None:
    box = line.get("box")
    points: list[tuple[float, float]] = []
    if isinstance(box, dict):
        try:
            return float(box["x0"]), float(box["y0"]), float(box["x1"]), float(box["y1"])
        except Exception:
            return None
    if isinstance(box, (list, tuple)) and box:
        if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            return float(box[0]), float(box[1]), float(box[2]), float(box[3])
        for point in box:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    points.append((float(point[0]), float(point[1])))
                except Exception:
                    continue
    if not points:
        for key in ("x0", "y0", "x1", "y1"):
            if key not in line:
                return None
        try:
            return float(line["x0"]), float(line["y0"]), float(line["x1"]), float(line["y1"])
        except Exception:
            return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _merge_row_cells(cells: list[dict[str, Any]], *, gap: float) -> list[dict[str, Any]]:
    ordered = sorted(cells, key=lambda c: (c["x0"], c["x1"]))
    merged: list[dict[str, Any]] = []
    for cell in ordered:
        if merged and cell["x0"] - merged[-1]["x1"] <= gap:
            merged[-1]["x1"] = max(merged[-1]["x1"], cell["x1"])
            merged[-1]["y0"] = min(merged[-1]["y0"], cell["y0"])
            merged[-1]["y1"] = max(merged[-1]["y1"], cell["y1"])
            merged[-1]["text"] = f"{merged[-1]['text']} {cell['text']}".strip()
        else:
            merged.append(dict(cell))
    return merged


def _ocr_rows_to_matrix(run: list[list[dict[str, Any]]]) -> list[list[str]] | None:
    if len(run) < 2:
        return None
    anchor_index = max(range(min(2, len(run))), key=lambda index: len(run[index]))
    anchor_row = run[anchor_index]
    anchors = sorted((cell["x0"] + cell["x1"]) / 2.0 for cell in anchor_row)
    if len(anchors) < 2:
        return None
    ordered = [anchor_row] + [row for index, row in enumerate(run) if index != anchor_index]
    matrix: list[list[str]] = []
    for row in ordered:
        values = [""] * len(anchors)
        for cell in row:
            center = (cell["x0"] + cell["x1"]) / 2.0
            col = min(range(len(anchors)), key=lambda index: abs(anchors[index] - center))
            values[col] = f"{values[col]} {cell['text']}".strip() if values[col] else cell["text"]
        if any(value.strip() for value in values):
            matrix.append(values)
    return matrix if len(matrix) >= 2 else None


def extract_ocr_tables(
    lines: list[dict[str, Any]],
    *,
    page_number: int,
    name_prefix: str,
    context_text: str = "",
    extraction_method: str = "ocr",
    source_kind: str = "document_extracted",
) -> tuple[list[dict[str, Any]], list[Any]]:
    items: list[dict[str, Any]] = []
    for raw in lines or []:
        if not isinstance(raw, (dict, list, tuple)):
            continue
        if isinstance(raw, (list, tuple)):
            if len(raw) < 2:
                continue
            line = {
                "box": raw[0],
                "text": str(raw[1] or ""),
                "confidence": raw[2] if len(raw) >= 3 else 1.0,
            }
        else:
            line = raw
        text = _cell_text(line.get("text"))
        if not text:
            continue
        try:
            confidence = float(line.get("confidence", 1.0) or 0.0)
        except Exception:
            confidence = 1.0
        if confidence < 0.2:
            continue
        bounds = _ocr_line_bounds(line)
        if bounds is None:
            continue
        x0, y0, x1, y1 = bounds
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            continue
        items.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text, "confidence": confidence})
    if len(items) < 4:
        return [], []
    heights = sorted(item["y1"] - item["y0"] for item in items)
    median_height = heights[len(heights) // 2]
    sorted_items = sorted(items, key=lambda item: ((item["y0"] + item["y1"]) / 2.0, item["x0"]))
    rows: list[list[dict[str, Any]]] = []
    row_center = 0.0
    for item in sorted_items:
        center = (item["y0"] + item["y1"]) / 2.0
        if rows and abs(center - row_center) <= max(4.0, median_height * 0.55):
            rows[-1].append(item)
            row_center = sum((cell["y0"] + cell["y1"]) / 2.0 for cell in rows[-1]) / len(rows[-1])
        else:
            rows.append([item])
            row_center = center
    merge_gap = max(2.0, median_height * 0.55)
    merged_rows = [_merge_row_cells(row, gap=merge_gap) for row in rows]
    runs: list[list[list[dict[str, Any]]]] = []
    current: list[list[dict[str, Any]]] = []
    last_center = 0.0
    for row in merged_rows:
        row_y = sum((cell["y0"] + cell["y1"]) / 2.0 for cell in row) / len(row)
        if len(row) >= 2:
            if current and row_y - last_center > median_height * 3.5:
                runs.append(current)
                current = []
            current.append(row)
            last_center = row_y
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    tables: list[dict[str, Any]] = []
    schema_blocks: list[Any] = []
    seen: set[str] = set()
    table_no = 0
    cap = max_tables_per_document()
    for run in runs:
        if len(tables) >= cap:
            break
        matrix = _ocr_rows_to_matrix(run)
        if not matrix:
            continue
        table_no += 1
        table = rows_to_table(
            matrix,
            f"{name_prefix}_ocr_p{int(page_number)}_t{table_no}",
            source_kind=source_kind,
            extraction_method=extraction_method,
            page_number=page_number,
            page_end=page_number,
            context_text=context_text,
            table_index=table_no,
            require_numeric=True,
            min_data_rows=2,
            min_numeric_columns=2,
        )
        if not table:
            continue
        signature = repr(table.get("columns")) + repr(table.get("rows"))
        if signature in seen:
            continue
        seen.add(signature)
        tables.append(table)
        schema_blocks.append(table_schema_block(table, page_number=page_number))
    return tables, schema_blocks
