from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from .base import BaseParser, ParseBlock, ParseResult


_DATE_LIKE_RE = re.compile(
    r"^\s*(?:"
    r"\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?(?:[T\s].*)?"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:[T\s].*)?"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}(?:[T\s].*)?"
    r")\s*$"
)


def infer_datetime_range(series: pd.Series) -> dict[str, str] | None:
    values = series.dropna()
    if values.empty:
        return None
    sample = [str(v) for v in values.head(25).tolist()]
    date_like = sum(1 for v in sample if _DATE_LIKE_RE.match(v))
    if date_like < max(1, len(sample) // 2):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                dt = pd.to_datetime(values, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                dt = pd.to_datetime(values, errors="coerce")
        dt = dt.dropna()
        if dt.empty:
            return None
        return {"min": dt.min().isoformat(), "max": dt.max().isoformat()}
    except Exception:
        return None


def sanitize_identifier(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip())
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        name = "col"
    if name[0].isdigit():
        name = "c_" + name
    return name.lower()[:63]


class TabularParser(BaseParser):
    extensions = (".xlsx", ".xls", ".ods", ".csv", ".tsv", ".parquet")

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        ext = p.suffix.lower()
        tables: list[dict[str, Any]] = []
        if ext in {".csv", ".tsv"}:
            sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(p, sep=sep)
            tables.append(self._df_to_table(df, sheet_name=p.stem))
        elif ext == ".parquet":
            df = pd.read_parquet(p)
            tables.append(self._df_to_table(df, sheet_name=p.stem))
        else:
            # xlsx/xls/ods
            engine = None
            if ext == ".xlsx":
                engine = "openpyxl"
            elif ext == ".xls":
                engine = None
            elif ext == ".ods":
                engine = "odf"
            sheets = pd.read_excel(p, sheet_name=None, engine=engine)
            for sheet_name, df in sheets.items():
                tables.append(self._df_to_table(df, sheet_name=str(sheet_name)))

        blocks = [self._schema_card_block(t) for t in tables]
        return ParseResult(blocks=blocks, tables=tables)

    def _df_to_table(self, df: pd.DataFrame, sheet_name: str) -> dict[str, Any]:
        orig_cols = [str(c) for c in df.columns]
        safe_cols = []
        seen = set()
        for c in orig_cols:
            sc = sanitize_identifier(c)
            base = sc
            i = 2
            while sc in seen:
                sc = f"{base}_{i}"
                i += 1
            seen.add(sc)
            safe_cols.append(sc)
        out = df.copy()
        out.columns = safe_cols
        # normalize NaN
        out = out.where(pd.notnull(out), None)
        sample_rows = out.head(3).to_dict(orient="records")
        col_types = {c: str(out[c].dtype) for c in out.columns}
        ranges: dict[str, dict[str, Any]] = {}
        for c in out.columns:
            series = out[c].dropna()
            if series.empty:
                continue
            if pd.api.types.is_numeric_dtype(series):
                ranges[c] = {"min": float(series.min()), "max": float(series.max())}
            else:
                dt_range = infer_datetime_range(series)
                if dt_range is not None:
                    ranges[c] = dt_range
        return {
            "sheet_name": sheet_name,
            "columns": safe_cols,
            "column_types": col_types,
            "row_count": int(len(out)),
            "sample_rows": sample_rows,
            "ranges": ranges,
            "rows": out.to_dict(orient="records"),
        }

    def _schema_card_block(self, table: dict[str, Any]) -> ParseBlock:
        lines = [
            f"Table: {table['sheet_name']}",
            f"Rows: {table['row_count']}",
            "Columns:",
        ]
        for c in table["columns"]:
            t = table["column_types"].get(c, "unknown")
            rng = table["ranges"].get(c)
            if rng:
                lines.append(f"- {c} ({t}) min={rng['min']} max={rng['max']}")
            else:
                lines.append(f"- {c} ({t})")
        lines.append("Sample rows:")
        for row in table["sample_rows"]:
            lines.append(f"- {row}")
        return ParseBlock(text="\n".join(lines), section_header=f"Table Schema: {table['sheet_name']}", page_number=0, metadata={"kind": "table_schema"})
